"""Unit tests for generic L23 Follower Re-ranking (rerank_followers=(11, 23)) and L27 Local Oracle interventions."""

from __future__ import annotations

import math

import torch

from hhsa.adapters.base import AttentionInputs
from hhsa.cache.hybrid_static_graph import StaticFusedSparseBackend
from hhsa.cache.static_candidate_cache import StaticIndexerKVCache
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.eval.s1_stage_b_optimized import DEFAULT_F2L
from hhsa.eval.s3_l23_l27_diag import (
    L23L27InterventionBackend,
    build_diag_arms,
    compute_dense_fidelity_metrics,
)


def _build_8l_bank() -> tuple[IndexerBank, list[int]]:
    torch.manual_seed(7)
    layers = [3, 7, 11, 15, 19, 23, 27, 31]
    cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=32,
        block_size=4,
        rope_theta=10_000_000.0,
        partial_rotary_factor=0.5,
        positive_head_weights=True,
        use_qk_norm=True,
        pre_pool_k_norm=True,
        rms_norm_eps=1e-6,
    )
    return IndexerBank(hidden_size=64, num_layers=32, config=cfg, sparse_layers=layers).eval(), layers


def test_generic_rerank_followers_11_and_23_no_duplication() -> None:
    bank, layers = _build_8l_bank()
    device = torch.device("cpu")

    b_l11 = StaticFusedSparseBackend(
        indexer_bank=bank,
        full_attention_layers=layers,
        follower_to_leader=dict(DEFAULT_F2L),
        rerank_followers=(11,),
        leader_rel_dist_clamp={7: 32},
        max_cache_len=128,
        token_budget=16,
        candidate_budget=32,
        dtype=torch.float32,
        device=device,
    )
    b_l11_l23 = StaticFusedSparseBackend(
        indexer_bank=bank,
        full_attention_layers=layers,
        follower_to_leader=dict(DEFAULT_F2L),
        rerank_followers=(11, 23),
        leader_rel_dist_clamp={7: 32},
        max_cache_len=128,
        token_budget=16,
        candidate_budget=32,
        dtype=torch.float32,
        device=device,
    )
    assert b_l11.indexer_cache_layers == (3, 7, 11, 15, 27)
    assert b_l11_l23.indexer_cache_layers == (3, 7, 11, 15, 23, 27)
    # Exactly +1 layer of Indexer KV cache for L23 (block_keys + pending_raw)
    per_layer_bytes = (
        b_l11_l23.indexer_cache.block_keys(23).numel() * 4
        + b_l11_l23.indexer_cache.pending_raw(23).numel() * 4
    )
    assert b_l11_l23.indexer_cache.allocated_bytes() - b_l11.indexer_cache.allocated_bytes() == per_layer_bytes


def test_l23_and_l27_intervention_modes_and_fidelity_metrics() -> None:
    bank, layers = _build_8l_bank()
    device = torch.device("cpu")
    max_len = 96
    prefill_len = 64

    shared_cache = StaticIndexerKVCache(
        active_layers=layers,
        max_cache_len=max_len,
        block_size=4,
        num_k_heads=1,
        head_dim=32,
        dtype=torch.float32,
        device=device,
        unrot_layers=(7,),
    )
    torch.manual_seed(99)
    h_pre = torch.randn(1, prefill_len, 64)
    for lid in layers:
        mod = bank.get_layer(lid)
        shared_cache.prefill_layer(
            lid,
            mod.project_k_raw(h_pre),
            k_norm=mod.k_norm,
            rope_theta=float(mod.config.rope_theta),
            rotary_dim=int(mod.config.rotary_dim),
            pre_pool_k_norm=True,
        )

    k_main = torch.randn(1, 2, max_len, 32)
    v_main = torch.randn(1, 2, max_len, 32)
    h_tok = torch.randn(1, 1, 64)
    q_tok = torch.randn(1, 4, 1, 32)
    qp = torch.tensor([[prefill_len]], dtype=torch.long)
    kp = torch.arange(max_len, dtype=torch.long).unsqueeze(0)

    mode_results: dict[str, dict[str, float]] = {}
    for name, l23_m, l27_m in (
        ("base", "shared", "learned"),
        ("l23_rerank", "rerank", "learned"),
        ("l23_oracle_in_pool", "oracle_in_pool", "learned"),
        ("l27_pool_oracle", "shared", "pool_oracle"),
        ("l27_final_oracle", "shared", "final_oracle"),
        ("l27_full_oracle", "shared", "full_oracle"),
        ("joint_oracle", "oracle_in_pool", "full_oracle"),
    ):
        inner = StaticFusedSparseBackend(
            indexer_bank=bank,
            full_attention_layers=layers,
            follower_to_leader=dict(DEFAULT_F2L),
            rerank_followers=(11, 23) if l23_m == "rerank" else (11,),
            leader_rel_dist_clamp={7: 32},
            max_cache_len=max_len,
            token_budget=16,
            candidate_budget=32,
            dtype=torch.float32,
            device=device,
        )
        backend = L23L27InterventionBackend(
            inner,
            shared_indexer_cache=shared_cache,
            l23_mode=l23_m,
            l27_mode=l27_m,
            measure_amr=True,
            amr_stride=1,
        )
        backend.reset_arm_state()
        for lid in layers:
            backend.forward(
                AttentionInputs(
                    layer_idx=lid,
                    query=q_tok,
                    key=k_main,
                    value=v_main,
                    hidden_states=h_tok,
                    query_positions=qp,
                    key_positions=kp,
                    scaling=1.0 / math.sqrt(32),
                    valid_mask=None,
                )
            )
        summ = backend.tracker.summary()["per_layer"]
        mode_results[name] = {
            "L23_amr": summ["L23"]["amr_mean"],
            "L27_amr": summ["L27"]["amr_mean"],
            "L27_crec": summ["L27"]["candidate_recall_mean"],
            "L27_frec": summ["L27"]["final_selection_recall_mean"],
        }

    # L23 Oracle-in-Pool must be >= L23 learned rerank inside the exact same C_15 pool
    assert mode_results["l23_oracle_in_pool"]["L23_amr"] >= mode_results["l23_rerank"]["L23_amr"] - 1e-6
    # L27 Pool Oracle must achieve Candidate Recall == 1.0
    assert mode_results["l27_pool_oracle"]["L27_crec"] == 1.0
    # L27 Full Oracle must achieve Candidate Recall == 1.0 and Final Selection Recall == 1.0
    assert mode_results["l27_full_oracle"]["L27_crec"] == 1.0
    assert mode_results["l27_full_oracle"]["L27_frec"] == 1.0
    assert mode_results["l27_full_oracle"]["L27_amr"] >= mode_results["l27_final_oracle"]["L27_amr"] - 1e-6
    assert mode_results["l27_final_oracle"]["L27_amr"] >= mode_results["base"]["L27_amr"] - 1e-6

    # Verify arm spec builder produces 16 arms (8 at K2048 w/ clamp8k, 8 at K4096 w/o clamp)
    arms = build_diag_arms(block_size=4)
    assert len(arms) == 16
    assert all(a.l7_clamp_dist == 8192 for a in arms[:8])
    assert all(a.l7_clamp_dist is None for a in arms[8:])

    # Verify Dense fidelity metrics (KL == 0 when identical, > 0 when perturbed)
    l_dense = [torch.tensor([[2.0, 0.5, -1.0]]), torch.tensor([[-0.5, 1.5, 0.0]])]
    l_pert = [torch.tensor([[1.2, 1.0, -0.8]]), torch.tensor([[-0.2, 1.0, 0.4]])]
    m_same = compute_dense_fidelity_metrics(l_dense, l_dense, [0.5, 0.8], [0.5, 0.8])
    assert m_same["mean_logit_kl_vs_dense"] < 1e-6
    assert m_same["top1_agreement_vs_dense"] == 1.0
    m_diff = compute_dense_fidelity_metrics(l_pert, l_dense, [0.7, 0.6], [0.5, 0.8])
    assert m_diff["signed_delta_nll"] == 0.0
    assert m_diff["l1_nll_error_vs_dense"] > 0.19
    assert m_diff["mean_logit_kl_vs_dense"] > 0.0
