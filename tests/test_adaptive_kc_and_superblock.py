"""CPU unit tests for Phase 8B Step 1 (Model-Agnostic Adaptive K/C) & Step 2 (Super-Block 2-Stage Search)."""

from __future__ import annotations

import pytest
import torch

from hhsa.adapters.base import AttentionInputs
from hhsa.cache.hybrid_static_graph import StaticFusedSparseBackend
from hhsa.core.layer_adaptive_budget import (
    AdaptiveBudgetPolicy,
    DepthBandRule,
    LengthTier,
    make_deep_weighted_adaptive_policy,
)
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.core.superblock_search import (
    StaticSuperBlockCache,
    SuperBlockConfig,
    TwoStageSuperBlockSearcher,
)


def test_adaptive_budget_model_agnostic_across_topologies() -> None:
    """Verify zero hardcoded layer IDs: same policy resolves cleanly across 3 distinct model topologies."""
    policy = make_deep_weighted_adaptive_policy()

    topologies = [
        # Qwen3.5-9B (8 global layers)
        ([3, 7, 11, 15, 19, 23, 27, 31], {11: 7, 19: 15, 23: 15, 31: 27}, (11, 23)),
        # Gemma 4 26B A4B (5 global layers)
        ([5, 11, 17, 23, 29], {17: 11, 29: 23}, (29,)),
        # LFM2.5-8B (6 global layers)
        ([2, 6, 10, 14, 18, 21], {10: 6, 21: 18}, ()),
    ]
    for layers, f2l, rerank in topologies:
        r_short = policy.resolve(
            full_attention_layers=layers,
            follower_to_leader=f2l,
            rerank_followers=rerank,
            seq_len=8192,
            block_size=4,
        )
        r_long = policy.resolve(
            full_attention_layers=layers,
            follower_to_leader=f2l,
            rerank_followers=rerank,
            seq_len=131072,
            block_size=4,
        )
        # Deepest global layer always gets strictly larger K than earliest global layer
        assert r_long.k_per_layer[layers[-1]] > r_long.k_per_layer[layers[0]]
        assert r_long.mean_k > r_short.mean_k
        # Leader/Follower invariant: every follower K <= leader C
        for f, l in f2l.items():
            assert r_long.k_per_layer[f] <= r_long.c_per_leader[l]
        assert len(r_long.budget_signature) > 0


def test_adaptive_kc_leader_follower_diff_and_static_graph_invariance() -> None:
    """Verify Leader/Follower with different K/C (shared K_f < K_l, shared K_f > K_l <= C_l, rerank K_f != K_l),
    invalid K_f > C_l rejection, and fixed-shape static-address invariance across decode steps."""
    torch.manual_seed(0)
    device = torch.device("cpu")
    layers = [0, 1, 2, 3, 4]
    f2l = {1: 0, 2: 0, 4: 3}
    rerank = (2,)
    cfg = IndexerConfig(
        num_q_heads=2,
        num_k_heads=1,
        head_dim=16,
        block_size=4,
        rope_theta=10000.0,
        partial_rotary_factor=1.0,
        positive_head_weights=True,
        use_qk_norm=True,
        pre_pool_k_norm=True,
        rms_norm_eps=1e-6,
    )
    bank = IndexerBank(hidden_size=32, num_layers=5, config=cfg, sparse_layers=layers).to(device=device, dtype=torch.float32).eval()

    # Invalid: follower 1 K=256 > leader 0 C=128 must raise ValueError
    with pytest.raises(ValueError, match="exceeds leader"):
        StaticFusedSparseBackend(
            indexer_bank=bank,
            full_attention_layers=layers,
            follower_to_leader=f2l,
            rerank_followers=rerank,
            max_cache_len=256,
            token_budget=64,
            candidate_budget=128,
            token_budget_per_layer={0: 64, 1: 256, 2: 64, 3: 64, 4: 64},
            candidate_budget_per_leader={0: 128, 3: 128},
            dtype=torch.float32,
            device=device,
        )

    # Valid heterogeneous K/C:
    # Leader 0: K=32, C=96
    # Shared Follower 1 (K_f < K_l): K=16
    # Rerank Follower 2 (K_f > K_l, K_f <= C_l): K=48
    # Leader 3: K=24, C=64
    # Shared Follower 4 (K_f == K_l): K=24 (zero-copy reuse)
    k_map = {0: 32, 1: 16, 2: 48, 3: 24, 4: 24}
    c_map = {0: 96, 3: 64}
    backend = StaticFusedSparseBackend(
        indexer_bank=bank,
        full_attention_layers=layers,
        follower_to_leader=f2l,
        rerank_followers=rerank,
        max_cache_len=256,
        token_budget=32,
        candidate_budget=96,
        token_budget_per_layer=k_map,
        candidate_budget_per_leader=c_map,
        dtype=torch.float32,
        device=device,
    )
    # Check static buffer shapes & addresses before decode
    assert backend.candidate_buf.token_slots_buf(0).shape == (1, 1, 32)
    assert backend.candidate_buf.token_slots_buf(1).shape == (1, 1, 16)
    assert backend.candidate_buf.token_slots_buf(2).shape == (1, 1, 48)
    assert backend.candidate_buf.pool_slots_buf(0).shape == (1, 1, 24)  # 96 // 4
    assert backend.candidate_buf.token_slots_buf(3).shape == (1, 1, 24)
    assert not backend.candidate_buf.has_dedicated_token_buf(4)  # zero-copy with leader 3

    ptrs_before = {
        lid: backend.candidate_buf.token_slots_buf(lid).data_ptr()
        for lid in (0, 1, 2, 3)
    }

    # Prefill 64 tokens
    seq_len = 64
    h_pre = torch.randn((1, seq_len, 32), dtype=torch.float32)
    q_pre = torch.randn((1, 4, seq_len, 16), dtype=torch.float32)
    k_pre = torch.randn((1, 2, seq_len, 16), dtype=torch.float32)
    v_pre = torch.randn((1, 2, seq_len, 16), dtype=torch.float32)
    pos_pre = torch.arange(seq_len, dtype=torch.long).view(1, seq_len)
    for lid in layers:
        out = backend.forward(
            AttentionInputs(
                layer_idx=lid,
                query=q_pre,
                key=k_pre,
                value=v_pre,
                hidden_states=h_pre,
                query_positions=pos_pre,
                key_positions=pos_pre,
                valid_mask=None,
                scaling=16 ** -0.5,
            )
        )
        assert out.output.shape == (1, 4, seq_len, 16)

    # Decode 3 steps and verify static addresses and finite outputs
    for step in range(3):
        cur_pos = seq_len + step
        h_tok = torch.randn((1, 1, 32), dtype=torch.float32)
        q_tok = torch.randn((1, 4, 1, 16), dtype=torch.float32)
        k_full = torch.randn((1, 2, cur_pos + 1, 16), dtype=torch.float32)
        v_full = torch.randn((1, 2, cur_pos + 1, 16), dtype=torch.float32)
        qp = torch.tensor([[cur_pos]], dtype=torch.long)
        kp = torch.arange(cur_pos + 1, dtype=torch.long).view(1, cur_pos + 1)
        for lid in layers:
            out = backend.forward(
                AttentionInputs(
                    layer_idx=lid,
                    query=q_tok,
                    key=k_full,
                    value=v_full,
                    hidden_states=h_tok,
                    query_positions=qp,
                    key_positions=kp,
                    valid_mask=None,
                    scaling=16 ** -0.5,
                )
            )
            assert torch.isfinite(out.output).all()
            assert out.output.shape == (1, 4, 1, 16)

    # Static address invariance check (CUDA Graph requirement)
    for lid, ptr in ptrs_before.items():
        assert backend.candidate_buf.token_slots_buf(lid).data_ptr() == ptr


def test_superblock_twostage_search_accuracy_fallback_and_cache_overhead() -> None:
    """Verify Super-Block 2-stage search: high recall on clustered targets, automatic Full-Scan
    fallback on low confidence / short context, incremental decode parity, and cache overhead."""
    torch.manual_seed(42)
    device = torch.device("cpu")
    num_blocks = 4096  # e.g., 16K tokens at r=4; scales identically to 64K (16384 blocks)
    d = 32
    hq = 4
    s = 16

    # Construct structured keys where a subset of super-blocks strongly aligns with q
    q_idx = torch.randn((1, hq, 1, d), dtype=torch.float32)
    q_dir = q_idx.mean(dim=1, keepdim=True)  # [1, 1, 1, d]
    q_dir = q_dir / q_dir.norm(dim=-1, keepdim=True)
    w_idx = torch.ones((1, hq, 1), dtype=torch.float32)

    micro_keys = torch.randn((1, 1, num_blocks + 32, d), dtype=torch.float32) * 0.2
    hot_super_blocks = [10, 42, 100, 155, 200]
    for sb in hot_super_blocks:
        micro_keys[:, :, sb * s : (sb + 1) * s, :] += 3.0 * q_dir

    sb_cache = StaticSuperBlockCache(
        active_layers=(0,),
        max_micro_blocks=num_blocks + 32,
        super_block_size=s,
        num_k_heads=1,
        head_dim=d,
        dtype=torch.float32,
        device=device,
    )
    sb_cache.prefill_from_micro_blocks(0, micro_keys, num_valid_blocks=num_blocks)

    cfg = SuperBlockConfig(
        super_block_size=s,
        coarse_top_m_multiplier=2.0,
        min_blocks_for_twostage=512,
        confidence_margin_threshold=0.01,
    )
    searcher = TwoStageSuperBlockSearcher(cfg)

    # 1. Clustered signal => 2-stage active, high recall, large compute savings, tiny cache overhead
    micro_bytes = micro_keys.numel() * micro_keys.element_size()
    cmp_hot = searcher.compare_vs_fullscan(
        q_idx,
        micro_keys,
        sb_cache.super_keys(0),
        w_idx,
        q_blk=num_blocks,
        k_sel=64,
        c_sel=256,
        micro_cache_bytes=micro_bytes,
        super_cache_bytes=sb_cache.allocated_bytes(),
    )
    assert cmp_hot["used_fallback"] is False
    assert cmp_hot["topk_recall_vs_fullscan"] >= 0.90
    assert cmp_hot["compute_savings_pct"] > 70.0
    assert cmp_hot["cache_overhead_pct"] < 7.0  # ~1/16 = 6.25%

    # 2. Short context => automatic Full-Scan fallback with exact 1.0 recall
    cmp_short = searcher.compare_vs_fullscan(
        q_idx,
        micro_keys,
        sb_cache.super_keys(0),
        w_idx,
        q_blk=256,
        k_sel=32,
        c_sel=128,
    )
    assert cmp_short["used_fallback"] is True
    assert cmp_short["fallback_reason"] == "short_context"
    assert cmp_short["topk_recall_vs_fullscan"] == 1.0

    # 3. Uniform/flat keys (zero margin) => automatic low-confidence Full-Scan fallback
    flat_keys = torch.ones_like(micro_keys) * 0.5
    sb_cache.prefill_from_micro_blocks(0, flat_keys, num_valid_blocks=num_blocks)
    cmp_flat = searcher.compare_vs_fullscan(
        q_idx,
        flat_keys,
        sb_cache.super_keys(0),
        w_idx,
        q_blk=num_blocks,
        k_sel=64,
        c_sel=256,
    )
    assert cmp_flat["used_fallback"] is True
    assert cmp_flat["fallback_reason"] == "low_confidence"
    assert cmp_flat["topk_recall_vs_fullscan"] == 1.0

    # 4. Incremental decode_update_inplace parity vs prefill
    sb_cache.prefill_from_micro_blocks(0, micro_keys, num_valid_blocks=num_blocks)
    for b in range(num_blocks, num_blocks + 5):
        sb_cache.decode_update_inplace(0, micro_keys, blk_idx=b)
    sb_inc = sb_cache.super_keys(0).clone()
    sb_cache.prefill_from_micro_blocks(0, micro_keys, num_valid_blocks=num_blocks + 5)
    assert torch.allclose(sb_inc, sb_cache.super_keys(0), atol=1e-5)
