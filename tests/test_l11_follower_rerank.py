"""Unit tests for Mode E L11-only Follower Re-ranking (static-shape, CUDA-Graph-safe)."""

from __future__ import annotations

import math

import pytest
import torch

from hhsa.adapters.base import AttentionInputs
from hhsa.cache.hybrid_static_graph import StaticFusedSparseBackend
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.kernels.triton_fused_selection import fused_follower_rerank_select_expand


def test_fused_follower_rerank_respects_pool_sink_and_causality() -> None:
    torch.manual_seed(0)
    hq, hk, d, r = 4, 1, 16, 4
    max_blocks = 32
    q_idx = torch.randn(1, hq, 1, d)
    k_idx = torch.randn(1, hk, max_blocks, d)
    w_idx = torch.ones(1, hq, 1)
    # Plant a strong match at block 11 (inside pool) and block 25 (OUTSIDE pool)
    k_idx[0, 0, 11, :] = q_idx[0].mean(dim=0) * 10.0
    k_idx[0, 0, 25, :] = q_idx[0].mean(dim=0) * 50.0
    # Pool contains [0, 3, 7, 11, 14, 19, -1, -1] (q_pos = 80 -> q_blk = 20)
    pool_slots = torch.tensor([0, 3, 7, 11, 14, 19, -1, -1], dtype=torch.int32)
    q_pos = torch.tensor([80], dtype=torch.long)

    out = fused_follower_rerank_select_expand(
        q_idx,
        k_idx,
        w_idx,
        pool_slots,
        q_pos,
        block_size=r,
        token_budget=16,  # 3 past blocks + 1 active tail token
        mandatory_sink_blocks=1,
        enforce_sink_in_sel=True,
    )
    sel_blks = out.sel_block_slots.view(-1).tolist()
    assert sel_blks[0] == 0  # mandatory sink block 0 is rank 0
    assert 11 in sel_blks  # planted match inside pool is selected
    assert 25 not in sel_blks  # outside pool must NEVER be selected
    valid_pool = {0, 3, 7, 11, 14, 19}
    assert set(b for b in sel_blks if b >= 0).issubset(valid_pool)
    toks = out.token_slots.view(-1).tolist()
    assert toks[0] == 80  # active tail token


def test_static_fused_sparse_backend_l11_rerank_only_allocates_one_extra_cache_layer() -> None:
    torch.manual_seed(1)
    layers = [3, 7, 11, 15, 19, 23, 27, 31]
    f2l = {11: 7, 19: 15, 23: 15, 31: 27}
    cfg = IndexerConfig(
        num_q_heads=2,
        num_k_heads=1,
        head_dim=8,
        block_size=4,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        pre_pool_k_norm=True,
        partial_rotary_factor=0.5,
    )
    bank = IndexerBank(hidden_size=32, num_layers=32, config=cfg, sparse_layers=layers).eval()
    device = torch.device("cpu")

    b_g4 = StaticFusedSparseBackend(
        indexer_bank=bank,
        full_attention_layers=layers,
        follower_to_leader=f2l,
        max_cache_len=64,
        token_budget=16,
        candidate_budget=32,
        dtype=torch.float32,
        device=device,
    )
    b_rr = StaticFusedSparseBackend(
        indexer_bank=bank,
        full_attention_layers=layers,
        follower_to_leader=f2l,
        rerank_followers=(11,),
        max_cache_len=64,
        token_budget=16,
        candidate_budget=32,
        dtype=torch.float32,
        device=device,
    )
    assert b_g4.indexer_cache_layers == (3, 7, 15, 27)
    assert b_rr.indexer_cache_layers == (3, 7, 11, 15, 27)
    # Exactly 1 extra layer of Indexer KV Cache (+25% over 4 Leaders)
    assert b_rr.indexer_cache.allocated_bytes() * 4 == b_g4.indexer_cache.allocated_bytes() * 5

    # Run prefill + 1 decode step across all 8 layers
    seq_len = 48
    h_pre = torch.randn(1, seq_len, 32)
    q_pre = torch.randn(1, 4, seq_len, 16)
    k_pre = torch.randn(1, 2, seq_len, 16)
    v_pre = torch.randn(1, 2, seq_len, 16)
    pos_pre = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    for lid in layers:
        b_rr.forward(
            AttentionInputs(
                layer_idx=lid,
                query=q_pre,
                key=k_pre,
                value=v_pre,
                hidden_states=h_pre,
                query_positions=pos_pre,
                key_positions=pos_pre,
                scaling=1.0 / math.sqrt(16),
                valid_mask=None,
            )
        )

    h_dec = torch.randn(1, 1, 32)
    q_dec = torch.randn(1, 4, 1, 16)
    k_dec = torch.cat([k_pre, torch.randn(1, 2, 1, 16)], dim=2)
    v_dec = torch.cat([v_pre, torch.randn(1, 2, 1, 16)], dim=2)
    q_pos = torch.tensor([[seq_len]], dtype=torch.long)
    k_pos = torch.arange(seq_len + 1, dtype=torch.long).unsqueeze(0)
    for lid in layers:
        out = b_rr.forward(
            AttentionInputs(
                layer_idx=lid,
                query=q_dec,
                key=k_dec,
                value=v_dec,
                hidden_states=h_dec,
                query_positions=q_pos,
                key_positions=k_pos,
                scaling=1.0 / math.sqrt(16),
                valid_mask=None,
            )
        )
        assert out.output.shape == q_dec.shape
        assert torch.isfinite(out.output).all()

    # L11 wrote to its own token_slots buffer; L7's buffer is distinct; L19/L23/L31 are NOT in rerank_followers
    l7_toks = b_rr.candidate_buf.token_slots_buf(7).view(-1)
    l11_toks = b_rr.candidate_buf.token_slots_buf(11).view(-1)
    assert l7_toks.data_ptr() != l11_toks.data_ptr()
    # Every past block chosen by L11 must come from L7's Candidate Pool
    l7_pool = set(b_rr.candidate_buf.pool_slots_buf(7).view(-1).tolist())
    l11_past_blks = {t // 4 for t in l11_toks.tolist() if 0 <= t < seq_len}
    assert l11_past_blks.issubset(l7_pool)
    with pytest.raises(KeyError):
        b_rr.candidate_buf.token_slots_buf(19)
