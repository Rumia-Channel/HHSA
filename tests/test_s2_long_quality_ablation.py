"""CPU unit tests for BF16 long-context sparsity root-cause ablation (s2_long_quality_ablation)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from hhsa.adapters.base import AttentionInputs
from hhsa.cache.hybrid_static_graph import snapshot_gdn_states
from hhsa.cache.static_candidate_cache import StaticIndexerKVCache
from hhsa.eval.s2_long_quality_ablation import (
    ABLATION_ARMS,
    StreamingBlockOracleBackend,
    build_ablation_arms,
    compute_book_level_paired_delta_stats,
    compute_kv_prefix_checksum,
    restore_shared_prefill_state,
    snapshot_indexer_cache_tail,
    streaming_block_attention_mass,
)
from hhsa.kernels.triton_fused_selection import (
    direct_expand_block_slots_to_tokens,
    tile_local_topk_and_global_merge,
)


def test_streaming_block_attention_mass_exact_parity() -> None:
    torch.manual_seed(42)
    hq, hkv, d = 8, 2, 32
    block_size = 16
    q_pos = 135  # 8 full blocks (0..127) + 8 tail tokens (128..135)
    max_len = 160
    scaling = 1.0 / math.sqrt(d)

    q = torch.randn(1, hq, 1, d, dtype=torch.float32)
    k = torch.randn(1, hkv, max_len, d, dtype=torch.float32)

    blk_mass, tail_mass = streaming_block_attention_mass(
        q, k, q_pos, scaling=scaling, block_size=block_size, chunk_blocks=3
    )

    # Full dense reference
    n_rep = hq // hkv
    k_exp = k[:, :, : q_pos + 1, :].repeat_interleave(n_rep, dim=1)
    logits = torch.matmul(q, k_exp.transpose(-1, -2)) * scaling  # [1, Hq, 1, q_pos+1]
    probs = F.softmax(logits, dim=-1)[0, :, 0, :]  # [Hq, q_pos+1]
    ref_blk = probs[:, : 8 * block_size].view(hq, 8, block_size).sum(dim=-1).mean(dim=0)
    ref_tail = float(probs[:, 8 * block_size :].sum(dim=-1).mean().item())

    assert blk_mass.shape == (8,)
    assert float((blk_mass - ref_blk).abs().max().item()) < 1e-5
    assert abs(tail_mass - ref_tail) < 1e-5
    assert abs(float(blk_mass.sum().item()) + tail_mass - 1.0) < 1e-5


def test_streaming_block_oracle_matches_dense_and_selects_top_blocks() -> None:
    torch.manual_seed(7)
    hq, hkv, d = 4, 2, 16
    block_size = 8
    q_pos = 35  # 4 past blocks (0..31) + 4 tail tokens (32..35)
    max_len = 48
    scaling = 1.0 / math.sqrt(d)

    q = torch.randn(1, hq, 1, d, dtype=torch.float32)
    k = torch.randn(1, hkv, max_len, d, dtype=torch.float32)
    v = torch.randn(1, hkv, max_len, d, dtype=torch.float32)
    # Spike block 1 so Oracle must pick block 1 first
    k[:, :, 8:16, :] = q[:, ::2, 0:1, :].expand(1, hkv, 8, d) * 3.0

    # Full budget (covers all 4 past blocks + tail -> matches dense SDPA)
    oracle_full = StreamingBlockOracleBackend(
        full_attention_layers=[3], token_budget=40, block_size=block_size, chunk_blocks=2, device=torch.device("cpu")
    )
    inp = AttentionInputs(
        layer_idx=3,
        query=q,
        key=k,
        value=v,
        query_positions=torch.tensor([[q_pos]], dtype=torch.long),
        key_positions=torch.arange(max_len, dtype=torch.long).unsqueeze(0),
        valid_mask=torch.ones(1, max_len, dtype=torch.bool),
        scaling=scaling,
        hidden_states=torch.zeros(1, 1, d),
    )
    out_full = oracle_full.forward(inp).output

    k_exp = k[:, :, : q_pos + 1, :].repeat_interleave(hq // hkv, dim=1)
    v_exp = v[:, :, : q_pos + 1, :].repeat_interleave(hq // hkv, dim=1)
    out_dense = F.scaled_dot_product_attention(q, k_exp, v_exp, scale=scaling)
    assert float((out_full - out_dense).abs().max().item()) < 1e-5
    assert oracle_full.tracker.summary()["amr_all_layers_mean"] > 0.9999

    # Tight budget with mandatory sink (24 tokens -> 4 tail + 2 past blocks = sink block 0 + spiked block 1)
    oracle_tight = StreamingBlockOracleBackend(
        full_attention_layers=[3],
        token_budget=24,
        block_size=block_size,
        mandatory_sink_blocks=1,
        enforce_sink_in_sel=True,
        chunk_blocks=2,
        device=torch.device("cpu"),
    )
    _ = oracle_tight.forward(inp)
    tok_slots, _ = oracle_tight.snapshot_leader_diagnostics()
    selected = set(p for p in tok_slots[3] if p >= 0)
    assert all(p in selected for p in range(0, 8))   # mandatory sink block 0
    assert all(p in selected for p in range(8, 16))  # spiked top block 1
    assert all(p in selected for p in range(32, 36)) # active tail
    assert len(selected) <= 24
    assert all(p in selected for p in range(32, 36))


def test_book_level_paired_delta_stats_respects_book_clusters() -> None:
    cand = {
        "book_a": [2.2, 2.2, 2.2, 2.2],
        "book_b": [2.4, 2.4, 2.4, 2.4],
        "book_c": [2.6, 2.6, 2.6, 2.6],
        "book_d": [2.8, 2.8, 2.8, 2.8],
    }
    ref = {
        "book_a": [2.0, 2.0, 2.0, 2.0],
        "book_b": [2.0, 2.0, 2.0, 2.0],
        "book_c": [2.0, 2.0, 2.0, 2.0],
        "book_d": [2.0, 2.0, 2.0, 2.0],
    }
    stats = compute_book_level_paired_delta_stats(cand, ref, n_bootstrap=2000)
    assert stats["n_books"] == 4
    assert stats["total_tokens"] == 16
    assert abs(stats["mean_delta"] - 0.5) < 1e-6
    assert stats["book_paired_t_ci95"] is not None
    assert stats["book_cluster_bootstrap_ci95"] is not None
    assert "exploratory_diagnostic_only" in stats["ci_interpretation"]
    # Book-level t-CI width for df=3 (t=3.1824) must be much wider than naive token-level normal CI
    lo, hi = stats["book_paired_t_ci95"]
    assert (hi - lo) > 0.7


def test_shared_prefill_state_restore_and_contamination_guard() -> None:
    seq_len = 16
    max_len = 24
    layer0 = SimpleNamespace(
        keys=torch.randn(1, 2, max_len, 8),
        values=torch.randn(1, 2, max_len, 8),
        cumulative_length=torch.tensor(seq_len, dtype=torch.long),
        conv_states=None,
        recurrent_states=None,
    )
    layer0.keys[:, :, seq_len:, :].zero_()
    layer0.values[:, :, seq_len:, :].zero_()
    layer1 = SimpleNamespace(
        keys=None,
        values=None,
        cumulative_length=None,
        conv_states=[torch.randn(1, 4, 4)],
        recurrent_states=[torch.randn(1, 4, 4)],
    )
    cache = SimpleNamespace(layers=[layer0, layer1])
    idx_cache = StaticIndexerKVCache(
        active_layers=[0], max_cache_len=max_len, block_size=8, num_k_heads=1, head_dim=8,
        dtype=torch.float32, device=torch.device("cpu"),
    )
    idx_cache.block_keys(0)[:, :, :2, :].fill_(1.5)
    idx_cache.pending_raw(0).fill_(0.25)

    gdn_post = snapshot_gdn_states(cache)
    idx_tail_post = snapshot_indexer_cache_tail(idx_cache, start_blk=2)
    kv_chk = compute_kv_prefix_checksum(cache, [0], seq_len)

    # Simulate an arm mutating KV tail, GDN states, cumulative_length, and Indexer tail
    layer0.keys[:, :, seq_len:, :].fill_(9.0)
    layer0.cumulative_length.fill_(seq_len + 5)
    layer1.conv_states[0].fill_(77.0)
    idx_cache.block_keys(0)[:, :, 2:, :].fill_(8.0)
    idx_cache.pending_raw(0).fill_(99.0)

    restore_shared_prefill_state(
        cache=cache,
        seq_len=seq_len,
        gdn_post=gdn_post,
        idx_tail_post=idx_tail_post,
        expected_kv_checksum=kv_chk,
        full_attn_layers=[0],
    )
    assert int(layer0.cumulative_length.item()) == seq_len
    assert float(layer0.keys[:, :, seq_len:, :].abs().max().item()) == 0.0
    assert float((layer1.conv_states[0] - gdn_post["L1.conv.0"]).abs().max().item()) == 0.0
    assert float(idx_cache.block_keys(0)[:, :, 2:, :].abs().max().item()) == 0.0
    assert float((idx_cache.pending_raw(0) - 0.25).abs().max().item()) == 0.0

    # Mutating prefix [0:seq_len] MUST raise RuntimeError
    layer0.keys[:, :, 0, :].add_(1.0)
    with pytest.raises(RuntimeError, match="Main KV prefix contamination"):
        restore_shared_prefill_state(
            cache=cache,
            seq_len=seq_len,
            gdn_post=gdn_post,
            idx_tail_post=idx_tail_post,
            expected_kv_checksum=kv_chk,
            full_attn_layers=[0],
        )


def test_ablation_arm_specs_explicit_units() -> None:
    ds_arms = build_ablation_arms(block_size=4, arm_set="distill_screen")
    assert [a.name for a in ds_arms] == [
        "dense_bf16",
        "hhsa_g4_k512_c2048",
        "hhsa_g4_k2048_c8192",
    ]
    assert all(a.enforce_sink_in_sel for a in ds_arms)
    arms = build_ablation_arms(block_size=4, arm_set="128k_followup")
    names = [a.name for a in arms]
    assert "hhsa_g4_k512_c2048_oldsink" in names
    assert "hhsa_g4_k512_c2048_sinkfix" in names
    assert "hhsa_g4_k1024_c4096_sinkfix" in names
    assert "hhsa_g4_k2048_c8192_sinkfix" in names
    assert "oracle_8l_blk4_k512_sinkfix" in names
    assert "oracle_8l_blk4_k2048_sinkfix" in names
    for a in arms:
        bd = a.budget_dict()
        assert bd["block_size_tokens"] == 4
        if a.k_tokens is not None:
            assert bd["k_tokens"] == a.k_tokens
            assert bd["k_blocks"] == a.k_tokens // 4
        if a.c_tokens is not None:
            assert bd["c_tokens"] == a.c_tokens
            assert bd["c_blocks"] == a.c_tokens // 4


def test_mandatory_sink_in_sel_zero_duplicates_no_k_overflow_and_causal() -> None:
    # Block 0 has the LOWEST score, yet must land at rank 0 of sel_blks & survive eff_k_blks truncation
    max_blocks = 64
    block_size = 4
    token_budget = 32  # k_blks = 8
    c_blks = 16
    scores = torch.linspace(1.0, 64.0, steps=max_blocks, dtype=torch.float32)
    scores[0] = -10.0  # lowest finite score
    scores[40:] = float("-inf")  # non-causal blocks for q_blk=40

    sel_old, _ = tile_local_topk_and_global_merge(
        scores, k_blks=8, c_blks=c_blks, mandatory_sink_blocks=1, enforce_sink_in_sel=False
    )
    sel_fix, pool_fix = tile_local_topk_and_global_merge(
        scores, k_blks=8, c_blks=c_blks, mandatory_sink_blocks=1, enforce_sink_in_sel=True
    )
    assert 0 not in sel_old.tolist()
    assert int(sel_fix[0].item()) == 0
    assert int(pool_fix[0].item()) == 0
    assert len(set(sel_fix.tolist())) == 8  # zero duplicates
    assert len(set(pool_fix.tolist())) == c_blks  # zero duplicates

    # Expand across all tail_len = 1..4 (q_pos = 160..163) and verify block 0 [0..3] always survives
    for q_pos in (160, 161, 162, 163):
        toks = direct_expand_block_slots_to_tokens(
            sel_fix, torch.tensor([q_pos], dtype=torch.long), token_budget=token_budget, block_size=block_size
        )
        valid = [int(t) for t in toks.tolist() if int(t) >= 0]
        assert len(valid) <= token_budget  # zero K overflow
        assert len(valid) == len(set(valid))  # zero duplicate token slots
        assert all(p in valid for p in (0, 1, 2, 3))  # sink block 0 never truncated!

    # Causal check when q_blk == 0 (all blocks -inf): block 0 must NOT be selected as past block
    scores_q0 = torch.full((max_blocks,), float("-inf"), dtype=torch.float32)
    sel_q0, _ = tile_local_topk_and_global_merge(
        scores_q0, k_blks=8, c_blks=c_blks, mandatory_sink_blocks=1, enforce_sink_in_sel=True
    )
    assert all(int(x) == -1 for x in sel_q0.tolist())
