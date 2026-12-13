"""Unit tests for Phase 8C L7/L11 Local Oracle Interventions & Fixed-HS Overfit Probe."""

from __future__ import annotations

import math

import pytest
import torch

from hhsa.adapters.base import AttentionInputs
from hhsa.cache.hybrid_static_graph import StaticFusedSparseBackend
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.eval.s3_l7_l11_structural_diag import (
    INTERVENTION_MODES,
    LocalOracleInterventionBackend,
    build_intervention_arms,
    overfit_single_layer_configs,
)


def _make_synthetic_setup(seq_len: int = 64, hidden: int = 32, hq: int = 4, hkv: int = 2, d: int = 16):
    torch.manual_seed(0)
    device = torch.device("cpu")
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
    layers = [3, 7, 11]
    bank = IndexerBank(hidden_size=hidden, num_layers=12, config=cfg, sparse_layers=layers).to(
        device=device, dtype=torch.float32
    )
    bank.eval()

    max_cache_len = seq_len + 8
    prefill_backend = StaticFusedSparseBackend(
        indexer_bank=bank,
        full_attention_layers=layers,
        follower_to_leader={},
        max_cache_len=max_cache_len,
        token_budget=16,
        candidate_budget=32,
        mandatory_sink_blocks=1,
        enforce_sink_in_sel=True,
        dtype=torch.float32,
        device=device,
    )
    h_pre = torch.randn(1, seq_len, hidden)
    q_pre = torch.randn(1, hq, seq_len, d)
    k_pre = torch.randn(1, hkv, seq_len, d)
    v_pre = torch.randn(1, hkv, seq_len, d)
    pos_pre = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    for lid in layers:
        prefill_backend.forward(
            AttentionInputs(
                layer_idx=lid,
                query=q_pre,
                key=k_pre,
                value=v_pre,
                hidden_states=h_pre,
                query_positions=pos_pre,
                key_positions=pos_pre,
                scaling=1.0 / math.sqrt(d),
                valid_mask=None,
            )
        )
    shared_cache = prefill_backend.indexer_cache

    # Make L7 and L11 have distinct strong attention blocks at decode step q_pos=seq_len
    k_dec = torch.cat([k_pre, torch.randn(1, hkv, 1, d)], dim=2)
    v_dec = torch.cat([v_pre, torch.randn(1, hkv, 1, d)], dim=2)
    q_l7 = torch.randn(1, hq, 1, d)
    q_l11 = torch.randn(1, hq, 1, d)
    # Plant distinct strong peaks: block 5 for L7, block 12 for L11
    k_dec[0, :, 20:24, :] = q_l7[0, :hkv, 0:1, :] * 8.0
    k_dec[0, :, 48:52, :] = q_l11[0, :hkv, 0:1, :] * 8.0
    h_dec = torch.randn(1, 1, hidden)
    q_pos = torch.tensor([[seq_len]], dtype=torch.long)
    k_pos = torch.arange(seq_len + 1, dtype=torch.long).unsqueeze(0)

    return bank, shared_cache, layers, max_cache_len, q_l7, q_l11, k_dec, v_dec, h_dec, q_pos, k_pos, d


@pytest.mark.parametrize("mode", INTERVENTION_MODES)
def test_local_oracle_intervention_modes_semantics(mode: str) -> None:
    bank, shared_cache, layers, max_cache_len, q_l7, q_l11, k_dec, v_dec, h_dec, q_pos, k_pos, d = (
        _make_synthetic_setup()
    )
    inner = StaticFusedSparseBackend(
        indexer_bank=bank,
        full_attention_layers=layers,
        follower_to_leader={11: 7},
        max_cache_len=max_cache_len,
        token_budget=16,  # 3 past blocks + 1 active tail token
        candidate_budget=32,  # 8 candidate blocks
        mandatory_sink_blocks=1,
        enforce_sink_in_sel=True,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    backend = LocalOracleInterventionBackend(
        inner,
        shared_indexer_cache=shared_cache,
        mode=mode,
        target_leader=7,
        target_follower=11,
        measure_amr=True,
        amr_stride=1,
        chunk_blocks=8,
    )
    scaling = 1.0 / math.sqrt(d)

    # Step through L3, L7, L11
    for lid, q_cur in ((3, q_l7), (7, q_l7), (11, q_l11)):
        out = backend.forward(
            AttentionInputs(
                layer_idx=lid,
                query=q_cur,
                key=k_dec,
                value=v_dec,
                hidden_states=h_dec,
                query_positions=q_pos,
                key_positions=k_pos,
                scaling=scaling,
                valid_mask=None,
            )
        )
        assert out.output.shape == q_cur.shape
        assert torch.isfinite(out.output).all()

    summ = backend.tracker.summary()
    per_layer = summ["per_layer"]
    assert set(per_layer.keys()) == {"L3", "L7", "L11"}

    if mode == "l7_only_full_oracle":
        assert per_layer["L7"]["final_selection_recall_mean"] == pytest.approx(1.0)
        assert 5 in backend.last_selected_blocks[7]
        # L7 still populated candidate_buf with L7's Indexer slots (not empty)
        assert (inner.candidate_buf.pool_slots_buf(7) >= 0).any()
    elif mode == "l11_oracle_in_l7_idx_pool":
        sel_l11 = set(backend.last_selected_blocks[11])
        pool_l11 = set(backend.last_pool_blocks[11])
        assert sel_l11.issubset(pool_l11)
        assert 0 in sel_l11
    elif mode == "l11_oracle_pool_idx_sel":
        sel_l11 = set(backend.last_selected_blocks[11])
        pool_l11 = set(backend.last_pool_blocks[11])
        assert 12 in pool_l11
        assert sel_l11.issubset(pool_l11)
        assert per_layer["L11"]["candidate_recall_mean"] == pytest.approx(1.0)
    elif mode == "l11_only_full_oracle":
        assert per_layer["L11"]["final_selection_recall_mean"] == pytest.approx(1.0)
        assert 12 in backend.last_selected_blocks[11]
    elif mode == "l7_l11_both_full_oracle":
        assert per_layer["L7"]["final_selection_recall_mean"] == pytest.approx(1.0)
        assert per_layer["L11"]["final_selection_recall_mean"] == pytest.approx(1.0)


def test_build_intervention_arms_count() -> None:
    arms = build_intervention_arms(budgets=(2048, 4096), block_size=4)
    assert len(arms) == 1 + 2 * len(INTERVENTION_MODES)
    assert arms[0].mode == "dense"


def test_overfit_single_layer_configs_reduces_kl() -> None:
    torch.manual_seed(7)
    seq_len = 64
    r = 4
    num_blocks = seq_len // r
    hidden = 32
    h_full = torch.randn(1, seq_len, hidden)
    q_indices = torch.arange(32, seq_len, 4, dtype=torch.long)  # 8 query rows
    m = q_indices.numel()

    # Build a valid causal teacher distribution
    q_blk = torch.div(q_indices, r, rounding_mode="floor")
    k_blk = torch.arange(num_blocks, dtype=torch.long)
    causal = k_blk[None, :] < q_blk[:, None]
    raw_logits = torch.randn(1, m, num_blocks).masked_fill(~causal.unsqueeze(0), float("-inf"))
    p_teacher = torch.softmax(raw_logits, dim=-1)

    base_cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=128,
        block_size=r,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        pre_pool_k_norm=True,
        partial_rotary_factor=0.5,
    )
    res = overfit_single_layer_configs(
        h_full=h_full,
        p_teacher=p_teacher,
        q_indices=q_indices,
        base_config=base_cfg,
        ckpt_indexer=None,
        steps=20,
        lr=5e-3,
        topk_list=(2, 4),
        seed=42,
    )
    assert set(res.keys()) == {
        "current_4h_1k_d128_from_ckpt",
        "current_4h_1k_d128_scratch",
        "expand_8h_1k_d128_scratch",
        "expand_4h_1k_d256_scratch",
        "expand_8h_2k_d256_scratch",
    }
    for name, entry in res.items():
        kl0 = entry["history"]["step_0"]["kl"]
        kl_end = entry["final"]["kl"]
        assert kl_end < kl0, f"{name} did not reduce KL: {kl0} -> {kl_end}"
