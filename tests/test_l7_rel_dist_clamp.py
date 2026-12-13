"""Unit tests for L7-only Zero-Shot Relative Distance Clamp + L11 Re-ranking.

Verifies:
1. Exact numerical equivalence between StaticFusedSparseBackend(..., leader_rel_dist_clamp={7: D})
   and the prior 3-axis diagnosis formula (exact Block Pooling + RoPE order + relative distance clamp).
2. Strict distinction between relative distance clamp (p_b_eff = max(p_b, q_pos - D))
   and absolute Position ID clamp (p_b_eff = min(p_b, D)).
3. Layer isolation (L7-only unrotated cache; non-L7 layers untouched) and exact cache byte accounting.
4. Tail snapshot & restoration of _unrot_block_keys across shared-prefill decode arms.
"""

from __future__ import annotations

import math

import torch

from hhsa.adapters.base import AttentionInputs
from hhsa.cache.hybrid_static_graph import StaticFusedSparseBackend
from hhsa.cache.static_candidate_cache import StaticIndexerKVCache
from hhsa.core.indexer import (
    IndexerBank,
    IndexerConfig,
    apply_rope_from_positions,
    rms_normalize_no_weight,
)
from hhsa.eval.s2_long_quality_ablation import snapshot_indexer_cache_tail


def _build_bank(pre_pool_k_norm: bool = True) -> IndexerBank:
    torch.manual_seed(42)
    cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=32,
        block_size=4,
        rope_theta=10_000_000.0,
        partial_rotary_factor=0.5,
        positive_head_weights=True,
        use_qk_norm=True,
        pre_pool_k_norm=pre_pool_k_norm,
        rms_norm_eps=1e-6,
    )
    return IndexerBank(hidden_size=64, num_layers=32, config=cfg, sparse_layers=[3, 7, 11, 15]).eval()


def _reference_rel_clamp_scores(
    layer_mod,
    h_all: torch.Tensor,
    q_pos: int,
    max_rel_dist: int,
    block_size: int = 4,
) -> torch.Tensor:
    """Exact 3-axis diagnosis reference: pre_pool_k_norm -> mean(r=4) -> k_norm -> RoPE(max(p_b, q_pos - D))."""
    q_blk = q_pos // block_size
    n_full_tokens = q_blk * block_size
    raw_k = layer_mod.project_k_raw(h_all[:, :n_full_tokens, :])  # [1, 1, T, D]
    if layer_mod.config.pre_pool_k_norm:
        raw_k = rms_normalize_no_weight(raw_k, eps=float(layer_mod.config.rms_norm_eps))
    pooled = raw_k.view(1, 1, q_blk, block_size, -1).mean(dim=3)
    k_unrot = layer_mod.k_norm(pooled)  # [1, 1, q_blk, D]

    blk_pos = torch.arange(q_blk, dtype=torch.long) * block_size
    eff_pos = torch.clamp(blk_pos, min=q_pos - max_rel_dist).unsqueeze(0)  # [1, q_blk]
    k_clamped = apply_rope_from_positions(
        k_unrot,
        eff_pos,
        rope_theta=float(layer_mod.config.rope_theta),
        rotary_dim=int(layer_mod.config.rotary_dim),
    )

    h_q = h_all[:, q_pos : q_pos + 1, :]
    q_idx = layer_mod.project_q(h_q, torch.tensor([[q_pos]], dtype=torch.long))
    w_idx = layer_mod.project_w(h_q)
    scale = 1.0 / math.sqrt(int(layer_mod.config.head_dim))
    dots = torch.matmul(q_idx[0, :, 0, :].float(), k_clamped[0, 0, :, :].float().T) * scale
    relu_dots = torch.relu(dots)
    if w_idx is not None:
        scores = (relu_dots * w_idx[0, :, 0].float().unsqueeze(1)).sum(dim=0)
    else:
        scores = relu_dots.sum(dim=0)
    return scores


def _reference_abs_clamp_scores(
    layer_mod,
    h_all: torch.Tensor,
    q_pos: int,
    max_abs_pos: int,
    block_size: int = 4,
) -> torch.Tensor:
    """Wrong absolute Position ID clamp (p_b_eff = min(p_b, D)) for contrast verification."""
    q_blk = q_pos // block_size
    n_full_tokens = q_blk * block_size
    raw_k = layer_mod.project_k_raw(h_all[:, :n_full_tokens, :])
    if layer_mod.config.pre_pool_k_norm:
        raw_k = rms_normalize_no_weight(raw_k, eps=float(layer_mod.config.rms_norm_eps))
    pooled = raw_k.view(1, 1, q_blk, block_size, -1).mean(dim=3)
    k_unrot = layer_mod.k_norm(pooled)

    blk_pos = torch.arange(q_blk, dtype=torch.long) * block_size
    abs_clamped_pos = torch.clamp(blk_pos, max=max_abs_pos).unsqueeze(0)
    k_clamped = apply_rope_from_positions(
        k_unrot,
        abs_clamped_pos,
        rope_theta=float(layer_mod.config.rope_theta),
        rotary_dim=int(layer_mod.config.rotary_dim),
    )

    h_q = h_all[:, q_pos : q_pos + 1, :]
    q_idx = layer_mod.project_q(h_q, torch.tensor([[q_pos]], dtype=torch.long))
    w_idx = layer_mod.project_w(h_q)
    scale = 1.0 / math.sqrt(int(layer_mod.config.head_dim))
    dots = torch.matmul(q_idx[0, :, 0, :].float(), k_clamped[0, 0, :, :].float().T) * scale
    relu_dots = torch.relu(dots)
    if w_idx is not None:
        return (relu_dots * w_idx[0, :, 0].float().unsqueeze(1)).sum(dim=0)
    return relu_dots.sum(dim=0)


def test_rel_clamp_exact_equivalence_and_not_abs_clamp() -> None:
    for pre_pool in (True, False):
        bank = _build_bank(pre_pool_k_norm=pre_pool)
        device = torch.device("cpu")
        dtype = torch.float32
        max_len = 280
        prefill_len = 254  # Not divisible by 4, tests partial tail block -> full block during decode
        max_rel_dist = 64

        backend = StaticFusedSparseBackend(
            indexer_bank=bank,
            full_attention_layers=[3, 7, 11, 15],
            follower_to_leader={11: 7},
            rerank_followers=(11,),
            leader_rel_dist_clamp={7: max_rel_dist},
            max_cache_len=max_len,
            token_budget=32,
            candidate_budget=64,
            dtype=dtype,
            device=device,
        )

        torch.manual_seed(123)
        h_all = torch.randn(1, prefill_len + 8, 64, dtype=dtype)
        k_main = torch.randn(1, 2, max_len, 32, dtype=dtype)
        v_main = torch.randn(1, 2, max_len, 32, dtype=dtype)
        q_prefill = torch.randn(1, 4, prefill_len, 32, dtype=dtype)

        # Prefill L7 and L11
        pos_pre = torch.arange(prefill_len, dtype=torch.long).unsqueeze(0)
        for lid in (3, 7, 11, 15):
            backend.forward(
                AttentionInputs(
                    query=q_prefill,
                    key=k_main,
                    value=v_main,
                    hidden_states=h_all[:, :prefill_len, :],
                    layer_idx=lid,
                    scaling=1.0 / math.sqrt(32),
                    query_positions=pos_pre,
                    key_positions=pos_pre,
                    valid_mask=None,
                )
            )

        # Decode 6 steps across block boundary (254 -> 255 -> 256 -> 257 -> 258 -> 259)
        for step in range(6):
            q_pos = prefill_len + step
            q_tok = torch.randn(1, 4, 1, 32, dtype=dtype)
            h_tok = h_all[:, q_pos : q_pos + 1, :]
            qp = torch.tensor([[q_pos]], dtype=torch.long)
            kp = torch.arange(max_len, dtype=torch.long).unsqueeze(0)
            for lid in (3, 7, 11, 15):
                backend.forward(
                    AttentionInputs(
                        query=q_tok,
                        key=k_main,
                        value=v_main,
                        hidden_states=h_tok,
                        layer_idx=lid,
                        scaling=1.0 / math.sqrt(32),
                        query_positions=qp,
                        key_positions=kp,
                        valid_mask=None,
                    )
                )
            q_blk = q_pos // 4
            actual_scores = backend.candidate_buf.score_scratch_buf(7)[:q_blk]
            ref_rel = _reference_rel_clamp_scores(bank.get_layer(7), h_all, q_pos, max_rel_dist, block_size=4)
            ref_abs = _reference_abs_clamp_scores(bank.get_layer(7), h_all, q_pos, max_rel_dist, block_size=4)

            max_err = float((actual_scores - ref_rel).abs().max().item())
            assert max_err < 1e-4, f"pre_pool={pre_pool} step={step}: max_err={max_err}"

            # Check near-block region (q_pos - b*4 <= 64, e.g., b=55 -> p_b=220):
            # Relative clamp leaves b=55 unclamped, whereas absolute clamp would clamp p_b=220 -> 64.
            diff_vs_abs = float((actual_scores[50:q_blk] - ref_abs[50:q_blk]).abs().max().item())
            assert diff_vs_abs > 1e-3, f"Expected relative clamp to differ from abs clamp, got {diff_vs_abs}"


def test_l7_isolation_cache_accounting_and_tail_restore() -> None:
    bank = _build_bank(pre_pool_k_norm=True)
    device = torch.device("cpu")
    dtype = torch.bfloat16
    max_cache_len = 131072  # 32768 blocks of size 4

    cache_no_clamp = StaticIndexerKVCache(
        active_layers=[3, 7, 11, 15, 27],
        max_cache_len=max_cache_len,
        block_size=4,
        num_k_heads=1,
        head_dim=128,
        dtype=dtype,
        device=device,
    )
    cache_l7_clamp = StaticIndexerKVCache(
        active_layers=[3, 7, 11, 15, 27],
        max_cache_len=max_cache_len,
        block_size=4,
        num_k_heads=1,
        head_dim=128,
        dtype=dtype,
        device=device,
        unrot_layers=(7,),
    )
    assert cache_l7_clamp.has_unrot_layer(7) is True
    for lid in (3, 11, 15, 27):
        assert cache_l7_clamp.has_unrot_layer(lid) is False

    extra_bytes = cache_l7_clamp.allocated_bytes() - cache_no_clamp.allocated_bytes()
    expected_bytes = cache_l7_clamp.max_blocks * 1 * 128 * 2  # (max_cache_len // 4 + 1) * 256 bytes (~8.0002 MiB)
    assert extra_bytes == expected_bytes, f"extra_bytes={extra_bytes} expected={expected_bytes}"

    # Verify non-L7 layers are untouched and snapshot_indexer_cache_tail restores unrot_block_keys[7]
    small_cache = StaticIndexerKVCache(
        active_layers=[3, 7, 11, 15],
        max_cache_len=64,
        block_size=4,
        num_k_heads=1,
        head_dim=32,
        dtype=torch.float32,
        device=device,
        unrot_layers=(7,),
    )
    h = torch.randn(1, 30, 64)
    for lid in (3, 7, 11, 15):
        mod = bank.get_layer(lid)
        small_cache.prefill_layer(
            lid,
            mod.project_k_raw(h),
            k_norm=mod.k_norm,
            rope_theta=float(mod.config.rope_theta),
            rotary_dim=int(mod.config.rotary_dim),
            pre_pool_k_norm=True,
        )
    snap = snapshot_indexer_cache_tail(small_cache, start_blk=30 // 4)
    before_unrot = small_cache.unrot_block_keys(7).clone()

    # Mutate tail via 4 decode steps
    h_dec = torch.randn(1, 4, 64)
    mod7 = bank.get_layer(7)
    for s in range(4):
        small_cache.decode_update_inplace(
            7,
            mod7.project_k_raw(h_dec[:, s : s + 1, :]),
            torch.tensor([30 + s], dtype=torch.long),
            k_norm=mod7.k_norm,
            rope_theta=float(mod7.config.rope_theta),
            rotary_dim=int(mod7.config.rotary_dim),
            pre_pool_k_norm=True,
        )
    assert not torch.equal(small_cache.unrot_block_keys(7), before_unrot)

    # Restore via snapshot
    for dst, src in snap:
        dst.copy_(src)
    assert torch.equal(small_cache.unrot_block_keys(7), before_unrot)
