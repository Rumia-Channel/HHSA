"""CPU regression & contract verification tests for P0-1, P0-2, and P0-3 runtime optimizations."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hhsa.adapters.base import AttentionInputs
from hhsa.cache.hf_kivi_cache import HFKiviDynamicCache, QuantizedKVConfig, sparse_attention_from_kivi_slots
from hhsa.cache.hybrid_static_graph import (
    FullModelDecodeGraphRunner,
    StaticDensePartialGraphBackend,
    StaticFusedSparseBackend,
    compare_gdn_snapshots,
    snapshot_gdn_states,
)
from hhsa.cache.static_candidate_cache import StaticIndexerKVCache
from hhsa.core.indexer import IndexerBank, IndexerConfig, IndexerKVCache
from hhsa.eval.p0_runtime_ablation import build_p0_ablation_matrix
from hhsa.kernels.triton_fused_selection import (
    TILE_N,
    direct_expand_block_slots_to_tokens,
    fused_leader_score_select_expand,
    tile_local_topk_and_global_merge,
)


def _ref_global_topk_tiebreak(scores: torch.Tensor, k: int) -> list[int]:
    items = [
        (-float(scores[i].item()), i)
        for i in range(int(scores.numel()))
        if torch.isfinite(scores[i])
    ]
    items.sort()
    return [idx for _, idx in items[:k]]


@pytest.mark.parametrize("max_blocks", [64, TILE_N + 37, TILE_N * 3 + 19])
@pytest.mark.parametrize("mandatory_sink_blocks", [0, 1, 2])
def test_p02_tile_local_global_merge_exact_tiebreak_and_sinks(
    max_blocks: int, mandatory_sink_blocks: int
) -> None:
    torch.manual_seed(123)
    scores = torch.randint(0, 5, (max_blocks,), dtype=torch.float32)
    for s in range(mandatory_sink_blocks):
        scores[s] = -100.0
    q_blk = max_blocks - 7
    scores[q_blk:] = float("-inf")

    k_blks = 16
    c_blks = 48
    sel_ids, pool_ids = tile_local_topk_and_global_merge(
        scores,
        k_blks=k_blks,
        c_blks=c_blks,
        mandatory_sink_blocks=mandatory_sink_blocks,
        tile_size=TILE_N,
    )

    assert sel_ids.shape == (k_blks,)
    assert pool_ids.shape == (c_blks,)

    boosted = scores.clone()
    for s in range(mandatory_sink_blocks):
        if torch.isfinite(boosted[s]):
            boosted[s] = 1e30

    # Default enforce_sink_in_sel=True guarantees mandatory sink blocks in BOTH sel_ids and pool_ids
    ref_sel = _ref_global_topk_tiebreak(boosted, k_blks)
    got_sel = [int(x) for x in sel_ids.tolist() if x >= 0]
    assert got_sel == ref_sel
    assert len(got_sel) == len(set(got_sel))
    for s in range(mandatory_sink_blocks):
        assert s in got_sel

    ref_pool = set(_ref_global_topk_tiebreak(boosted, c_blks))
    got_pool = {int(x) for x in pool_ids.tolist() if x >= 0}
    assert got_pool == ref_pool
    for s in range(mandatory_sink_blocks):
        assert s in got_pool
    assert all(b < q_blk for b in got_sel)
    assert all(b < q_blk for b in got_pool)

    # Legacy enforce_sink_in_sel=False preserves old pre-fix behavior (sink only forced in pool_ids)
    sel_legacy, pool_legacy = tile_local_topk_and_global_merge(
        scores,
        k_blks=k_blks,
        c_blks=c_blks,
        mandatory_sink_blocks=mandatory_sink_blocks,
        enforce_sink_in_sel=False,
        tile_size=TILE_N,
    )
    assert [int(x) for x in sel_legacy.tolist() if x >= 0] == _ref_global_topk_tiebreak(scores, k_blks)
    assert {int(x) for x in pool_legacy.tolist() if x >= 0} == ref_pool


@pytest.mark.parametrize("tail_offset", [0, 1, 2, 3])
def test_p02_direct_expand_causality_tail_and_budget(tail_offset: int) -> None:
    r = 4
    q_blk = 200
    q_pos_int = q_blk * r + tail_offset
    q_pos = torch.tensor([q_pos_int], dtype=torch.long)
    token_budget = 64
    k_blks = token_budget // r

    sel_blks = torch.tensor([0, 5, 199, q_blk, 12, -1] + [-1] * (k_blks - 6), dtype=torch.int32)
    tok_slots = direct_expand_block_slots_to_tokens(
        sel_blks, q_pos, token_budget=token_budget, block_size=r
    )
    assert tok_slots.shape == (token_budget,)
    assert tok_slots.dtype == torch.int32

    tail_len = tail_offset + 1
    expected_tail = list(range(q_blk * r, q_pos_int + 1))
    assert tok_slots[:tail_len].tolist() == expected_tail

    valid_toks = [int(x) for x in tok_slots.tolist() if x >= 0]
    assert len(valid_toks) <= token_budget
    assert len(valid_toks) == len(set(valid_toks))
    assert all(0 <= t <= q_pos_int for t in valid_toks)
    for blk in (0, 5, 199, 12):
        for off in range(r):
            assert blk * r + off in valid_toks


@pytest.mark.parametrize("pre_pool_k_norm", [False, True])
def test_p02_static_indexer_kv_cache_bit_exact_vs_dynamic(pre_pool_k_norm: bool) -> None:
    torch.manual_seed(7)
    r = 4
    hk = 1
    d = 32
    prefill_len = 18
    decode_steps = 11
    total_len = prefill_len + decode_steps
    raw_all = torch.randn((1, hk, total_len, d), dtype=torch.float32)

    cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=hk,
        head_dim=d,
        block_size=r,
        rope_theta=10000.0,
        pre_pool_k_norm=pre_pool_k_norm,
    )
    bank = IndexerBank(hidden_size=64, num_layers=12, config=cfg, sparse_layers=[3]).eval()
    idx_mod = bank.get_layer(3)

    dyn_cache = IndexerKVCache()
    dyn_cache.update_blocks(
        3,
        raw_all[:, :, :prefill_len, :],
        torch.arange(prefill_len, dtype=torch.long).unsqueeze(0),
        torch.ones((1, prefill_len), dtype=torch.bool),
        block_size=r,
        k_norm=idx_mod.k_norm,
        rope_theta=cfg.rope_theta,
        rotary_dim=cfg.rotary_dim,
        pre_pool_k_norm=pre_pool_k_norm,
        rms_norm_eps=cfg.rms_norm_eps,
        expected_tk=prefill_len,
    )

    stat_cache = StaticIndexerKVCache(
        active_layers=[3],
        max_cache_len=64,
        block_size=r,
        num_k_heads=hk,
        head_dim=d,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    stat_cache.prefill_layer(
        3,
        raw_all[:, :, :prefill_len, :],
        k_norm=idx_mod.k_norm,
        rope_theta=cfg.rope_theta,
        rotary_dim=cfg.rotary_dim,
        pre_pool_k_norm=pre_pool_k_norm,
        rms_norm_eps=cfg.rms_norm_eps,
    )

    for step in range(decode_steps):
        pos = prefill_len + step
        tok_raw = raw_all[:, :, pos : pos + 1, :]
        dyn_blk, _, _ = dyn_cache.update_blocks(
            3,
            tok_raw,
            torch.tensor([[pos]], dtype=torch.long),
            torch.ones((1, 1), dtype=torch.bool),
            block_size=r,
            k_norm=idx_mod.k_norm,
            rope_theta=cfg.rope_theta,
            rotary_dim=cfg.rotary_dim,
            pre_pool_k_norm=pre_pool_k_norm,
            rms_norm_eps=cfg.rms_norm_eps,
            expected_tk=pos + 1,
        )
        stat_blk = stat_cache.decode_update_inplace(
            3,
            tok_raw,
            torch.tensor([pos], dtype=torch.long),
            k_norm=idx_mod.k_norm,
            rope_theta=cfg.rope_theta,
            rotary_dim=cfg.rotary_dim,
            pre_pool_k_norm=pre_pool_k_norm,
            rms_norm_eps=cfg.rms_norm_eps,
        )
        q_blk = pos // r
        assert dyn_blk.shape[2] >= q_blk
        diff = (dyn_blk[:, :, :q_blk, :] - stat_blk[:, :, :q_blk, :]).abs().max().item()
        assert diff == 0.0, f"Mismatch at step={step}, pos={pos}, q_blk={q_blk}: max_diff={diff}"


@pytest.mark.parametrize("k_bits,v_bits", [(8, 4), (4, 4)])
def test_p02_fused_selection_kivi_group_boundary_compatibility(k_bits: int, v_bits: int) -> None:
    torch.manual_seed(99)
    hq, hkv, d = 8, 2, 64
    r = 4
    seq_len = 263
    kivi = HFKiviDynamicCache(
        QuantizedKVConfig(
            bits=k_bits,
            key_bits=k_bits,
            value_bits=v_bits,
            group_size=64,
            quantize_recent_window=128,
            key_quant_axis="per_channel",
            value_quant_axis="per_token",
            sink_tokens=4,
        )
    )
    k_all = torch.randn((1, hkv, seq_len, d), dtype=torch.float32)
    v_all = torch.randn((1, hkv, seq_len, d), dtype=torch.float32)
    kivi.update(k_all, v_all, layer_idx=0)

    q_idx = torch.randn((1, 4, 1, 32), dtype=torch.float32)
    k_idx = torch.randn((1, 1, seq_len // r + 4, 32), dtype=torch.float32)
    w_idx = torch.rand((1, 4, 1), dtype=torch.float32)
    q_pos = torch.tensor([seq_len - 1], dtype=torch.long)

    sel = fused_leader_score_select_expand(
        q_idx,
        k_idx,
        w_idx,
        q_pos,
        block_size=r,
        token_budget=128,
        candidate_budget=256,
        mandatory_sink_blocks=1,
    )
    q_main = torch.randn((1, hq, 1, d), dtype=torch.float32)
    out = sparse_attention_from_kivi_slots(
        q_main,
        kivi.kivi,
        0,
        sel.token_slots.to(torch.long),
        scaling=d**-0.5,
        unique_slots=True,
    )
    assert out.shape == (1, hq, 1, d)
    assert torch.isfinite(out).all()


def test_p01_static_fused_backend_leader_follower_cpu_flow() -> None:
    torch.manual_seed(17)
    cfg = IndexerConfig(num_q_heads=4, num_k_heads=1, head_dim=16, block_size=4)
    bank = IndexerBank(hidden_size=32, num_layers=16, config=cfg, sparse_layers=[3, 7]).eval()
    backend = StaticFusedSparseBackend(
        indexer_bank=bank,
        full_attention_layers=[3, 7, 11],
        follower_to_leader={11: 7},
        max_cache_len=64,
        token_budget=16,
        candidate_budget=32,
        mandatory_sink_blocks=1,
        dtype=torch.float32,
        device=torch.device("cpu"),
        enable_partial_graph=False,
    )
    tq = 20
    hq, hkv, d = 4, 2, 16
    k_buf = torch.zeros((1, hkv, 64, d), dtype=torch.float32)
    v_buf = torch.zeros((1, hkv, 64, d), dtype=torch.float32)
    k_buf[:, :, :tq, :] = torch.randn((1, hkv, tq, d))
    v_buf[:, :, :tq, :] = torch.randn((1, hkv, tq, d))
    h_pre = torch.randn((1, tq, 32))
    q_pre = torch.randn((1, hq, tq, d))
    for lid in (3, 7, 11):
        out = backend(
            AttentionInputs(
                query=q_pre,
                key=k_buf,
                value=v_buf,
                hidden_states=h_pre,
                query_positions=torch.arange(tq).unsqueeze(0),
                key_positions=torch.arange(64).unsqueeze(0),
                valid_mask=torch.ones((1, 64), dtype=torch.bool),
                layer_idx=lid,
                scaling=d**-0.5,
            )
        )
        assert out.output.shape == (1, hq, tq, d)
        assert torch.isfinite(out.output).all()

    for step in range(6):
        pos = tq + step
        k_buf[:, :, pos : pos + 1, :] = torch.randn((1, hkv, 1, d))
        v_buf[:, :, pos : pos + 1, :] = torch.randn((1, hkv, 1, d))
        h_dec = torch.randn((1, 1, 32))
        q_dec = torch.randn((1, hq, 1, d))
        for lid in (3, 7, 11):
            out = backend(
                AttentionInputs(
                    query=q_dec,
                    key=k_buf,
                    value=v_buf,
                    hidden_states=h_dec,
                    query_positions=torch.tensor([[pos]], dtype=torch.long),
                    key_positions=torch.arange(64).unsqueeze(0),
                    valid_mask=torch.ones((1, 64), dtype=torch.bool),
                    layer_idx=lid,
                    scaling=d**-0.5,
                )
            )
            assert out.output.shape == (1, hq, 1, d)
            assert torch.isfinite(out.output).all()
        assert torch.equal(
            backend.candidate_buf.read_follower_tokens(7),
            backend.candidate_buf.token_slots_buf(7),
        )


def test_p01_gdn_snapshot_and_strict_no_silent_fallback_audit() -> None:
    c1 = SimpleNamespace(
        layers=[
            SimpleNamespace(
                conv_states=[torch.tensor([[1.0, 2.0]])],
                recurrent_states=[torch.tensor([[3.0, 4.0]])],
            )
        ]
    )
    c2 = SimpleNamespace(
        layers=[
            SimpleNamespace(
                conv_states=[torch.tensor([[1.0, 2.0]])],
                recurrent_states=[torch.tensor([[3.0, 4.0]])],
            )
        ]
    )
    c3 = SimpleNamespace(
        layers=[
            SimpleNamespace(
                conv_states=[torch.tensor([[1.0, 2.0]])],
                recurrent_states=[torch.tensor([[3.0, 4.0001]])],
            )
        ]
    )
    s1 = snapshot_gdn_states(c1)
    assert compare_gdn_snapshots(s1, snapshot_gdn_states(c2))["bit_exact"] is True
    cmp_diff = compare_gdn_snapshots(s1, snapshot_gdn_states(c3))
    assert cmp_diff["bit_exact"] is False
    assert cmp_diff["max_abs_diff"] > 0.0

    runner = FullModelDecodeGraphRunner(
        torch.nn.Identity(), cache=None, device=torch.device("cpu")  # type: ignore[arg-type]
    )
    audit = runner.capture(torch.tensor([[1]]), start_pos=16)
    assert audit.captured is False
    assert audit.fallback_to_eager is True
    assert audit.graph_replay_count == 0
    assert audit.capture_error is not None
    with pytest.raises(RuntimeError, match="uncaptured CUDA Graph"):
        runner.replay()

    pg_dense = StaticDensePartialGraphBackend(full_attention_layers=[3, 7])
    pg_dense.reset_state(warmup_steps=1)
    q = torch.randn((1, 4, 1, 16))
    k = torch.randn((1, 2, 32, 16))
    v = torch.randn((1, 2, 32, 16))
    for lid in (3, 7):
        out = pg_dense(
            AttentionInputs(
                query=q,
                key=k,
                value=v,
                hidden_states=torch.randn((1, 1, 32)),
                query_positions=torch.tensor([[10]], dtype=torch.long),
                key_positions=torch.arange(32).unsqueeze(0),
                valid_mask=torch.ones((1, 32), dtype=torch.bool),
                layer_idx=lid,
                scaling=16**-0.5,
            )
        )
        assert out.output.shape == (1, 4, 1, 16)
    pg_audit = pg_dense.get_partial_graph_audit()
    assert pg_audit.captured is False
    assert pg_audit.fallback_to_eager is True
    assert pg_audit.capture_error is not None


def test_p03_ablation_matrix_and_zero_cupti_ast_guard() -> None:
    matrix = build_p0_ablation_matrix(lengths=(4096, 16384, 32768))
    arms = {row["arm"] for row in matrix}
    assert arms == {"dense_bf16", "independent_qsa_bf16", "hhsa_selective_g4_bf16"}
    hhsa_modes = {row["ablation_mode"] for row in matrix if row["arm"] == "hhsa_selective_g4_bf16"}
    qsa_modes = {row["ablation_mode"] for row in matrix if row["arm"] == "independent_qsa_bf16"}
    dense_modes = {row["ablation_mode"] for row in matrix if row["arm"] == "dense_bf16"}
    assert hhsa_modes == {"A", "B", "C", "D", "E"}
    assert qsa_modes == {"A", "B", "C", "D", "E"}
    assert dense_modes == {"A", "B", "C"}

    repo_root = Path(__file__).resolve().parents[1]
    p0_files = [
        repo_root / "src/hhsa/kernels/triton_fused_selection.py",
        repo_root / "src/hhsa/cache/static_candidate_cache.py",
        repo_root / "src/hhsa/cache/hybrid_static_graph.py",
        repo_root / "src/hhsa/eval/p0_runtime_ablation.py",
    ]
    for fpath in p0_files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "profiler" not in alias.name.lower()
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                assert "profiler" not in mod
                for alias in node.names:
                    assert alias.name.lower() not in {"profile", "profileractivity", "record_function"}
            elif isinstance(node, ast.Attribute):
                assert node.attr.lower() not in {"profiler", "profileractivity"}
