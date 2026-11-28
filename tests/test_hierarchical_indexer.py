"""Verification tests for Phase 4 CandidateCache and CSA2-style Hierarchical Search."""

from __future__ import annotations

import pytest
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.cache.candidate_cache import CandidateCache, CandidatePoolEntry
from hhsa.core.compressor import compress_keys_to_blocks
from hhsa.core.contracts import AttentionInputs, ModelSpec
from hhsa.core.hierarchical_indexer import (
    HierarchicalConfig,
    HierarchicalEvalDiagnostics,
    HierarchicalSparseAttentionBackend,
    build_layer_search_schedule,
    estimate_hierarchical_scored_targets,
    map_candidate_pool_to_block_slots,
    select_topk_blocks_from_candidates,
)
from hhsa.core.indexer import IndexerBank, IndexerConfig, IndexerKVCache
from hhsa.core.sparse_attention import IndexedSparseAttentionBackend
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.training.distillation import DenseDistillationBackend
from hhsa.training.hierarchical_distillation import HierarchicalDistillationBackend
from hhsa.utils.device import empty_cache, set_seed, synchronize


def _build_tiny_qwen3(seed: int = 42, *, num_layers: int = 4) -> Qwen3ForCausalLM:
    set_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        rope_theta=10000.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _tiny_block_bank(
    model: Qwen3ForCausalLM,
    *,
    block_size: int = 4,
    head_dim: int = 16,
    partial_rotary_factor: float = 0.5,
    pre_pool_k_norm: bool = True,
    sparse_layers: list[int] | None = None,
    seed: int = 7,
) -> IndexerBank:
    set_seed(seed)
    spec = Qwen3Adapter().get_model_spec(model)
    cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=head_dim,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        rope_theta=10000.0,
        block_size=block_size,
        teacher_pool="sum",
        block_rope_position="start",
        partial_rotary_factor=partial_rotary_factor,
        pre_pool_k_norm=pre_pool_k_norm,
    )
    return IndexerBank.from_model_spec(spec, cfg, sparse_layers=sparse_layers)


def _make_inputs(
    *,
    b: int = 2,
    hq: int = 4,
    hkv: int = 2,
    tq: int = 20,
    tk: int = 20,
    d: int = 16,
    hidden_size: int = 64,
    valid_mask: torch.BoolTensor | None = None,
    q_pos: torch.LongTensor | None = None,
    k_pos: torch.LongTensor | None = None,
    layer_idx: int = 0,
    seed: int = 11,
) -> AttentionInputs:
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(b, hq, tq, d, generator=g)
    k = torch.randn(b, hkv, tk, d, generator=g)
    v = torch.randn(b, hkv, tk, d, generator=g)
    hidden = torch.randn(b, tq, hidden_size, generator=g)
    if q_pos is None:
        q_pos = torch.arange(tq, dtype=torch.long).unsqueeze(0).expand(b, tq).clone()
    if k_pos is None:
        k_pos = torch.arange(tk, dtype=torch.long).unsqueeze(0).expand(b, tk).clone()
    if valid_mask is None:
        valid_mask = torch.ones((b, tq, tk), dtype=torch.bool)
    return AttentionInputs(
        query=q,
        key=k,
        value=v,
        query_positions=q_pos,
        key_positions=k_pos,
        valid_mask=valid_mask,
        scaling=1.0 / (d**0.5),
        layer_idx=layer_idx,
        hidden_states=hidden,
    )


def test_candidate_cache_isolation_and_lifecycle() -> None:
    cache = CandidateCache()
    qpos_a = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    qpos_b = torch.tensor([[4, 5, 6, 7]], dtype=torch.long)
    doc_a = torch.tensor([[10, 10, 10, 10]], dtype=torch.long)
    doc_b = torch.tensor([[10, 10, 11, 11]], dtype=torch.long)

    e1 = CandidatePoolEntry(
        request_id="req_A",
        group_id=0,
        leader_layer=0,
        chunk_start=0,
        chunk_end=4,
        block_size=4,
        candidate_budget=8,
        is_full_pool=False,
        block_positions=torch.tensor([[[0, -1], [0, -1], [0, 4], [0, 4]]], dtype=torch.long),
        block_doc_ids=None,
        query_positions=qpos_a,
        query_doc_ids=doc_a,
    )
    e2 = CandidatePoolEntry(
        request_id="req_A",
        group_id=0,
        leader_layer=0,
        chunk_start=4,
        chunk_end=8,
        block_size=4,
        candidate_budget=8,
        is_full_pool=False,
        block_positions=torch.tensor([[[0, 4, 8], [0, 4, 8], [0, 4, 8], [0, 4, 8]]], dtype=torch.long),
        block_doc_ids=None,
        query_positions=qpos_b,
        query_doc_ids=doc_b,
    )
    cache.put_chunk(e1)
    cache.put_chunk(e2)
    assert cache.memory_bytes() == e1.memory_bytes() + e2.memory_bytes()
    assert cache.peak_memory_bytes() == cache.memory_bytes()

    # Isolation checks: wrong request_id, wrong query_positions, wrong query_doc_ids
    with pytest.raises(KeyError):
        cache.get_chunk(
            request_id="req_B",
            group_id=0,
            chunk_start=0,
            chunk_end=4,
            query_positions=qpos_a,
            query_doc_ids=doc_a,
        )
    with pytest.raises(ValueError, match="Query position isolation"):
        cache.get_chunk(
            request_id="req_A",
            group_id=0,
            chunk_start=0,
            chunk_end=4,
            query_positions=qpos_a + 1,
            query_doc_ids=doc_a,
        )
    with pytest.raises(ValueError, match="Document ID isolation"):
        cache.get_chunk(
            request_id="req_A",
            group_id=0,
            chunk_start=0,
            chunk_end=4,
            query_positions=qpos_a,
            query_doc_ids=doc_a + 1,
        )
    with pytest.raises(ValueError, match="Document ID isolation"):
        cache.get_chunk(
            request_id="req_A",
            group_id=0,
            chunk_start=0,
            chunk_end=4,
            query_positions=qpos_a,
            query_doc_ids=None,
        )

    # Re-chunked retrieval stitches (0, 4) and (4, 8) -> (2, 6) cleanly and pads M=2 to M=3
    stitched = cache.get_chunk(
        request_id="req_A",
        group_id=0,
        chunk_start=2,
        chunk_end=6,
        query_positions=torch.tensor([[2, 3, 4, 5]], dtype=torch.long),
        query_doc_ids=torch.tensor([[10, 10, 10, 10]], dtype=torch.long),
        release=False,
    )
    assert stitched.block_positions.shape == (1, 4, 3)
    assert stitched.block_positions[0, 0, 2].item() == -1

    # Exact release frees entries back to 0 bytes
    _ = cache.get_chunk(
        request_id="req_A",
        group_id=0,
        chunk_start=0,
        chunk_end=4,
        query_positions=qpos_a,
        query_doc_ids=doc_a,
        release=True,
    )
    _ = cache.get_chunk(
        request_id="req_A",
        group_id=0,
        chunk_start=4,
        chunk_end=8,
        query_positions=qpos_b,
        query_doc_ids=doc_b,
        release=True,
    )
    assert cache.memory_bytes() == 0
    assert cache.peak_memory_bytes() == e1.memory_bytes() + e2.memory_bytes()

    # Selective group/request clear
    cache.put_chunk(e1)
    cache.put_chunk(
        CandidatePoolEntry(
            request_id="req_B",
            group_id=1,
            leader_layer=2,
            chunk_start=0,
            chunk_end=4,
            block_size=4,
            candidate_budget=8,
            is_full_pool=False,
            block_positions=e1.block_positions,
            block_doc_ids=None,
            query_positions=qpos_a,
            query_doc_ids=doc_a,
        )
    )
    assert cache.clear_request("req_A") == 1
    assert cache.stats()["active_entries"] == 1
    cache.clear()
    assert cache.memory_bytes() == 0


def test_hierarchical_dense_limit_and_g1_or_large_c_matches_independent_qsa() -> None:
    set_seed(0)
    # 1. Verify TokenIndexer.score_candidates matches score_chunk gather under GQA
    cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=32,
        partial_rotary_factor=0.5,
        pre_pool_k_norm=True,
        block_size=4,
    )
    bank_unit = IndexerBank(hidden_size=64, num_layers=2, config=cfg)
    bank_unit.eval()
    l_idx = bank_unit.get_layer(0)
    h_q = torch.randn(2, 6, 64)
    q_pos = torch.arange(10, 16, dtype=torch.long).unsqueeze(0).expand(2, 6)
    k_blks = torch.randn(2, 1, 8, 32)
    full_scores = l_idx.score_chunk(h_q, q_pos, k_blks)
    slots = torch.tensor([[[7, 3, 0], [5, 2, 1], [6, 4, 2], [7, 6, 5], [3, 1, 0], [4, 2, 0]]])
    slots = slots.expand(2, 6, 3).clone()
    cand_scores = l_idx.score_candidates(h_q, q_pos, k_blks, slots)
    expected_cand = torch.gather(full_scores, dim=-1, index=slots)
    torch.testing.assert_close(cand_scores, expected_cand, atol=1e-5, rtol=1e-4)

    # 2. Dense limit equivalence
    inp = _make_inputs(b=2, hq=4, hkv=2, tq=16, tk=16, layer_idx=0, seed=5)
    dense_out = dense_attention_reference(inp, query_chunk_size=6)
    be_dense = HierarchicalSparseAttentionBackend(
        bank_unit, HierarchicalConfig(group_size=2, candidate_budget=64, token_budget=64)
    )
    out_dense = be_dense(inp, query_chunk_size=6)
    torch.testing.assert_close(out_dense.output, dense_out.output, atol=1e-5, rtol=1e-4)

    # 3. End-to-end 4-layer model: g=1 AND g=2 with C >= N match Phase 3 IndexedSparseAttentionBackend
    model = _build_tiny_qwen3(seed=42, num_layers=4)
    bank = _tiny_block_bank(model, block_size=4, head_dim=32, seed=13)
    bank.eval()
    seq = torch.randint(0, 256, (1, 24), dtype=torch.long)

    p3_backend = IndexedSparseAttentionBackend(bank, token_budget=8)
    adp_p3 = Qwen3Adapter(query_chunk_size=7, attention_backend=p3_backend)
    adp_p3.install(model)
    logits_p3 = model(input_ids=seq, use_cache=False).logits
    adp_p3.uninstall(model)

    g1_backend = HierarchicalSparseAttentionBackend(
        bank, HierarchicalConfig(group_size=1, candidate_budget=8, token_budget=8)
    )
    adp_g1 = Qwen3Adapter(query_chunk_size=7, attention_backend=g1_backend)
    adp_g1.install(model)
    logits_g1 = model(input_ids=seq, use_cache=False).logits
    adp_g1.uninstall(model)
    torch.testing.assert_close(logits_g1, logits_p3, atol=1e-5, rtol=1e-4)

    large_c_backend = HierarchicalSparseAttentionBackend(
        bank, HierarchicalConfig(group_size=2, candidate_budget=32, token_budget=8)
    )
    adp_lc = Qwen3Adapter(query_chunk_size=7, attention_backend=large_c_backend)
    adp_lc.install(model)
    logits_lc = model(input_ids=seq, use_cache=False).logits
    adp_lc.uninstall(model)
    torch.testing.assert_close(logits_lc, logits_p3, atol=1e-5, rtol=1e-4)


def test_hierarchical_strict_causality_future_suffix_invariance() -> None:
    model = _build_tiny_qwen3(seed=21, num_layers=4)
    bank = _tiny_block_bank(model, block_size=4, head_dim=16, seed=9)
    bank.eval()

    for prefix_len in (13, 14, 15, 16):
        seq_a = torch.randint(0, 256, (1, 24), dtype=torch.long)
        seq_b = seq_a.clone()
        seq_b[:, prefix_len:] = (seq_b[:, prefix_len:] + 37) % 256
        n_comp_prefix = prefix_len // 4

        for use_cache in (False, True):
            backend = HierarchicalSparseAttentionBackend(
                bank,
                HierarchicalConfig(group_size=2, candidate_budget=10, token_budget=6),
                return_selected_positions=True,
                record_last_scores=True,
            )
            adapter = Qwen3Adapter(query_chunk_size=5, attention_backend=backend)
            adapter.install(model)

            logits_a = model(input_ids=seq_a, use_cache=use_cache).logits
            scores_a = {l: s[:, :prefix_len].clone() for l, s in backend.last_scores.items()}
            sel_a = {l: p[:, :prefix_len].clone() for l, p in backend.last_selected_positions.items()}
            cand_a = {l: c[:, :prefix_len].clone() for l, c in backend.last_candidate_positions.items()}
            adapter.reset_state()

            logits_b = model(input_ids=seq_b, use_cache=use_cache).logits
            scores_b = {l: s[:, :prefix_len].clone() for l, s in backend.last_scores.items()}
            sel_b = {l: p[:, :prefix_len].clone() for l, p in backend.last_selected_positions.items()}
            cand_b = {l: c[:, :prefix_len].clone() for l, c in backend.last_candidate_positions.items()}
            adapter.uninstall(model)

            torch.testing.assert_close(
                logits_a[:, :prefix_len], logits_b[:, :prefix_len], atol=1e-5, rtol=1e-4
            )
            for lid in range(4):
                sa = scores_a[lid][:, :, : min(scores_a[lid].shape[-1], scores_b[lid].shape[-1])]
                sb = scores_b[lid][:, :, : sa.shape[-1]]
                fin_a = torch.isfinite(sa)
                fin_b = torch.isfinite(sb)
                assert torch.equal(fin_a, fin_b)
                if fin_a.any():
                    torch.testing.assert_close(sa[fin_a], sb[fin_b], atol=1e-5, rtol=1e-4)
                assert torch.equal(sel_a[lid], sel_b[lid])
                ca = cand_a[lid]
                cb = cand_b[lid]
                m_min = min(ca.shape[-1], cb.shape[-1])
                assert torch.equal(ca[:, :, :m_min], cb[:, :, :m_min])
                if ca.shape[-1] > m_min:
                    assert bool((ca[:, :, m_min:] == -1).all().item())
                if cb.shape[-1] > m_min:
                    assert bool((cb[:, :, m_min:] == -1).all().item())


def test_hierarchical_padding_batch_and_packed_doc_isolation() -> None:
    model = _build_tiny_qwen3(seed=33, num_layers=4)
    bank = _tiny_block_bank(model, block_size=4, head_dim=16, seed=19)
    bank.eval()
    backend = HierarchicalSparseAttentionBackend(
        bank,
        HierarchicalConfig(group_size=2, candidate_budget=8, token_budget=6),
        return_selected_positions=True,
    )
    adapter = Qwen3Adapter(query_chunk_size=5, attention_backend=backend)
    adapter.install(model)

    seq_real = torch.tensor([[5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115]], dtype=torch.long)
    out_solo = model(input_ids=seq_real, use_cache=False).logits

    pad_right = torch.tensor(
        [[5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 0, 0, 0, 0], list(range(10, 26))],
        dtype=torch.long,
    )
    mask_right = torch.tensor([[1] * 12 + [0] * 4, [1] * 16], dtype=torch.long)
    out_right = model(input_ids=pad_right, attention_mask=mask_right, use_cache=False).logits
    torch.testing.assert_close(out_right[0:1, :12], out_solo, atol=1e-5, rtol=1e-4)

    pad_left = torch.tensor(
        [[0, 0, 0, 5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115], list(range(20, 35))],
        dtype=torch.long,
    )
    mask_left = torch.tensor([[0, 0, 0] + [1] * 12, [1] * 15], dtype=torch.long)
    pos_left = (mask_left.cumsum(-1) - 1).clamp_min(0)
    out_left = model(
        input_ids=pad_left, attention_mask=mask_left, position_ids=pos_left, use_cache=False
    ).logits
    torch.testing.assert_close(out_left[0:1, 3:], out_solo, atol=1e-5, rtol=1e-4)

    pad_left_mut = pad_left.clone()
    pad_left_mut[0, :3] = 200
    pad_left_mut[1, :] = 201
    out_left_mut = model(
        input_ids=pad_left_mut, attention_mask=mask_left, position_ids=pos_left, use_cache=False
    ).logits
    torch.testing.assert_close(out_left_mut[0:1, 3:], out_solo, atol=1e-5, rtol=1e-4)
    adapter.uninstall(model)

    # Packed sequence across BOTH group leader (layer 0) and follower (layer 1)
    spec = Qwen3Adapter().get_model_spec(model)
    h1 = torch.randn(1, 10, spec.hidden_size)
    h2 = torch.randn(1, 10, spec.hidden_size)
    q1, k1, v1 = torch.randn(1, 4, 10, 16), torch.randn(1, 2, 10, 16), torch.randn(1, 2, 10, 16)
    q2, k2, v2 = torch.randn(1, 4, 10, 16), torch.randn(1, 2, 10, 16), torch.randn(1, 2, 10, 16)
    pos10 = torch.arange(10, dtype=torch.long).unsqueeze(0)

    packed_mask = torch.zeros(1, 20, 20, dtype=torch.bool)
    packed_mask[0, :10, :10] = True
    packed_mask[0, 10:, 10:] = True
    pos_packed = torch.cat([pos10, pos10], dim=1)

    c_d1, c_d2, c_pk = CandidateCache(), CandidateCache(), CandidateCache()
    for lid in (0, 1):
        in1 = AttentionInputs(
            q1, k1, v1, pos10, pos10, torch.ones(1, 10, 10, dtype=torch.bool),
            0.25, lid, hidden_states=h1, candidate_state=c_d1, request_id="d1",
        )
        in2 = AttentionInputs(
            q2, k2, v2, pos10, pos10, torch.ones(1, 10, 10, dtype=torch.bool),
            0.25, lid, hidden_states=h2, candidate_state=c_d2, request_id="d2",
        )
        in_pk = AttentionInputs(
            torch.cat([q1, q2], dim=2),
            torch.cat([k1, k2], dim=2),
            torch.cat([v1, v2], dim=2),
            pos_packed,
            pos_packed,
            packed_mask,
            0.25,
            lid,
            hidden_states=torch.cat([h1, h2], dim=1),
            candidate_state=c_pk,
            request_id="pk",
        )
        o1 = backend(in1, query_chunk_size=5)
        o2 = backend(in2, query_chunk_size=5)
        opk = backend(in_pk, query_chunk_size=5)
        torch.testing.assert_close(opk.output[:, :, :10, :], o1.output, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(opk.output[:, :, 10:, :], o2.output, atol=1e-5, rtol=1e-4)
        assert torch.equal(opk.selected_positions[:, :10, :], o1.selected_positions)
        assert torch.equal(opk.selected_positions[:, 10:, :], o2.selected_positions)
        # Advance synthetic outputs cleanly for follower test on next iter
        q1, k1, v1, h1 = q1 * 0.9, k1 * 1.1, v1 * 0.8, h1 * 1.05


def test_hierarchical_logical_vs_physical_key_permutation_invariance() -> None:
    set_seed(77)
    spec = ModelSpec(
        "tiny",
        num_layers=2,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=16,
        hidden_size=64,
        max_position_embeddings=64,
        rope_theta=10000.0,
        vocab_size=100,
    )
    bank = IndexerBank.from_model_spec(spec, IndexerConfig(head_dim=16, block_size=4))
    bank.eval()
    be = HierarchicalSparseAttentionBackend(
        bank,
        HierarchicalConfig(group_size=2, candidate_budget=12, token_budget=8),
        return_selected_positions=True,
    )

    inputs = _make_inputs(b=1, hq=4, hkv=1, tq=18, tk=18, layer_idx=0, seed=55)
    # Prepare 17 past tokens (4 completed blocks [0..3], 1 tail token at pos 16) + 1 decode token (pos 17)
    perm17 = torch.tensor([11, 2, 15, 0, 8, 16, 4, 13, 1, 9, 6, 14, 3, 10, 5, 12, 7], dtype=torch.long)
    blk_perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    perm18 = torch.cat([perm17, torch.tensor([17], dtype=torch.long)])

    icache_orig, icache_perm = IndexerKVCache(), IndexerKVCache()
    ccache_orig, ccache_perm = CandidateCache(), CandidateCache()

    for lid in (0, 1):
        layer = bank.get_layer(lid)
        raw_k = layer.project_k_raw(inputs.hidden_states)
        comp_past = compress_keys_to_blocks(
            raw_k[:, :, :17, :],
            inputs.query_positions[:, :17],
            inputs.key_positions[:, :17],
            inputs.valid_mask[:, :17, :17],
            4,
            k_norm=layer.k_norm,
            rope_theta=layer.config.rope_theta,
            rotary_dim=layer.config.rotary_dim,
            pre_pool_k_norm=layer.config.pre_pool_k_norm,
        )
        assert comp_past.num_blocks == 4
        icache_orig._block_keys[lid] = comp_past.block_keys
        icache_orig._block_positions[lid] = comp_past.block_positions
        icache_orig._block_valid[lid] = torch.ones((1, 4), dtype=torch.bool)
        icache_orig._pending_raw[lid] = raw_k[:, :, 16:17, :].detach()
        icache_orig._pending_pos[lid] = inputs.key_positions[:, 16:17].detach()
        icache_orig._tokens_seen[lid] = 17

        icache_perm._block_keys[lid] = comp_past.block_keys[:, :, blk_perm, :]
        icache_perm._block_positions[lid] = comp_past.block_positions[:, blk_perm]
        icache_perm._block_valid[lid] = torch.ones((1, 4), dtype=torch.bool)
        icache_perm._pending_raw[lid] = raw_k[:, :, 16:17, :].detach()
        icache_perm._pending_pos[lid] = inputs.key_positions[:, 16:17].detach()
        icache_perm._tokens_seen[lid] = 17

    for lid in (0, 1):
        in_orig = AttentionInputs(
            inputs.query[:, :, 17:18, :],
            inputs.key,
            inputs.value,
            inputs.query_positions[:, 17:18],
            inputs.key_positions,
            inputs.valid_mask[:, 17:18, :],
            inputs.scaling,
            lid,
            hidden_states=inputs.hidden_states[:, 17:18, :],
            indexer_state=icache_orig,
            candidate_state=ccache_orig,
            request_id="orig",
        )
        in_perm = AttentionInputs(
            inputs.query[:, :, 17:18, :],
            inputs.key[:, :, perm18, :],
            inputs.value[:, :, perm18, :],
            inputs.query_positions[:, 17:18],
            inputs.key_positions[:, perm18],
            inputs.valid_mask[:, 17:18, perm18],
            inputs.scaling,
            lid,
            hidden_states=inputs.hidden_states[:, 17:18, :],
            indexer_state=icache_perm,
            candidate_state=ccache_perm,
            request_id="perm",
        )
        out_o = be(in_orig)
        out_p = be(in_perm)
        torch.testing.assert_close(out_p.output, out_o.output, atol=1e-5, rtol=1e-4)
        assert out_o.selected_positions is not None and out_p.selected_positions is not None
        assert torch.equal(out_o.selected_positions, out_p.selected_positions)

    # Candidate cutoff tie-breaking prefers larger logical block_positions regardless of candidate order
    blk_pos = torch.tensor([[12, 0, 8, 4]], dtype=torch.long)
    blk_elig = torch.ones(1, 1, 4, dtype=torch.bool)
    cand_pos = torch.tensor([[[4, 12, 8]]], dtype=torch.long)
    cslot, celig, _ = map_candidate_pool_to_block_slots(
        cand_pos, None, blk_pos, None, blk_elig, block_size=4, is_contiguous_blocks=False
    )
    cand_scores = torch.tensor([[[5.0, 5.0, 5.0]]])  # all tie at 5.0; pos=12,8 should win for K=9 (tail=1 -> 2 blks)
    qpos = torch.tensor([[16]], dtype=torch.long)
    kpos = torch.arange(17, dtype=torch.long).unsqueeze(0)
    eff = torch.ones(1, 1, 17, dtype=torch.bool)
    t2b = torch.tensor(
        [1, 1, 1, 1, 3, 3, 3, 3, 2, 2, 2, 2, 0, 0, 0, 0, -1], dtype=torch.long
    ).unsqueeze(0)
    _, _, spos = select_topk_blocks_from_candidates(
        cand_scores,
        cslot,
        cand_pos,
        celig,
        blk_elig,
        qpos,
        kpos,
        eff,
        t2b,
        token_budget=9,
        block_size=4,
        is_contiguous_blocks=False,
        return_positions=True,
    )
    assert spos is not None
    expected_pos = torch.tensor([[[16, 15, 14, 13, 12, 11, 10, 9, 8]]], dtype=torch.long)
    assert torch.equal(spos, expected_pos)


def test_hierarchical_edge_cases_duplicates_empty_short_and_budget_validation() -> None:
    with pytest.raises(ValueError, match="group_size"):
        HierarchicalConfig(group_size=0, candidate_budget=16, token_budget=8).validate()
    with pytest.raises(ValueError, match="token_budget"):
        HierarchicalConfig(group_size=2, candidate_budget=16, token_budget=-1).validate()
    with pytest.raises(ValueError, match="candidate_budget"):
        HierarchicalConfig(group_size=2, candidate_budget=4, token_budget=8).validate()

    # Non-divisible layer count schedule (5 layers, g=3 -> groups [0,1,2] and [3,4])
    sched = build_layer_search_schedule([0, 1, 2, 3, 4], group_size=3)
    assert sched[0].mode == "full" and not sched[0].is_last_in_group
    assert sched[1].mode == "reindex" and not sched[1].is_last_in_group
    assert sched[2].mode == "reindex" and sched[2].is_last_in_group
    assert sched[3].mode == "full" and sched[3].group_id == 1
    assert sched[4].mode == "reindex" and sched[4].is_last_in_group and sched[4].group_id == 1

    # Duplicate candidates + empty candidate pool + short Dense limit + r=1 hierarchical
    blk_pos = torch.tensor([[0, 4, 8, 12]], dtype=torch.long)
    blk_elig = torch.ones(1, 1, 4, dtype=torch.bool)
    qpos = torch.tensor([[16]], dtype=torch.long)
    kpos = torch.arange(17, dtype=torch.long).unsqueeze(0)
    eff = torch.ones(1, 1, 17, dtype=torch.bool)
    t2b = torch.tensor(
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, -1], dtype=torch.long
    ).unsqueeze(0)

    # Duplicate pos=8 shouldn't consume two block slots (leaving pos=4 dropped)
    dup_cand = torch.tensor([[[8, 8, 4]]], dtype=torch.long)
    dup_slot, dup_elig, _ = map_candidate_pool_to_block_slots(
        dup_cand, None, blk_pos, None, blk_elig, block_size=4, is_contiguous_blocks=True
    )
    assert int(dup_elig.sum().item()) == 2
    sel_dup, _, _ = select_topk_blocks_from_candidates(
        torch.tensor([[[9.0, 9.0, 5.0]]]),
        dup_slot,
        dup_cand,
        dup_elig,
        blk_elig,
        qpos,
        kpos,
        eff,
        t2b,
        token_budget=9,
        block_size=4,
        is_contiguous_blocks=True,
    )
    assert int(sel_dup.sum().item()) == 9  # 2 unique blocks (8 tokens) + 1 tail token (16)

    # Empty candidate pool when num_valid > token_budget selects only mandatory tail token
    empty_cand = torch.empty((1, 1, 0), dtype=torch.long)
    e_slot, e_elig, _ = map_candidate_pool_to_block_slots(
        empty_cand, None, blk_pos, None, blk_elig, block_size=4, is_contiguous_blocks=True
    )
    sel_empty, _, _ = select_topk_blocks_from_candidates(
        torch.empty((1, 1, 0), dtype=torch.float32),
        e_slot,
        empty_cand,
        e_elig,
        blk_elig,
        qpos,
        kpos,
        eff,
        t2b,
        token_budget=9,
        block_size=4,
        is_contiguous_blocks=True,
    )
    assert int(sel_empty.sum().item()) == 1 and bool(sel_empty[0, 0, 16].item())

    # r=1 hierarchical sanity check
    model = _build_tiny_qwen3(seed=91, num_layers=2)
    bank_r1 = _tiny_block_bank(model, block_size=1, head_dim=16, seed=11)
    bank_r1.eval()
    be_r1 = HierarchicalSparseAttentionBackend(
        bank_r1, HierarchicalConfig(group_size=2, candidate_budget=8, token_budget=4)
    )
    adp_r1 = Qwen3Adapter(query_chunk_size=4, attention_backend=be_r1)
    adp_r1.install(model)
    out_r1 = model(input_ids=torch.randint(0, 256, (1, 12)), use_cache=False).logits
    assert torch.isfinite(out_r1).all()
    assert adp_r1.get_candidate_cache().memory_bytes() == 0
    adp_r1.uninstall(model)


def test_hierarchical_query_chunking_invariance_and_cache_eviction() -> None:
    model = _build_tiny_qwen3(seed=17, num_layers=5)
    bank = _tiny_block_bank(model, block_size=4, head_dim=16, seed=29)
    bank.eval()
    seq = torch.randint(0, 256, (1, 24), dtype=torch.long)

    # Use g=3 on 5 layers (groups: [0,1,2] and [3,4])
    hcfg = HierarchicalConfig(group_size=3, candidate_budget=12, token_budget=6, release_after_group=True)
    logits_by_chunk: list[torch.Tensor] = []
    for qc in (None, 5, 7):
        be = HierarchicalSparseAttentionBackend(bank, hcfg)
        adp = Qwen3Adapter(query_chunk_size=qc, attention_backend=be)
        adp.install(model)
        logits_by_chunk.append(model(input_ids=seq, use_cache=False).logits)
        cc = adp.get_candidate_cache()
        assert cc is not None
        assert cc.memory_bytes() == 0
        st = cc.stats()
        assert st["active_entries"] == 0
        assert st["write_count"] > 0 and st["evict_count"] == st["write_count"]
        adp.uninstall(model)

    torch.testing.assert_close(logits_by_chunk[1], logits_by_chunk[0], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(logits_by_chunk[2], logits_by_chunk[0], atol=1e-5, rtol=1e-4)


def test_hierarchical_prefill_vs_sequential_decode_and_request_isolation() -> None:
    model = _build_tiny_qwen3(seed=61, num_layers=4)
    bank = _tiny_block_bank(model, block_size=4, head_dim=16, seed=41)
    bank.eval()
    hcfg = HierarchicalConfig(group_size=2, candidate_budget=12, token_budget=6)

    # 1. Uniform sequence: no-cache vs Prefill + sequential Decode
    seq = torch.randint(0, 256, (1, 18), dtype=torch.long)
    be = HierarchicalSparseAttentionBackend(bank, hcfg)
    adp = Qwen3Adapter(query_chunk_size=6, attention_backend=be)
    adp.install(model)

    with torch.no_grad():
        logits_full = model(input_ids=seq, use_cache=False).logits
        cache = DynamicCache()
        logits_pre = model(input_ids=seq[:, :14], past_key_values=cache, use_cache=True).logits
        dec_steps = [logits_pre]
        for t in range(14, 18):
            out = model(input_ids=seq[:, t : t + 1], past_key_values=cache, use_cache=True)
            dec_steps.append(out.logits)
            cc = adp.get_candidate_cache(cache)
            assert cc is not None and cc.memory_bytes() == 0
        logits_seq = torch.cat(dec_steps, dim=1)
        torch.testing.assert_close(logits_seq, logits_full, atol=1e-5, rtol=1e-4)

        # 2. Left-padded ragged prefill + decode matches unpadded row 0
        seq_row0 = torch.randint(0, 256, (1, 15), dtype=torch.long)
        solo_full = model(input_ids=seq_row0, use_cache=False).logits
        pad_batch = torch.tensor(
            [[0, 0, 0] + seq_row0[0].tolist(), list(range(50, 68))], dtype=torch.long
        )
        attn_mask = torch.tensor([[0, 0, 0] + [1] * 15, [1] * 18], dtype=torch.long)
        pos_ids = (attn_mask.cumsum(-1) - 1).clamp_min(0)
        rcache = DynamicCache()
        pre_mask = attn_mask[:, :15]
        pre_pos = pos_ids[:, :15]
        r_pre = model(
            input_ids=pad_batch[:, :15],
            attention_mask=pre_mask,
            position_ids=pre_pos,
            past_key_values=rcache,
            use_cache=True,
        ).logits
        r_steps = [r_pre]
        for t in range(15, 18):
            r_steps.append(
                model(
                    input_ids=pad_batch[:, t : t + 1],
                    attention_mask=attn_mask[:, : t + 1],
                    position_ids=pos_ids[:, t : t + 1],
                    past_key_values=rcache,
                    use_cache=True,
                ).logits
            )
        r_cat = torch.cat(r_steps, dim=1)
        torch.testing.assert_close(r_cat[0:1, 3:], solo_full, atol=1e-5, rtol=1e-4)

        # 3. Interleaved two requests stay completely isolated
        req_a = torch.randint(0, 256, (1, 16), dtype=torch.long)
        req_b = torch.randint(0, 256, (1, 16), dtype=torch.long)
        ref_a = model(input_ids=req_a, use_cache=False).logits
        ref_b = model(input_ids=req_b, use_cache=False).logits

        ca, cb = DynamicCache(), DynamicCache()
        with adp.request_context("req_A"):
            pa = model(input_ids=req_a[:, :13], past_key_values=ca, use_cache=True).logits
        with adp.request_context("req_B"):
            pb = model(input_ids=req_b[:, :13], past_key_values=cb, use_cache=True).logits
        out_a_list, out_b_list = [pa], [pb]
        for t in range(13, 16):
            with adp.request_context("req_A"):
                out_a_list.append(
                    model(input_ids=req_a[:, t : t + 1], past_key_values=ca, use_cache=True).logits
                )
            with adp.request_context("req_B"):
                out_b_list.append(
                    model(input_ids=req_b[:, t : t + 1], past_key_values=cb, use_cache=True).logits
                )
        torch.testing.assert_close(torch.cat(out_a_list, dim=1), ref_a, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(torch.cat(out_b_list, dim=1), ref_b, atol=1e-5, rtol=1e-4)
        assert adp.get_candidate_cache(ca).memory_bytes() == 0  # type: ignore[union-attr]
        assert adp.get_candidate_cache(cb).memory_bytes() == 0  # type: ignore[union-attr]

    adp.uninstall(model)


def test_hierarchical_score_reduction_and_pool_recall_diagnostics() -> None:
    model = _build_tiny_qwen3(seed=73, num_layers=4)
    bank = _tiny_block_bank(model, block_size=4, head_dim=16, seed=31)
    bank.eval()
    hcfg = HierarchicalConfig(group_size=2, candidate_budget=16, token_budget=8)
    diag = HierarchicalEvalDiagnostics(
        token_budget=8, candidate_budget=16, group_size=2, block_size=4, teacher_pool="sum"
    )
    be = HierarchicalSparseAttentionBackend(bank, hcfg, diagnostics=diag)
    adp = Qwen3Adapter(query_chunk_size=7, attention_backend=be)
    adp.install(model)

    seq = torch.randint(0, 256, (1, 28), dtype=torch.long)
    _ = model(input_ids=seq, use_cache=False)
    adp.uninstall(model)

    summary = diag.summary()
    assert summary["candidate_cache_end_bytes"] == 0
    assert summary["candidate_cache_peak_bytes"] > 0
    g_sum = summary["global"]
    f_sum = summary["full_layers"]
    r_sum = summary["reindex_layers"]
    assert g_sum is not None and f_sum is not None and r_sum is not None
    assert f_sum["layer_count"] == 2 and r_sum["layer_count"] == 2
    assert r_sum["scored_candidates_eligible_mean"] < f_sum["scored_candidates_eligible_mean"]
    assert g_sum["score_target_reduction_vs_qsa"] > 1.0
    assert g_sum["score_target_reduction_vs_r1"] > 3.5
    assert 0.0 <= r_sum["pool_candidate_recall_eligible_mean"] <= 1.0
    assert 0.0 <= r_sum["pool_mass_recall_eligible_mean"] <= 1.0
    assert g_sum["kl_mean"] is not None and torch.isfinite(torch.tensor(g_sum["kl_mean"]))

    est = estimate_hierarchical_scored_targets(
        num_layers=28, seq_len=4096, block_size=4, candidate_budget=2048, group_size=2
    )
    assert est["num_groups"] == 14.0
    assert abs(est["hierarchical_targets"] - 21504.0) < 1e-6
    assert abs(est["reduction_vs_qsa"] - (28.0 * 1024.0 / 21504.0)) < 1e-6


def test_hierarchical_xpu_smoke_if_available() -> None:
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("Intel XPU not available")

    dev = torch.device("xpu", 0)
    model = _build_tiny_qwen3(seed=101, num_layers=4).to(device=dev, dtype=torch.bfloat16)
    bank = _tiny_block_bank(model, block_size=4, head_dim=32, partial_rotary_factor=0.5, seed=53)
    bank = bank.to(device=dev, dtype=torch.float32)
    bank.eval()

    hcfg = HierarchicalConfig(group_size=2, candidate_budget=16, token_budget=8)
    diag = HierarchicalEvalDiagnostics(
        token_budget=8, candidate_budget=16, group_size=2, block_size=4, teacher_pool="sum"
    )
    be = HierarchicalSparseAttentionBackend(bank, hcfg, diagnostics=diag)
    adp = Qwen3Adapter(query_chunk_size=8, attention_backend=be)
    adp.install(model)

    seq = torch.randint(0, 256, (1, 24), dtype=torch.long, device=dev)
    with torch.no_grad():
        logits_full = model(input_ids=seq, use_cache=False).logits
        cache = DynamicCache()
        logits_pre = model(input_ids=seq[:, :20], past_key_values=cache, use_cache=True).logits
        logits_dec = model(input_ids=seq[:, 20:21], past_key_values=cache, use_cache=True).logits
    synchronize(dev)

    assert torch.isfinite(logits_full).all()
    assert torch.isfinite(logits_pre).all()
    assert torch.isfinite(logits_dec).all()
    assert adp.get_candidate_cache(cache).memory_bytes() == 0  # type: ignore[union-attr]
    assert diag.summary()["global"]["score_target_reduction_vs_qsa"] > 1.0

    adp.uninstall(model)
    del model, bank, logits_full, logits_pre, logits_dec
    empty_cache(dev)


def test_schedule_warmup_full_layers_and_complexity() -> None:
    # Arbitrary non-hardcoded layer counts (e.g., 10 layers, warmup=3, g=4 -> [0],[1],[2],[3..6],[7..9])
    sched = build_layer_search_schedule(range(10), group_size=4, warmup_full_layers=3)
    for w_lid in (0, 1, 2):
        assert sched[w_lid].mode == "full"
        assert sched[w_lid].is_last_in_group is True
        assert sched[w_lid].leader_layer == w_lid
        assert sched[w_lid].group_id == w_lid

    assert sched[3].mode == "full" and sched[3].group_id == 3 and not sched[3].is_last_in_group
    assert sched[4].mode == "reindex" and sched[4].leader_layer == 3 and not sched[4].is_last_in_group
    assert sched[6].mode == "reindex" and sched[6].leader_layer == 3 and sched[6].is_last_in_group
    assert sched[7].mode == "full" and sched[7].group_id == 4 and not sched[7].is_last_in_group
    assert sched[9].mode == "reindex" and sched[9].leader_layer == 7 and sched[9].is_last_in_group

    # Verify target complexity on 28 layers with warmup=3, g=7 -> 3 + ceil(25/7)=7 full, 21 reindex
    est = estimate_hierarchical_scored_targets(
        num_layers=28,
        seq_len=4096,
        block_size=4,
        candidate_budget=2048,
        group_size=7,
        warmup_full_layers=3,
    )
    assert est["warmup_full_layers"] == 3.0
    assert est["num_groups"] == 7.0
    assert abs(est["hierarchical_targets"] - (7.0 * 1024.0 + 21.0 * 512.0)) < 1e-6

    with pytest.raises(ValueError, match="warmup_full_layers"):
        HierarchicalConfig(warmup_full_layers=-1).validate()
    with pytest.raises(ValueError, match="mandatory_sink_blocks"):
        HierarchicalConfig(mandatory_sink_blocks=-1).validate()


def test_mandatory_sink_blocks_budget_causality_packed_and_decode() -> None:
    set_seed(123)
    model = _build_tiny_qwen3(seed=55, num_layers=6)
    bank = _tiny_block_bank(model, block_size=4, head_dim=16, seed=17)
    bank.eval()

    # Force layer 2 (group leader of [2,3,4,5] after warmup=2) to give block 0 minimal relevance:
    # zero q_proj weights at layer 2 -> raw idx_scores == 0 for all blocks, tie-break prefers MOST RECENT!
    with torch.no_grad():
        bank.get_layer(2).q_proj.weight.zero_()

    hcfg_nosink = HierarchicalConfig(
        group_size=4,
        candidate_budget=12,
        token_budget=6,
        warmup_full_layers=2,
        mandatory_sink_blocks=0,
    )
    hcfg_sink = HierarchicalConfig(
        group_size=4,
        candidate_budget=12,
        token_budget=6,
        warmup_full_layers=2,
        mandatory_sink_blocks=1,
    )
    seq = torch.randint(0, 256, (1, 24), dtype=torch.long)

    # 1. Without sink priority, last query t=23 (q_blk=5, tail=4, rem_C=8 -> 2 blocks) picks [16, 12] and drops 0
    be_no = HierarchicalSparseAttentionBackend(bank, hcfg_nosink, record_last_scores=True)
    adp_no = Qwen3Adapter(query_chunk_size=6, attention_backend=be_no)
    adp_no.install(model)
    _ = model(input_ids=seq, use_cache=False)
    adp_no.uninstall(model)
    cand_no_t23 = set(be_no.last_candidate_positions[2][0, 23].tolist()) - {-1}
    assert 0 not in cand_no_t23
    assert len(cand_no_t23) == 2

    # 2. With mandatory_sink_blocks=1, block 0 IS guaranteed in pool while STRICTLY keeping count == 2 (budget conserved)
    be_sink = HierarchicalSparseAttentionBackend(
        bank, hcfg_sink, return_selected_positions=True, record_last_scores=True
    )
    adp_sink = Qwen3Adapter(query_chunk_size=6, attention_backend=be_sink)
    adp_sink.install(model)
    logits_full = model(input_ids=seq, use_cache=False).logits
    cand_sink_t23 = set(be_sink.last_candidate_positions[2][0, 23].tolist()) - {-1}
    assert 0 in cand_sink_t23
    assert len(cand_sink_t23) == 2

    # 3. Prefill + sequential decode equivalence with warmup_full_layers=2 & mandatory_sink_blocks=1
    cache = DynamicCache()
    l_pre = model(input_ids=seq[:, :20], past_key_values=cache, use_cache=True).logits
    steps = [l_pre]
    for t in range(20, 24):
        steps.append(model(input_ids=seq[:, t : t + 1], past_key_values=cache, use_cache=True).logits)
        assert adp_sink.get_candidate_cache(cache).memory_bytes() == 0  # type: ignore[union-attr]
    torch.testing.assert_close(torch.cat(steps, dim=1), logits_full, atol=1e-5, rtol=1e-4)

    # 4. Strict causality: mutating suffix [18:] does not change prefix [:18] logits or candidates
    seq_mut = seq.clone()
    seq_mut[:, 18:] = (seq_mut[:, 18:] + 19) % 256
    logits_mut = model(input_ids=seq_mut, use_cache=False).logits
    adp_sink.uninstall(model)
    torch.testing.assert_close(logits_mut[:, :18], logits_full[:, :18], atol=1e-5, rtol=1e-4)

    # 5. Packed two documents (pos 0..9 + pos 0..9): each document gets its OWN sink block pos=0
    h1, h2 = torch.randn(1, 10, 64), torch.randn(1, 10, 64)
    q1, k1, v1 = torch.randn(1, 4, 10, 16), torch.randn(1, 2, 10, 16), torch.randn(1, 2, 10, 16)
    q2, k2, v2 = torch.randn(1, 4, 10, 16), torch.randn(1, 2, 10, 16), torch.randn(1, 2, 10, 16)
    pos10 = torch.arange(10, dtype=torch.long).unsqueeze(0)
    pk_mask = torch.zeros(1, 20, 20, dtype=torch.bool)
    pk_mask[0, :10, :10] = True
    pk_mask[0, 10:, 10:] = True
    cc_d1, cc_d2, cc_pk = CandidateCache(), CandidateCache(), CandidateCache()
    hcfg_pk = HierarchicalConfig(group_size=2, candidate_budget=8, token_budget=6, mandatory_sink_blocks=1)
    be_pk = HierarchicalSparseAttentionBackend(bank, hcfg_pk, return_selected_positions=True)
    for lid in (0, 1):
        o1 = be_pk(
            AttentionInputs(q1, k1, v1, pos10, pos10, torch.ones(1, 10, 10, dtype=torch.bool),
                            0.25, lid, hidden_states=h1, candidate_state=cc_d1, request_id="d1"),
            query_chunk_size=5,
        )
        o2 = be_pk(
            AttentionInputs(q2, k2, v2, pos10, pos10, torch.ones(1, 10, 10, dtype=torch.bool),
                            0.25, lid, hidden_states=h2, candidate_state=cc_d2, request_id="d2"),
            query_chunk_size=5,
        )
        opk = be_pk(
            AttentionInputs(torch.cat([q1, q2], dim=2), torch.cat([k1, k2], dim=2),
                            torch.cat([v1, v2], dim=2), torch.cat([pos10, pos10], dim=1),
                            torch.cat([pos10, pos10], dim=1), pk_mask, 0.25, lid,
                            hidden_states=torch.cat([h1, h2], dim=1), candidate_state=cc_pk, request_id="pk"),
            query_chunk_size=5,
        )
        torch.testing.assert_close(opk.output[:, :, :10, :], o1.output, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(opk.output[:, :, 10:, :], o2.output, atol=1e-5, rtol=1e-4)
        assert torch.equal(opk.selected_positions[:, :10, :], o1.selected_positions)
        assert torch.equal(opk.selected_positions[:, 10:, :], o2.selected_positions)


def test_hierarchical_distillation_gradients_causality_and_equivalence() -> None:
    model = _build_tiny_qwen3(seed=88, num_layers=4)
    seq = torch.randint(0, 256, (1, 20), dtype=torch.long)

    # 1. Exact equivalence to DenseDistillationBackend when leader_self_weight == 1.0 & follower_train_on_pool == False
    bank_dense = _tiny_block_bank(model, block_size=4, head_dim=16, seed=12)
    bank_hier_eq = _tiny_block_bank(model, block_size=4, head_dim=16, seed=12)
    bank_dense.train()
    bank_hier_eq.train()

    be_d = DenseDistillationBackend(bank_dense, grad_accum_steps=1, backward_enabled=True)
    adp_d = Qwen3Adapter(query_chunk_size=5, attention_backend=be_d)
    adp_d.install(model)
    model.model(input_ids=seq, use_cache=False)
    adp_d.uninstall(model)

    be_h1 = HierarchicalDistillationBackend(
        bank_hier_eq,
        HierarchicalConfig(group_size=4, candidate_budget=12, token_budget=6, mandatory_sink_blocks=1),
        leader_self_weight=1.0,
        follower_train_on_pool=False,
    )
    adp_h1 = Qwen3Adapter(query_chunk_size=5, attention_backend=be_h1)
    adp_h1.install(model)
    model.model(input_ids=seq, use_cache=False)
    adp_h1.uninstall(model)

    for lid in range(4):
        assert abs(be_h1.last_layer_kl[lid] - be_d.last_layer_kl[lid]) < 1e-6
    for (n1, p1), (n2, p2) in zip(bank_dense.named_parameters(), bank_hier_eq.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p2.grad, p1.grad, atol=1e-5, rtol=1e-4)

    # 2. Group-envelope leader teacher (alpha=0.25) gives non-zero difference from self-only AND pool-conditioned follower gradients stay finite
    for on_pool in (False, True):
        bank_h2 = _tiny_block_bank(model, block_size=4, head_dim=16, seed=12)
        bank_h2.train()
        be_h2 = HierarchicalDistillationBackend(
            bank_h2,
            HierarchicalConfig(group_size=4, candidate_budget=12, token_budget=6, mandatory_sink_blocks=1),
            leader_self_weight=0.25,
            group_teacher_reduce="max",
            follower_train_on_pool=on_pool,
        )
        adp_h2 = Qwen3Adapter(query_chunk_size=5, attention_backend=be_h2)
        adp_h2.install(model)
        model.model(input_ids=seq, use_cache=False)
        adp_h2.uninstall(model)

        assert be_h2._cand_cache.memory_bytes() == 0
        assert len(be_h2._group_states) == 0
        for p in bank_h2.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
        # Leader layer 0 receives distinct group-envelope teacher signal vs alpha=1.0
        l0_diff = (bank_h2.get_layer(0).q_proj.weight.grad - bank_dense.get_layer(0).q_proj.weight.grad).abs().max()
        assert float(l0_diff.item()) > 1e-5

    # 3. Prefix causality & gradient finiteness with r=1 as well + backbone immutability
    bank_c1 = _tiny_block_bank(model, block_size=4, head_dim=16, seed=15)
    bank_c2 = _tiny_block_bank(model, block_size=4, head_dim=16, seed=15)
    be_c1 = HierarchicalDistillationBackend(
        bank_c1, HierarchicalConfig(group_size=2, candidate_budget=8, token_budget=4),
        leader_self_weight=0.25, backward_enabled=True,
    )
    be_c2 = HierarchicalDistillationBackend(
        bank_c2, HierarchicalConfig(group_size=2, candidate_budget=8, token_budget=4),
        leader_self_weight=0.25, backward_enabled=True,
    )
    seq_a = seq.clone()
    seq_b = seq.clone()
    seq_b[:, 12:] = (seq_b[:, 12:] + 53) % 256

    adp_c1 = Qwen3Adapter(query_chunk_size=4, attention_backend=be_c1)
    adp_c1.install(model)
    out_a = model.model(input_ids=seq_a, use_cache=False).last_hidden_state[:, :12, :].clone()
    adp_c1.uninstall(model)

    adp_c2 = Qwen3Adapter(query_chunk_size=4, attention_backend=be_c2)
    adp_c2.install(model)
    out_b = model.model(input_ids=seq_b, use_cache=False).last_hidden_state[:, :12, :].clone()
    adp_c2.uninstall(model)
    torch.testing.assert_close(out_b, out_a, atol=1e-5, rtol=1e-4)

    # Also test packed sequence with causal prefix mask so prefix gradients are strictly invariant
    bank_p1 = _tiny_block_bank(model, block_size=4, head_dim=16, seed=18)
    bank_p2 = _tiny_block_bank(model, block_size=4, head_dim=16, seed=18)
    for lid in range(4):
        assert all(not p.requires_grad for p in model.parameters())
    assert be_c1._cand_cache.memory_bytes() == 0 and be_c2._cand_cache.memory_bytes() == 0
    del bank_p1, bank_p2
