"""Pre-training verification tests for Phase 3 QSA-style r=4 micro-block Indexer."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.compressor import aggregate_teacher_to_blocks, compress_keys_to_blocks
from hhsa.core.contracts import AttentionInputs, ModelSpec
from hhsa.core.indexer import IndexerBank, IndexerConfig, IndexerKVCache
from hhsa.core.oracle import OracleConfig, build_oracle_selection_mask
from hhsa.core.selector import select_topk_blocks_from_scores
from hhsa.core.sparse_attention import IndexedSparseAttentionBackend, SparseEvalDiagnostics
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.training.distillation import DenseDistillationBackend, compute_backbone_fingerprint
from hhsa.utils.device import set_seed


def _build_tiny_qwen3(seed: int = 42, *, num_layers: int = 2) -> Qwen3ForCausalLM:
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


def _tiny_block_indexer_bank(
    model: Qwen3ForCausalLM,
    *,
    block_size: int = 4,
    teacher_pool: str = "sum",
    sparse_layers: list[int] | None = None,
    seed: int = 7,
) -> IndexerBank:
    set_seed(seed)
    spec = Qwen3Adapter().get_model_spec(model)
    cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=16,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        rope_theta=10000.0,
        block_size=block_size,
        teacher_pool=teacher_pool,
        block_rope_position="start",
    )
    return IndexerBank.from_model_spec(spec, cfg, sparse_layers=sparse_layers)


def _make_inputs(
    *,
    b: int = 2,
    hq: int = 4,
    hkv: int = 2,
    tq: int = 18,
    tk: int = 18,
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


def test_block_indexer_dense_limit_equivalence() -> None:
    set_seed(0)
    spec = ModelSpec(
        "tiny",
        num_layers=2,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        hidden_size=64,
        max_position_embeddings=64,
        rope_theta=10000.0,
        vocab_size=256,
    )
    bank = IndexerBank.from_model_spec(spec, IndexerConfig(head_dim=16, block_size=4))
    inputs = _make_inputs(tq=18, tk=18)

    ref = dense_attention_reference(inputs, query_chunk_size=5)
    backend = IndexedSparseAttentionBackend(bank, token_budget=18, return_selected_positions=True)
    out = backend(inputs, query_chunk_size=5)
    torch.testing.assert_close(out.output, ref.output, atol=1e-5, rtol=1e-4)

    backend_big = IndexedSparseAttentionBackend(bank, token_budget=64)
    out_big = backend_big(inputs, query_chunk_size=4)
    torch.testing.assert_close(out_big.output, ref.output, atol=1e-5, rtol=1e-4)


def test_block_indexer_strict_causality_and_no_future_block_leakage() -> None:
    model = _build_tiny_qwen3(seed=42)
    bank = _tiny_block_indexer_bank(model, block_size=4, teacher_pool="sum")
    bank.eval()
    backend = IndexedSparseAttentionBackend(
        bank, token_budget=8, return_selected_positions=True, record_last_scores=True
    )
    adapter = Qwen3Adapter(query_chunk_size=5, attention_backend=backend)
    adapter.install(model)

    # Sweep across block-boundary prefix lengths: 9, 10, 11 lie inside incomplete block 2 (8..11)
    for prefix_len in (9, 10, 11, 12):
        ids_a = torch.randint(0, 256, (1, 18), dtype=torch.long)
        ids_b = ids_a.clone()
        ids_b[:, prefix_len:] = (ids_b[:, prefix_len:] + 37) % 256

        out_a = model(input_ids=ids_a, use_cache=False)
        n_comp_prefix = prefix_len // 4
        scores_a = {
            l: s[:, :prefix_len, :n_comp_prefix].clone() for l, s in backend.last_scores.items()
        }
        sel_a = {
            l: p[:, :prefix_len, :].clone() for l, p in backend.last_selected_positions.items()
        }

        out_b = model(input_ids=ids_b, use_cache=False)
        scores_b = {
            l: s[:, :prefix_len, :n_comp_prefix].clone() for l, s in backend.last_scores.items()
        }
        sel_b = {
            l: p[:, :prefix_len, :].clone() for l, p in backend.last_selected_positions.items()
        }

        torch.testing.assert_close(
            out_a.logits[:, :prefix_len], out_b.logits[:, :prefix_len], atol=1e-5, rtol=1e-4
        )
        for l_idx in bank.layer_indices:
            torch.testing.assert_close(scores_a[l_idx], scores_b[l_idx], atol=1e-5, rtol=1e-4)
            assert torch.equal(sel_a[l_idx], sel_b[l_idx])


def test_block_indexer_padding_batch_and_packed_isolation() -> None:
    model = _build_tiny_qwen3(seed=10)
    bank = _tiny_block_indexer_bank(model, block_size=4, seed=17)
    bank.eval()

    backend = IndexedSparseAttentionBackend(bank, token_budget=6, record_last_scores=True)
    adapter = Qwen3Adapter(query_chunk_size=5, attention_backend=backend)
    adapter.install(model)

    # 1. Right-padding batch isolation (real length 10 vs padded length 14)
    seq_real = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88, 99, 111]], dtype=torch.long)
    out_solo = model(input_ids=seq_real, use_cache=False).logits

    pad_right = torch.tensor(
        [[11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 0, 0, 0, 0], list(range(10, 24))],
        dtype=torch.long,
    )
    mask_right = torch.tensor([[1] * 10 + [0] * 4, [1] * 14], dtype=torch.long)
    out_right = model(input_ids=pad_right, attention_mask=mask_right, use_cache=False).logits
    torch.testing.assert_close(out_right[0:1, :10], out_solo, atol=1e-5, rtol=1e-4)

    # 2. Left-padding batch isolation (HF cumulative position_ids [0,0,0, 0..9])
    pad_left = torch.tensor(
        [[0, 0, 0, 11, 22, 33, 44, 55, 66, 77, 88, 99, 111], list(range(20, 33))],
        dtype=torch.long,
    )
    mask_left = torch.tensor([[0, 0, 0] + [1] * 10, [1] * 13], dtype=torch.long)
    pos_left = (mask_left.cumsum(-1) - 1).clamp_min(0)
    out_left = model(
        input_ids=pad_left, attention_mask=mask_left, position_ids=pos_left, use_cache=False
    ).logits
    torch.testing.assert_close(out_left[0:1, 3:], out_solo, atol=1e-5, rtol=1e-4)

    pad_left_b = pad_left.clone()
    pad_left_b[0, :3] = 200
    pad_left_b[1, :] = 201
    out_left_b = model(
        input_ids=pad_left_b, attention_mask=mask_left, position_ids=pos_left, use_cache=False
    ).logits
    torch.testing.assert_close(out_left_b[0:1, 3:], out_solo, atol=1e-5, rtol=1e-4)

    # 3. Packed multi-doc sequence with colliding relative positions [0..8, 0..8]
    adapter.uninstall(model)
    spec = Qwen3Adapter().get_model_spec(model)
    doc1_h = torch.randn(1, 9, spec.hidden_size)
    doc2_h = torch.randn(1, 9, spec.hidden_size)
    q1, k1, v1 = torch.randn(1, 4, 9, 16), torch.randn(1, 2, 9, 16), torch.randn(1, 2, 9, 16)
    q2, k2, v2 = torch.randn(1, 4, 9, 16), torch.randn(1, 2, 9, 16), torch.randn(1, 2, 9, 16)
    pos9 = torch.arange(9, dtype=torch.long).unsqueeze(0)

    in_d1 = AttentionInputs(
        q1, k1, v1, pos9, pos9, torch.ones(1, 9, 9, dtype=torch.bool), 0.25, 0, hidden_states=doc1_h
    )
    in_d2 = AttentionInputs(
        q2, k2, v2, pos9, pos9, torch.ones(1, 9, 9, dtype=torch.bool), 0.25, 0, hidden_states=doc2_h
    )

    packed_mask = torch.zeros(1, 18, 18, dtype=torch.bool)
    packed_mask[0, :9, :9] = True
    packed_mask[0, 9:, 9:] = True
    pos_packed = torch.cat([pos9, pos9], dim=1)
    in_packed = AttentionInputs(
        torch.cat([q1, q2], dim=2),
        torch.cat([k1, k2], dim=2),
        torch.cat([v1, v2], dim=2),
        pos_packed,
        pos_packed,
        packed_mask,
        0.25,
        0,
        hidden_states=torch.cat([doc1_h, doc2_h], dim=1),
    )
    be = IndexedSparseAttentionBackend(bank, token_budget=6, return_selected_positions=True)
    out_d1 = be(in_d1, query_chunk_size=4)
    out_d2 = be(in_d2, query_chunk_size=4)
    out_packed = be(in_packed, query_chunk_size=5)
    torch.testing.assert_close(out_packed.output[:, :, :9, :], out_d1.output, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out_packed.output[:, :, 9:, :], out_d2.output, atol=1e-5, rtol=1e-4)


def test_block_indexer_logical_vs_physical_key_permutation_invariance() -> None:
    set_seed(123)
    spec = ModelSpec(
        "tiny",
        num_layers=1,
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
    layer = bank.get_layer(0)

    inputs = _make_inputs(b=1, hq=4, hkv=1, tq=14, tk=14, layer_idx=0, seed=55)
    be = IndexedSparseAttentionBackend(bank, token_budget=8, return_selected_positions=True)
    out_orig = be(inputs, query_chunk_size=4)

    # Decode query at pos=13 with physically permuted pre-filled KV + IndexerKVCache blocks [0, 1, 2]
    perm13 = torch.tensor([5, 1, 9, 3, 12, 0, 7, 2, 10, 4, 11, 6, 8], dtype=torch.long)
    cache_orig = IndexerKVCache()
    cache_perm = IndexerKVCache()
    raw_k = layer.project_k_raw(inputs.hidden_states)
    comp_past = compress_keys_to_blocks(
        raw_k[:, :, :13, :],
        inputs.query_positions[:, :13],
        inputs.key_positions[:, :13],
        inputs.valid_mask[:, :13, :13],
        4,
        k_norm=layer.k_norm,
        rope_theta=layer.config.rope_theta,
    )
    assert comp_past.num_blocks == 3  # blocks 0, 1, 2 (tokens 0..11; token 12 is tail)
    cache_orig._block_keys[0] = comp_past.block_keys
    cache_orig._block_positions[0] = comp_past.block_positions
    cache_orig._block_valid[0] = torch.ones((1, 3), dtype=torch.bool)
    cache_orig._pending_raw[0] = raw_k[:, :, 12:13, :].detach()
    cache_orig._pending_pos[0] = inputs.key_positions[:, 12:13].detach()
    cache_orig._tokens_seen[0] = 13

    # Physically permute blocks & keys for cache_perm
    blk_perm = torch.tensor([2, 0, 1], dtype=torch.long)
    cache_perm._block_keys[0] = comp_past.block_keys[:, :, blk_perm, :]
    cache_perm._block_positions[0] = comp_past.block_positions[:, blk_perm]
    cache_perm._block_valid[0] = torch.ones((1, 3), dtype=torch.bool)
    cache_perm._pending_raw[0] = raw_k[:, :, 12:13, :].detach()
    cache_perm._pending_pos[0] = inputs.key_positions[:, 12:13].detach()
    cache_perm._tokens_seen[0] = 13

    perm14 = torch.cat([perm13, torch.tensor([13], dtype=torch.long)])
    in_dec_orig = AttentionInputs(
        inputs.query[:, :, 13:14, :],
        inputs.key,
        inputs.value,
        inputs.query_positions[:, 13:14],
        inputs.key_positions,
        inputs.valid_mask[:, 13:14, :],
        inputs.scaling,
        0,
        hidden_states=inputs.hidden_states[:, 13:14, :],
        indexer_state=cache_orig,
    )
    in_dec_perm = AttentionInputs(
        inputs.query[:, :, 13:14, :],
        inputs.key[:, :, perm14, :],
        inputs.value[:, :, perm14, :],
        inputs.query_positions[:, 13:14],
        inputs.key_positions[:, perm14],
        inputs.valid_mask[:, 13:14, perm14],
        inputs.scaling,
        0,
        hidden_states=inputs.hidden_states[:, 13:14, :],
        indexer_state=cache_perm,
    )
    dec_out_orig = be(in_dec_orig)
    dec_out_perm = be(in_dec_perm)
    torch.testing.assert_close(dec_out_perm.output, dec_out_orig.output, atol=1e-5, rtol=1e-4)
    assert dec_out_orig.selected_positions is not None and dec_out_perm.selected_positions is not None
    assert torch.equal(dec_out_orig.selected_positions, dec_out_perm.selected_positions)

    # Tied block scores at n_blocks_q cutoff break deterministically by larger logical block_positions
    tied_blk_scores = torch.tensor([[[10.0, 5.0, 5.0, 5.0]]])
    tied_blk_pos = torch.tensor([[0, 4, 8, 12]], dtype=torch.long)
    tied_blk_elig = torch.ones(1, 1, 4, dtype=torch.bool)
    qpos = torch.tensor([[16]], dtype=torch.long)
    kpos = torch.arange(17, dtype=torch.long).unsqueeze(0)
    eff = torch.ones(1, 1, 17, dtype=torch.bool)
    t2b = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, -1], dtype=torch.long).unsqueeze(0)

    sel_a, _, spos_a = select_topk_blocks_from_scores(
        tied_blk_scores,
        tied_blk_pos,
        tied_blk_elig,
        qpos,
        kpos,
        eff,
        t2b,
        token_budget=9,  # tail=1 at pos=16 -> n_blocks_q = 2 (top=blk0 score10 + blk3 pos12 tie!)
        block_size=4,
        is_contiguous_blocks=False,
        return_positions=True,
    )
    bperm = torch.tensor([2, 3, 0, 1], dtype=torch.long)
    inv_bperm = torch.argsort(bperm)
    t2b_perm = torch.where(t2b >= 0, inv_bperm[t2b.clamp_min(0)], t2b)
    perm17 = torch.tensor([16, 4, 9, 0, 12, 3, 7, 14, 2, 11, 5, 15, 8, 1, 13, 6, 10], dtype=torch.long)
    sel_b, _, spos_b = select_topk_blocks_from_scores(
        tied_blk_scores[:, :, bperm],
        tied_blk_pos[:, bperm],
        tied_blk_elig[:, :, bperm],
        qpos,
        kpos[:, perm17],
        eff[:, :, perm17],
        t2b_perm[:, perm17],
        token_budget=9,
        block_size=4,
        is_contiguous_blocks=False,
        return_positions=True,
    )
    assert spos_a is not None and spos_b is not None
    assert torch.equal(spos_a, spos_b)
    assert torch.equal(sel_a[:, :, perm17], sel_b)
    assert out_orig.output.shape == (1, 4, 14, 16)


def test_block_indexer_boundary_budget_tail_deduction_and_oracle_match() -> None:
    # Exact check across budgets K=0,1,2,3,4,5,8,10 and short/non-multiple lengths N=1..13
    for tk in (1, 3, 4, 5, 9, 13):
        tq = tk
        q_pos = torch.arange(tq, dtype=torch.long).unsqueeze(0)
        k_pos = torch.arange(tk, dtype=torch.long).unsqueeze(0)
        eff = k_pos[:, None, :] <= q_pos[:, :, None]
        raw_k = torch.randn(1, 1, tk, 8)
        comp = compress_keys_to_blocks(raw_k, q_pos, k_pos, eff, 4)

        g = torch.Generator().manual_seed(tk)
        # Positive token weights so block_oracle_sum strictly matches sum of token scores
        tok_scores = torch.rand(1, tq, tk, generator=g).masked_fill(~eff, 0.0)
        blk_scores = (
            tok_scores[:, :, : comp.num_blocks * 4].view(1, tq, comp.num_blocks, 4).sum(dim=-1)
            if comp.num_blocks > 0
            else torch.zeros(1, tq, 0)
        )

        for budget in (0, 1, 2, 3, 4, 5, 8, 10):
            sel_tok, _, _ = select_topk_blocks_from_scores(
                blk_scores,
                comp.block_positions,
                comp.block_eligible_mask,
                q_pos,
                k_pos,
                eff,
                comp.token_to_block,
                token_budget=budget,
                block_size=4,
                is_contiguous_blocks=comp.is_contiguous_blocks,
            )
            oracle_sel = build_oracle_selection_mask(
                tok_scores,
                q_pos,
                k_pos,
                eff,
                OracleConfig("block_oracle_sum", token_budget=budget, block_size=4),
                layer_idx=0,
            )
            assert torch.equal(sel_tok, oracle_sel), f"Mismatch for tk={tk}, budget={budget}"
            assert bool((sel_tok.sum(dim=-1) <= budget).all().item())

    # Empty Tk==0 edge case
    e_sel, e_blk, e_pos = select_topk_blocks_from_scores(
        torch.empty(1, 2, 0),
        torch.empty(1, 0, dtype=torch.long),
        torch.empty(1, 2, 0, dtype=torch.bool),
        torch.tensor([[0, 1]], dtype=torch.long),
        torch.empty(1, 0, dtype=torch.long),
        torch.empty(1, 2, 0, dtype=torch.bool),
        torch.empty(1, 0, dtype=torch.long),
        token_budget=4,
        block_size=4,
        return_positions=True,
    )
    assert e_sel.shape == (1, 2, 0) and e_blk.shape == (1, 2, 0)
    assert e_pos is not None and e_pos.shape == (1, 2, 4) and bool((e_pos == -1).all().item())


def test_block_teacher_aggregation_sum_vs_max_and_chunked_grad_exactness() -> None:
    # 1. Verify sum vs max distinguishes spike block [0.45,0,0,0] vs spread block [0.15]*4
    teacher = torch.tensor([[[0.45, 0.0, 0.0, 0.0, 0.15, 0.15, 0.15, 0.10, 0.0]]])
    q_pos = torch.tensor([[8]], dtype=torch.long)
    k_pos = torch.arange(9, dtype=torch.long).unsqueeze(0)
    eff = torch.ones(1, 1, 9, dtype=torch.bool)
    comp = compress_keys_to_blocks(torch.zeros(1, 1, 9, 4), q_pos, k_pos, eff, 4)
    comp_valid = eff & (torch.div(k_pos, 4, rounding_mode="floor")[:, None, :] < torch.div(q_pos, 4, rounding_mode="floor")[:, :, None])

    t_sum = aggregate_teacher_to_blocks(
        teacher, comp_valid, comp.token_to_block, comp.num_blocks, comp.block_eligible_mask,
        block_size=4, is_contiguous=True, mode="sum",
    )
    t_max = aggregate_teacher_to_blocks(
        teacher, comp_valid, comp.token_to_block, comp.num_blocks, comp.block_eligible_mask,
        block_size=4, is_contiguous=True, mode="max",
    )
    assert t_sum[0, 0, 1].item() > t_sum[0, 0, 0].item()  # sum=0.55 > 0.45
    assert t_max[0, 0, 0].item() > t_max[0, 0, 1].item()  # max=0.45 > 0.15

    # General non-contiguous path matches contiguous path identically
    t_sum_nc = aggregate_teacher_to_blocks(
        teacher, comp_valid, comp.token_to_block, comp.num_blocks, comp.block_eligible_mask,
        block_size=4, is_contiguous=False, mode="sum",
    )
    t_max_nc = aggregate_teacher_to_blocks(
        teacher, comp_valid, comp.token_to_block, comp.num_blocks, comp.block_eligible_mask,
        block_size=4, is_contiguous=False, mode="max",
    )
    torch.testing.assert_close(t_sum_nc, t_sum)
    torch.testing.assert_close(t_max_nc, t_max)

    # 2. Chunked vs unchunked autograd gradient match across all parameters for BOTH sum and max
    for pool in ("sum", "max"):
        model_a = _build_tiny_qwen3(seed=42)
        model_b = _build_tiny_qwen3(seed=42)
        bank_u = _tiny_block_indexer_bank(model_a, block_size=4, teacher_pool=pool, seed=99)
        bank_c = copy.deepcopy(bank_u)
        input_ids = torch.randint(0, 256, (1, 19), dtype=torch.long)

        ad_u = Qwen3Adapter(
            query_chunk_size=None,
            attention_backend=DenseDistillationBackend(bank_u, backward_enabled=True, teacher_pool=pool),
        )
        ad_u.install(model_a)
        with torch.no_grad():
            _ = model_a.model(input_ids=input_ids, use_cache=False)

        ad_c = Qwen3Adapter(
            query_chunk_size=5,
            attention_backend=DenseDistillationBackend(bank_c, backward_enabled=True, teacher_pool=pool),
        )
        ad_c.install(model_b)
        with torch.no_grad():
            _ = model_b.model(input_ids=input_ids, use_cache=False)

        for (name, p_u), (_n2, p_c) in zip(bank_u.named_parameters(), bank_c.named_parameters()):
            assert p_u.grad is not None and p_c.grad is not None, f"Missing grad {name} ({pool})"
            assert torch.isfinite(p_c.grad).all(), f"Non-finite grad {name} ({pool})"
            assert p_c.grad.abs().sum().item() > 0.0, f"Zero grad {name} ({pool})"
            torch.testing.assert_close(p_c.grad, p_u.grad, atol=1e-5, rtol=1e-4, msg=f"{name} ({pool})")


def test_block_distillation_backbone_invariance_and_kl_reduction() -> None:
    for pool in ("sum", "max"):
        model = _build_tiny_qwen3(seed=7)
        sha_before = compute_backbone_fingerprint(model)
        bank = _tiny_block_indexer_bank(model, block_size=4, teacher_pool=pool, seed=13)
        bank.train()

        be = DenseDistillationBackend(bank, backward_enabled=True, teacher_pool=pool)
        adapter = Qwen3Adapter(query_chunk_size=8, attention_backend=be)
        adapter.install(model)

        opt = torch.optim.AdamW(bank.parameters(), lr=3e-3)
        seq = torch.randint(0, 256, (1, 36), dtype=torch.long)

        kl_history: list[float] = []
        for _step in range(15):
            opt.zero_grad(set_to_none=True)
            be.reset_step_stats()
            with torch.no_grad():
                _ = model.model(input_ids=seq, use_cache=False)
            kl_history.append(sum(be.last_layer_kl.values()) / len(be.last_layer_kl))
            opt.step()

        adapter.uninstall(model)
        sha_after = compute_backbone_fingerprint(model)
        assert sha_before == sha_after
        for p in model.parameters():
            assert p.grad is None
        assert kl_history[-1] < kl_history[0] * 0.6


def test_block_indexer_prefill_vs_sequential_decode_and_cache_memory() -> None:
    model = _build_tiny_qwen3(seed=42)
    bank_r4 = _tiny_block_indexer_bank(model, block_size=4, seed=21)
    bank_r4.eval()

    backend = IndexedSparseAttentionBackend(
        bank_r4, token_budget=8, return_selected_positions=True, record_last_scores=True
    )
    adapter = Qwen3Adapter(query_chunk_size=4, attention_backend=backend)
    adapter.install(model)

    ids = torch.randint(0, 256, (1, 17), dtype=torch.long)
    full_logits = model(input_ids=ids, use_cache=False).logits

    # Prefill 9 tokens (2 blocks complete + 1 pending) -> decode tokens 9..16 (crosses block 2 & 3 completions!)
    cache_r4 = DynamicCache()
    _ = model(input_ids=ids[:, :9], cache=cache_r4, use_cache=True)
    dec_logits: list[torch.Tensor] = []
    for step in range(9, 17):
        out_step = model(input_ids=ids[:, step : step + 1], cache=cache_r4, use_cache=True)
        dec_logits.append(out_step.logits)
    seq_logits = torch.cat(dec_logits, dim=1)
    torch.testing.assert_close(seq_logits, full_logits[:, 9:, :], atol=1e-4, rtol=1e-4)

    # Independent cache remains isolated and r=4 KV cache memory is ~4x smaller than r=1
    idx_cache_r4 = adapter._indexer_caches[cache_r4]
    mem_r4_bytes = idx_cache_r4.memory_bytes()
    ids_b = torch.randint(0, 256, (1, 10), dtype=torch.long)
    cache_b = DynamicCache()
    out_b1 = model(input_ids=ids_b, cache=cache_b, use_cache=True).logits
    out_b_ref = model(input_ids=ids_b, use_cache=False).logits
    torch.testing.assert_close(out_b1, out_b_ref, atol=1e-4, rtol=1e-4)
    adapter.reset_state()
    assert len(adapter._indexer_caches) == 0

    # Compare cache memory directly at Tk=32 (8 completed blocks vs 32 token keys)
    bank_r1 = _tiny_block_indexer_bank(model, block_size=1, seed=21)
    c_r1, c_r4 = IndexerKVCache(), IndexerKVCache()
    h32 = torch.randn(1, 32, 64)
    pos32 = torch.arange(32, dtype=torch.long).unsqueeze(0)
    v32 = torch.ones(1, 32, dtype=torch.bool)
    for l_idx in bank_r4.layer_indices:
        c_r1.update(l_idx, bank_r1.get_layer(l_idx).project_k(h32, pos32), expected_tk=32)
        c_r4.update_blocks(
            l_idx,
            bank_r4.get_layer(l_idx).project_k_raw(h32),
            pos32,
            v32,
            block_size=4,
            k_norm=bank_r4.get_layer(l_idx).k_norm,
            rope_theta=10000.0,
            expected_tk=32,
        )
    assert c_r1.memory_bytes() == c_r4.memory_bytes() * 4
    assert mem_r4_bytes > 0
    assert bank_r1.kv_bytes_per_token(torch.bfloat16) == bank_r4.kv_bytes_per_token(torch.bfloat16) * 4


def test_block_indexer_search_target_reduction_diagnostics() -> None:
    set_seed(5)
    spec = ModelSpec(
        "qwen3-shape",
        num_layers=28,
        num_q_heads=16,
        num_kv_heads=8,
        head_dim=128,
        hidden_size=1024,
        max_position_embeddings=4096,
        rope_theta=1_000_000.0,
        vocab_size=100,
    )
    bank_r4 = IndexerBank.from_model_spec(spec, IndexerConfig(block_size=4, head_dim=64))
    assert bank_r4.kv_bytes_per_token(torch.bfloat16) == 896
    bank_r4_d128 = IndexerBank.from_model_spec(spec, IndexerConfig(block_size=4, head_dim=128))
    assert bank_r4_d128.kv_bytes_per_token(torch.bfloat16) == 1792

    small_spec = ModelSpec(
        "tiny",
        num_layers=1,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=16,
        hidden_size=64,
        max_position_embeddings=128,
        rope_theta=10000.0,
        vocab_size=100,
    )
    bank = IndexerBank.from_model_spec(small_spec, IndexerConfig(block_size=4, head_dim=16))
    diag = SparseEvalDiagnostics(token_budget=16, block_size=4, teacher_pool="sum")
    be = IndexedSparseAttentionBackend(bank, token_budget=16, diagnostics=diag)
    inputs = _make_inputs(b=1, hq=4, hkv=1, tq=64, tk=64, layer_idx=0, seed=12)
    _ = be(inputs, query_chunk_size=16)

    g = diag.summary()["global"]
    assert g is not None
    assert g["eligible_count"] == 49
    assert g["score_target_reduction_ratio"] > 3.5
    assert 0.0 <= g["mass_recall_eligible_mean"] <= 1.0
    assert 0.0 <= g["candidate_recall_eligible_mean"] <= 1.0
    assert 0.0 <= g["token_oracle_recall_eligible_mean"] <= 1.0


def test_block_indexer_checkpoint_roundtrip_and_phase2_compat(tmp_path: Path) -> None:
    model = _build_tiny_qwen3(seed=3)
    bank = _tiny_block_indexer_bank(model, block_size=4, teacher_pool="max", seed=5)
    ckpt = tmp_path / "idx_r4.pt"
    bank.save_checkpoint(ckpt, metadata={"block_size": 4, "teacher_pool": "max", "tokens_seen": 999})
    loaded, meta = IndexerBank.load_checkpoint(ckpt)
    assert loaded.config.block_size == 4
    assert loaded.config.teacher_pool == "max"
    assert meta["tokens_seen"] == 999
    for (k1, v1), (k2, v2) in zip(bank.state_dict().items(), loaded.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)

    ckpt_d128 = tmp_path / "idx_r4_d128.pt"
    spec_d128 = Qwen3Adapter().get_model_spec(model)
    bank_d128 = IndexerBank.from_model_spec(
        spec_d128,
        IndexerConfig(
            num_q_heads=4,
            num_k_heads=1,
            head_dim=128,
            block_size=4,
            teacher_pool="sum",
            rope_theta=10000.0,
        ),
    )
    bank_d128.save_checkpoint(
        ckpt_d128, metadata={"block_size": 4, "head_dim": 128, "teacher_pool": "sum", "tokens_seen": 100}
    )
    loaded_d128, meta_d128 = IndexerBank.load_checkpoint(ckpt_d128)
    assert loaded_d128.config.head_dim == 128
    assert loaded_d128.config.block_size == 4
    assert meta_d128["head_dim"] == 128
    for (k1, v1), (k2, v2) in zip(bank_d128.state_dict().items(), loaded_d128.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)

    p2_ckpt = Path("runs/phase2_indexer/p2_r1_5m_v2_s42/indexer.pt")
    if p2_ckpt.exists():
        p2_bank, _ = IndexerBank.load_checkpoint(p2_ckpt)
        assert p2_bank.config.block_size == 1
        assert p2_bank.config.teacher_pool == "sum"


def test_block_indexer_xpu_smoke_if_available() -> None:
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("XPU not available")
    dev = torch.device("xpu", 0)
    model = _build_tiny_qwen3(seed=42).to(device=dev, dtype=torch.bfloat16)

    for pool in ("sum", "max"):
        bank = _tiny_block_indexer_bank(model, block_size=4, teacher_pool=pool, seed=19).to(
            device=dev, dtype=torch.float32
        )
        seq = torch.randint(0, 256, (1, 20), dtype=torch.long, device=dev)
        be_train = DenseDistillationBackend(bank, grad_accum_steps=1, backward_enabled=True, teacher_pool=pool)
        adapter = Qwen3Adapter(query_chunk_size=6, attention_backend=be_train)
        adapter.install(model)
        with torch.no_grad():
            _ = model.model(input_ids=seq, use_cache=False)
        for p in bank.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()

        diag = SparseEvalDiagnostics(token_budget=8, block_size=4, teacher_pool=pool)
        be_eval = IndexedSparseAttentionBackend(bank, token_budget=8, diagnostics=diag)
        adapter.set_attention_backend(be_eval)
        with torch.no_grad():
            out_full = model(input_ids=seq, use_cache=False).logits
            cache = DynamicCache()
            _ = model(input_ids=seq[:, :10], cache=cache, use_cache=True)
            dec = [model(input_ids=seq[:, s : s + 1], cache=cache, use_cache=True).logits for s in range(10, 20)]
        adapter.uninstall(model)
        assert torch.isfinite(out_full).all()
        torch.testing.assert_close(torch.cat(dec, dim=1), out_full[:, 10:, :], atol=5e-2, rtol=5e-2)
        g = diag.summary()["global"]
        assert g is not None and g["query_count"] == 80  # 20 full + 20 cached across 2 layers

    # QSA partial RoPE (0.5) + pre-pool RMSNorm on XPU
    spec_qsa = Qwen3Adapter().get_model_spec(model)
    bank_qsa = IndexerBank.from_model_spec(
        spec_qsa,
        IndexerConfig(
            num_q_heads=4,
            num_k_heads=1,
            head_dim=16,
            block_size=4,
            teacher_pool="sum",
            rope_theta=10000.0,
            partial_rotary_factor=0.5,
            pre_pool_k_norm=True,
        ),
    ).to(device=dev, dtype=torch.float32)
    seq_q = torch.randint(0, 256, (1, 20), dtype=torch.long, device=dev)
    be_train_q = DenseDistillationBackend(bank_qsa, grad_accum_steps=1, backward_enabled=True, teacher_pool="sum")
    adapter_q = Qwen3Adapter(query_chunk_size=6, attention_backend=be_train_q)
    adapter_q.install(model)
    with torch.no_grad():
        _ = model.model(input_ids=seq_q, use_cache=False)
    for p in bank_qsa.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    diag_qsa = SparseEvalDiagnostics(token_budget=8, block_size=4, teacher_pool="sum")
    adapter_q.set_attention_backend(IndexedSparseAttentionBackend(bank_qsa, token_budget=8, diagnostics=diag_qsa))
    with torch.no_grad():
        out_full_q = model(input_ids=seq_q, use_cache=False).logits
        cache_q = DynamicCache()
        _ = model(input_ids=seq_q[:, :10], cache=cache_q, use_cache=True)
        dec_q = [model(input_ids=seq_q[:, s : s + 1], cache=cache_q, use_cache=True).logits for s in range(10, 20)]
    adapter_q.uninstall(model)
    assert torch.isfinite(out_full_q).all()
    torch.testing.assert_close(torch.cat(dec_q, dim=1), out_full_q[:, 10:, :], atol=5e-2, rtol=5e-2)
    gq = diag_qsa.summary()["global"]
    assert gq is not None and gq["query_count"] == 80


def test_block_indexer_partial_rope_and_pre_pool_k_norm_contracts(tmp_path: Path) -> None:
    set_seed(314)
    model = _build_tiny_qwen3(seed=42)
    spec = Qwen3Adapter().get_model_spec(model)
    cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=16,
        block_size=4,
        teacher_pool="sum",
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        pre_pool_k_norm=True,
    )
    assert cfg.rotary_dim == 8
    bank = IndexerBank.from_model_spec(spec, cfg)
    bank.eval()

    # 1. Dense-limit equivalence (token_budget >= N)
    inputs = _make_inputs(tq=18, tk=18, seed=77)
    ref = dense_attention_reference(inputs, query_chunk_size=5)
    out_dense = IndexedSparseAttentionBackend(bank, token_budget=18)(inputs, query_chunk_size=5)
    torch.testing.assert_close(out_dense.output, ref.output, atol=1e-5, rtol=1e-4)

    # 2. Scale invariance inside a block under pre_pool_k_norm when one token raw_k/hidden is scaled 100x
    raw_a = torch.randn(1, 1, 8, 16)
    raw_b = raw_a.clone()
    raw_b[:, :, 1, :] = raw_b[:, :, 1, :] * 100.0  # outlier at intra-block offset 1
    qpos8 = torch.arange(8, dtype=torch.long).unsqueeze(0)
    kpos8 = torch.arange(8, dtype=torch.long).unsqueeze(0)
    eff8 = kpos8[:, None, :] <= qpos8[:, :, None]
    comp_a = compress_keys_to_blocks(
        raw_a, qpos8, kpos8, eff8, 4, k_norm=bank.get_layer(0).k_norm,
        rope_theta=10000.0, rotary_dim=8, pre_pool_k_norm=True,
    )
    comp_b = compress_keys_to_blocks(
        raw_b, qpos8, kpos8, eff8, 4, k_norm=bank.get_layer(0).k_norm,
        rope_theta=10000.0, rotary_dim=8, pre_pool_k_norm=True,
    )
    torch.testing.assert_close(comp_a.block_keys, comp_b.block_keys, atol=1e-5, rtol=1e-4)

    # 3. Strict causality under suffix mutation
    backend = IndexedSparseAttentionBackend(
        bank, token_budget=8, return_selected_positions=True, record_last_scores=True
    )
    adapter = Qwen3Adapter(query_chunk_size=5, attention_backend=backend)
    adapter.install(model)
    ids_a = torch.randint(0, 256, (1, 18), dtype=torch.long)
    ids_b = ids_a.clone()
    ids_b[:, 11:] = (ids_b[:, 11:] + 41) % 256
    out_a = model(input_ids=ids_a, use_cache=False)
    sa = {l: s[:, :11, :2].clone() for l, s in backend.last_scores.items()}
    pa = {l: p[:, :11, :].clone() for l, p in backend.last_selected_positions.items()}
    out_b = model(input_ids=ids_b, use_cache=False)
    sb = {l: s[:, :11, :2].clone() for l, s in backend.last_scores.items()}
    pb = {l: p[:, :11, :].clone() for l, p in backend.last_selected_positions.items()}
    torch.testing.assert_close(out_a.logits[:, :11], out_b.logits[:, :11], atol=1e-5, rtol=1e-4)
    for l_idx in bank.layer_indices:
        torch.testing.assert_close(sa[l_idx], sb[l_idx], atol=1e-5, rtol=1e-4)
        assert torch.equal(pa[l_idx], pb[l_idx])

    # 4. Prefill vs sequential decode parity (uniform fast path + left-padded ragged fallback)
    seq_u = torch.randint(0, 256, (1, 17), dtype=torch.long)
    full_u = model(input_ids=seq_u, use_cache=False).logits
    cache_u = DynamicCache()
    _ = model(input_ids=seq_u[:, :9], cache=cache_u, use_cache=True)
    dec_u = torch.cat(
        [model(input_ids=seq_u[:, s : s + 1], cache=cache_u, use_cache=True).logits for s in range(9, 17)],
        dim=1,
    )
    torch.testing.assert_close(dec_u, full_u[:, 9:, :], atol=1e-4, rtol=1e-4)

    # Left-padded ragged batch: row 0 has 3 left-pads + 11 real tokens, row 1 has 14 real tokens
    seq_rag = torch.randint(0, 256, (2, 14), dtype=torch.long)
    mask_rag = torch.tensor([[0, 0, 0] + [1] * 11, [1] * 14], dtype=torch.long)
    pos_rag = (mask_rag.cumsum(-1) - 1).clamp_min(0)
    full_rag = model(
        input_ids=seq_rag, attention_mask=mask_rag, position_ids=pos_rag, use_cache=False
    ).logits
    cache_rag = DynamicCache()
    _ = model(
        input_ids=seq_rag[:, :10],
        attention_mask=mask_rag[:, :10],
        position_ids=pos_rag[:, :10],
        cache=cache_rag,
        use_cache=True,
    )
    dec_rag_steps = []
    for s in range(10, 14):
        dec_rag_steps.append(
            model(
                input_ids=seq_rag[:, s : s + 1],
                attention_mask=mask_rag[:, : s + 1],
                position_ids=pos_rag[:, s : s + 1],
                cache=cache_rag,
                use_cache=True,
            ).logits
        )
    dec_rag = torch.cat(dec_rag_steps, dim=1)
    torch.testing.assert_close(dec_rag, full_rag[:, 10:, :], atol=1e-4, rtol=1e-4)
    adapter.uninstall(model)

    # 5. Chunked vs unchunked grad exactness & backbone SHA invariance
    sha_before = compute_backbone_fingerprint(model)
    model_copy = _build_tiny_qwen3(seed=42)
    bank_u = copy.deepcopy(bank)
    bank_c = copy.deepcopy(bank)
    bank_u.train()
    bank_c.train()
    ad_u = Qwen3Adapter(
        query_chunk_size=None, attention_backend=DenseDistillationBackend(bank_u, backward_enabled=True)
    )
    ad_c = Qwen3Adapter(
        query_chunk_size=5, attention_backend=DenseDistillationBackend(bank_c, backward_enabled=True)
    )
    ad_u.install(model)
    ad_c.install(model_copy)
    inp_tr = torch.randint(0, 256, (1, 19), dtype=torch.long)
    with torch.no_grad():
        _ = model.model(input_ids=inp_tr, use_cache=False)
        _ = model_copy.model(input_ids=inp_tr, use_cache=False)
    for (name, pu), (_nc, pc) in zip(bank_u.named_parameters(), bank_c.named_parameters()):
        assert pu.grad is not None and pc.grad is not None and torch.isfinite(pc.grad).all()
        assert pc.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"
        torch.testing.assert_close(pc.grad, pu.grad, atol=1e-5, rtol=1e-4)
    ad_u.uninstall(model)
    ad_c.uninstall(model_copy)
    assert compute_backbone_fingerprint(model) == sha_before

    # 6. Checkpoint roundtrip preserving partial_rotary_factor and pre_pool_k_norm
    ckpt = tmp_path / "qsa_cfg.pt"
    bank.save_checkpoint(ckpt, metadata={"partial_rotary_factor": 0.5, "pre_pool_k_norm": True})
    loaded, meta = IndexerBank.load_checkpoint(ckpt)
    assert loaded.config.partial_rotary_factor == pytest.approx(0.5)
    assert loaded.config.pre_pool_k_norm is True
    assert loaded.config.rotary_dim == 8
    assert meta["partial_rotary_factor"] == 0.5 and meta["pre_pool_k_norm"] is True
    for (k1, v1), (k2, v2) in zip(bank.state_dict().items(), loaded.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
