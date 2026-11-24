"""Unit tests for HHSA Core contracts, reference kernels, and streaming observer."""

from __future__ import annotations

import torch

from hhsa.core.contracts import AttentionInputs
from hhsa.core.observer import AttentionObserver
from hhsa.kernels.torch_reference import (
    dense_attention_reference,
    selected_positions_to_mask,
    sparse_attention_reference,
)


def _make_inputs(
    *,
    b: int = 2,
    hq: int = 8,
    hkv: int = 4,
    tq: int = 12,
    tk: int = 12,
    d: int = 16,
    dv: int = 16,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> AttentionInputs:
    g = torch.Generator().manual_seed(seed)
    q = torch.randn((b, hq, tq, d), generator=g, dtype=dtype)
    k = torch.randn((b, hkv, tk, d), generator=g, dtype=dtype)
    v = torch.randn((b, hkv, tk, dv), generator=g, dtype=dtype)
    q_pos = torch.arange(tq, dtype=torch.long).unsqueeze(0).expand(b, tq).clone()
    k_pos = torch.arange(tk, dtype=torch.long).unsqueeze(0).expand(b, tk).clone()
    valid_mask = torch.ones((b, tq, tk), dtype=torch.bool)
    return AttentionInputs(
        query=q,
        key=k,
        value=v,
        query_positions=q_pos,
        key_positions=k_pos,
        valid_mask=valid_mask,
        scaling=d**-0.5,
        layer_idx=0,
    )


def test_dense_limit_equivalence() -> None:
    inputs = _make_inputs(b=2, hq=8, hkv=4, tq=10, tk=10, d=16)
    dense_out = dense_attention_reference(inputs)
    all_positions = (
        inputs.key_positions[:, None, :].expand(2, 10, 10).clone()
    )  # [B, Tq, Tk]
    sparse_all = sparse_attention_reference(inputs, selected_positions=all_positions)
    torch.testing.assert_close(sparse_all.output, dense_out.output, atol=1e-6, rtol=1e-5)


def test_query_chunking_invariance() -> None:
    inputs = _make_inputs(b=2, hq=8, hkv=4, tq=13, tk=13, d=16)
    obs_full = AttentionObserver(record_last_probs=True)
    obs_chunk = AttentionObserver(record_last_probs=True)
    out_full = dense_attention_reference(inputs, query_chunk_size=None, observer=obs_full)
    out_chunk = dense_attention_reference(inputs, query_chunk_size=3, observer=obs_chunk)
    torch.testing.assert_close(out_chunk.output, out_full.output, atol=1e-6, rtol=1e-5)

    # Observer aggregates over chunks should match full single-chunk pass
    s_full = obs_full.summary()["layers"]["0"]
    s_chunk = obs_chunk.summary()["layers"]["0"]
    assert s_full["query_count"] == s_chunk["query_count"]
    assert abs(s_full["head_entropy_mean"] - s_chunk["head_entropy_mean"]) < 1e-5
    assert abs(s_full["sink_mass_mean"] - s_chunk["sink_mass_mean"]) < 1e-5


def test_causality_future_kv_invariance() -> None:
    inputs_a = _make_inputs(b=1, hq=4, hkv=2, tq=10, tk=10, d=8, seed=11)
    inputs_b = _make_inputs(b=1, hq=4, hkv=2, tq=10, tk=10, d=8, seed=11)
    # Perturb future K/V at positions >= 5
    inputs_b.key[:, :, 5:, :] = inputs_b.key[:, :, 5:, :] + 50.0
    inputs_b.value[:, :, 5:, :] = inputs_b.value[:, :, 5:, :] - 50.0

    obs_a = AttentionObserver(record_last_probs=True)
    obs_b = AttentionObserver(record_last_probs=True)
    out_a = dense_attention_reference(inputs_a, observer=obs_a)
    out_b = dense_attention_reference(inputs_b, observer=obs_b)

    torch.testing.assert_close(out_a.output[:, :, :5, :], out_b.output[:, :, :5, :], atol=1e-6, rtol=1e-5)
    probs_a = obs_a.last_probs[0][0]["probs"][:, :, :5, :5]
    probs_b = obs_b.last_probs[0][0]["probs"][:, :, :5, :5]
    torch.testing.assert_close(probs_a, probs_b, atol=1e-6, rtol=1e-5)


def test_logical_vs_physical_positions_and_permutation() -> None:
    inputs = _make_inputs(b=1, hq=4, hkv=2, tq=6, tk=6, d=8, seed=7)
    # Shift logical positions by +100
    inputs.query_positions = inputs.query_positions + 100
    inputs.key_positions = inputs.key_positions + 100
    sel_logical = torch.tensor(
        [[[100, -1, -1], [100, 101, -1], [100, 102, -1], [101, 103, -1], [100, 104, -1], [102, 105, -1]]],
        dtype=torch.long,
    )
    out_ordered = sparse_attention_reference(inputs, selected_positions=sel_logical)

    # Permute physical KV cache order while updating key_positions accordingly
    perm = torch.tensor([4, 1, 5, 0, 3, 2], dtype=torch.long)
    inputs_perm = AttentionInputs(
        query=inputs.query,
        key=inputs.key[:, :, perm, :],
        value=inputs.value[:, :, perm, :],
        query_positions=inputs.query_positions,
        key_positions=inputs.key_positions[:, perm],
        valid_mask=inputs.valid_mask[:, :, perm],
        scaling=inputs.scaling,
        layer_idx=0,
    )
    out_permuted = sparse_attention_reference(inputs_perm, selected_positions=sel_logical)
    torch.testing.assert_close(out_permuted.output, out_ordered.output, atol=1e-6, rtol=1e-5)


def test_edge_cases_short_duplicates_empty_and_k_ge_n() -> None:
    # T = 1 and T = 2
    for seq_len in (1, 2):
        inp = _make_inputs(b=1, hq=4, hkv=2, tq=seq_len, tk=seq_len, d=8, dv=8)
        out = dense_attention_reference(inp)
        assert out.output.shape == (1, 4, seq_len, 8)
        assert torch.isfinite(out.output).all()

    # Duplicate logical positions in selected_positions must equal deduplicated selection
    inp = _make_inputs(b=1, hq=4, hkv=2, tq=5, tk=5, d=8)
    sel_dedup = torch.tensor([[[0, -1], [0, 1], [1, 2], [0, 3], [2, 4]]], dtype=torch.long)
    sel_dups = torch.tensor(
        [[[0, 0, -1, 0], [0, 1, 1, 0], [1, 2, 1, 2], [0, 3, 3, 0], [2, 4, 2, 4]]],
        dtype=torch.long,
    )
    out_dedup = sparse_attention_reference(inp, selected_positions=sel_dedup)
    out_dups = sparse_attention_reference(inp, selected_positions=sel_dups)
    torch.testing.assert_close(out_dups.output, out_dedup.output, atol=1e-6, rtol=1e-5)

    # Empty candidates (all -1 and K=0) -> finite zeros, no NaNs
    sel_all_neg = torch.full((1, 5, 3), -1, dtype=torch.long)
    out_empty_neg = sparse_attention_reference(inp, selected_positions=sel_all_neg)
    assert torch.isfinite(out_empty_neg.output).all()
    assert (out_empty_neg.output == 0).all()

    sel_k0 = torch.empty((1, 5, 0), dtype=torch.long)
    out_k0 = sparse_attention_reference(inp, selected_positions=sel_k0)
    assert torch.isfinite(out_k0.output).all()
    assert (out_k0.output == 0).all()

    # K >= N with padding/duplicates
    sel_large = torch.arange(12, dtype=torch.long).view(1, 1, 12).expand(1, 5, 12)
    out_large = sparse_attention_reference(inp, selected_positions=sel_large)
    out_dense = dense_attention_reference(inp)
    torch.testing.assert_close(out_large.output, out_dense.output, atol=1e-6, rtol=1e-5)

    # All-False valid_mask row produces zeros without NaN
    inp_masked = _make_inputs(b=1, hq=4, hkv=2, tq=4, tk=4, d=8)
    inp_masked.valid_mask[:, 2, :] = False
    out_masked = dense_attention_reference(inp_masked)
    assert torch.isfinite(out_masked.output).all()
    assert (out_masked.output[:, :, 2, :] == 0).all()


def test_gqa_mha_mqa_head_mappings() -> None:
    for hq, hkv in ((16, 8), (4, 4), (4, 1)):
        inp = _make_inputs(b=2, hq=hq, hkv=hkv, tq=6, tk=6, d=16, dv=12)
        out = dense_attention_reference(inp)
        assert out.output.shape == (2, hq, 6, 12)
        assert torch.isfinite(out.output).all()


def test_padding_batch_and_packed_doc_isolation() -> None:
    # Batch isolation + padding isolation
    inp_a = _make_inputs(b=2, hq=4, hkv=2, tq=8, tk=8, d=8, seed=21)
    inp_b = _make_inputs(b=2, hq=4, hkv=2, tq=8, tk=8, d=8, seed=21)
    # Mark last 2 keys of batch 0 as padding, and completely alter batch 1 + padded keys of batch 0
    inp_a.valid_mask[0, :, 6:] = False
    inp_b.valid_mask[0, :, 6:] = False
    inp_b.key[0, :, 6:, :] = 999.0
    inp_b.value[0, :, 6:, :] = -999.0
    inp_b.query[1] = -inputs_val(inp_b.query[1])
    inp_b.key[1] = inputs_val(inp_b.key[1]) + 10.0

    out_a = dense_attention_reference(inp_a)
    out_b = dense_attention_reference(inp_b)
    torch.testing.assert_close(out_a.output[0, :, :6, :], out_b.output[0, :, :6, :], atol=1e-6, rtol=1e-5)

    # Packed sequence isolation: doc 0 is [0..3], doc 1 is [4..7] with reset positions
    packed_a = _make_inputs(b=1, hq=4, hkv=2, tq=8, tk=8, d=8, seed=31)
    packed_b = _make_inputs(b=1, hq=4, hkv=2, tq=8, tk=8, d=8, seed=31)
    pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=torch.long)
    packed_a.query_positions = pos.clone()
    packed_a.key_positions = pos.clone()
    packed_b.query_positions = pos.clone()
    packed_b.key_positions = pos.clone()

    block_mask = torch.zeros((1, 8, 8), dtype=torch.bool)
    block_mask[0, :4, :4] = True
    block_mask[0, 4:, 4:] = True
    packed_a.valid_mask = block_mask.clone()
    packed_b.valid_mask = block_mask.clone()

    # Corrupt doc 1 tokens in packed_b
    packed_b.query[:, :, 4:, :] += 25.0
    packed_b.key[:, :, 4:, :] -= 25.0
    packed_b.value[:, :, 4:, :] += 25.0

    out_pa = dense_attention_reference(packed_a)
    out_pb = dense_attention_reference(packed_b)
    torch.testing.assert_close(out_pa.output[:, :, :4, :], out_pb.output[:, :, :4, :], atol=1e-6, rtol=1e-5)


def inputs_val(t: torch.Tensor) -> torch.Tensor:
    return t.clone()


def test_observer_metrics_bounds_and_eligibility() -> None:
    inp = _make_inputs(b=1, hq=4, hkv=2, tq=20, tk=20, d=8, seed=99)
    obs = AttentionObserver(
        sink_tokens=4,
        local_windows=(4, 8),
        topk_values=(4, 16, 64),
        min_query_pos=0,
        query_stride=1,
    )
    dense_attention_reference(inp, query_chunk_size=7, observer=obs)
    summary = obs.summary()
    layer = summary["layers"]["0"]
    assert layer["query_count"] == 20
    assert 0.0 <= layer["sink_mass_mean"] <= 1.0 + 1e-5
    for w in ("4", "8"):
        assert 0.0 <= layer["local_mass_mean"][w] <= 1.0 + 1e-5
    assert layer["k90_mean"] <= layer["k95_mean"]
    assert layer["topk_eligible_count"]["4"] == 17  # positions 3..19 have >= 4 valid keys
    assert layer["topk_eligible_count"]["16"] == 5  # positions 15..19 have >= 16 valid keys
    assert layer["topk_eligible_count"]["64"] == 0
    assert layer["topk_mass_eligible_mean"]["64"] is None
    assert 0.0 <= layer["topk_mass_eligible_mean"]["4"] <= 1.0 + 1e-5
    assert 0.0 <= layer["topk_mass_eligible_mean"]["16"] <= 1.0 + 1e-5


def test_selected_positions_to_mask_invalid_shapes() -> None:
    vm = torch.ones((1, 4, 4), dtype=torch.bool)
    kpos = torch.arange(4).unsqueeze(0)
    sel = torch.zeros((1, 4, 2), dtype=torch.long)
    mask = selected_positions_to_mask(sel, kpos, vm)
    assert mask.shape == (1, 4, 4)
    assert mask[:, :, 0].all() and (~mask[:, :, 1:]).all()
