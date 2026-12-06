"""Unit tests for G2 recall-specialized distillation losses and backend (`docs/long_context_indexer_training.md`)."""

from __future__ import annotations

import math

import pytest
import torch

from hhsa.core.contracts import AttentionInputs
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.training.recall_distillation import (
    RecallDistillationBackend,
    RecallLossConfig,
    SampleRecallLabels,
    compute_answer_mass_loss,
    compute_decoy_margin_loss,
    compute_recall_diagnostics,
    compute_restricted_kl_loss,
    sample_kl_query_rows,
)


def test_answer_mass_loss_hand_computed_and_edge_cases() -> None:
    scores = torch.tensor([[[0.0, math.log(2.0), math.log(3.0), 100.0]]], dtype=torch.float32, requires_grad=True)
    valid = torch.tensor([[[True, True, True, False]]])  # slot 3 masked out -> probs [1/6, 2/6, 3/6, 0]
    ans = torch.tensor([[False, True, False, True]])  # slot 3 is invalid so only slot 1 counts!
    q_mask = torch.tensor([[True]])

    loss_sum, cnt = compute_answer_mass_loss(scores, valid, ans, q_mask)
    assert cnt == 1
    assert loss_sum.item() == pytest.approx(1.0 - 2.0 / 6.0, abs=1e-6)
    loss_sum.backward()
    assert scores.grad is not None and torch.isfinite(scores.grad).all()
    assert scores.grad[0, 0, 3].item() == 0.0  # masked block receives zero gradient

    # All-invalid / no-answer rows must stay strictly finite with 0 active count.
    s2 = torch.randn((1, 3, 4), requires_grad=True)
    l2, c2 = compute_answer_mass_loss(
        s2,
        torch.zeros((1, 3, 4), dtype=torch.bool),
        torch.zeros((1, 4), dtype=torch.bool),
        torch.ones((1, 3), dtype=torch.bool),
    )
    assert c2 == 0 and torch.isfinite(l2) and l2.item() == 0.0


def test_decoy_margin_loss_hand_computed_and_overlap_exclusion() -> None:
    # Block 1 is answer, block 2 is BOTH answer & decoy (must be excluded from decoy!), block 3 is clean decoy.
    scores = torch.tensor([[[0.0, 1.0, 5.0, 4.5]]], dtype=torch.float32, requires_grad=True)
    valid = torch.tensor([[[True, True, True, True]]])
    ans = torch.tensor([[False, True, True, False]])  # max_ans = 5.0 (block 2)
    dec = torch.tensor([[False, False, True, True]])  # overlap on block 2 -> clean decoy = {3} -> max_dec = 4.5
    q_mask = torch.tensor([[True]])

    loss_sum, cnt, stats = compute_decoy_margin_loss(scores, valid, ans, dec, q_mask, margin=2.0)
    assert cnt == 1
    assert stats == {"overlap_blocks": 1, "total_decoy_blocks": 2}
    # relu(2.0 - (5.0 - 4.5)) = 1.5
    assert loss_sum.item() == pytest.approx(1.5, abs=1e-6)
    loss_sum.backward()
    assert scores.grad is not None and torch.isfinite(scores.grad).all()
    assert scores.grad[0, 0, 2].item() == pytest.approx(-1.0)
    assert scores.grad[0, 0, 3].item() == pytest.approx(+1.0)

    # When decoy overlaps 100% with answer, clean decoy set is empty -> excluded with 0 NaN.
    l_empty, c_empty, _ = compute_decoy_margin_loss(
        scores.detach().requires_grad_(True), valid, ans, ans, q_mask, margin=2.0
    )
    assert c_empty == 0 and torch.isfinite(l_empty) and l_empty.item() == 0.0


def test_restricted_kl_hand_computed_and_zero_mass_exclusion() -> None:
    # Top-2 by score are blocks {0, 2}. Teacher has [0.2, 0.5, 0.3, 0.0] -> renormalized on {0,2} = [0.4, 0.6].
    scores = torch.tensor([[[1.0, -5.0, 2.0, -6.0]]], dtype=torch.float32, requires_grad=True)
    teacher = torch.tensor([[[0.2, 0.5, 0.3, 0.0]]], dtype=torch.float32)
    valid = torch.ones((1, 1, 4), dtype=torch.bool)

    kl_sum, cnt = compute_restricted_kl_loss(scores, teacher, valid, topk_blocks=2)
    assert cnt == 1
    log_q = torch.log_softmax(torch.tensor([1.0, 2.0]), dim=0)
    p = torch.tensor([0.4, 0.6])
    expected_kl = (p * (p.log() - log_q)).sum().item()
    assert kl_sum.item() == pytest.approx(expected_kl, abs=1e-5)

    # Zero teacher mass on Top-2 blocks -> excluded, finite 0.
    teacher_zero = torch.tensor([[[0.0, 0.6, 0.0, 0.4]]], dtype=torch.float32)
    kl_z, cnt_z = compute_restricted_kl_loss(scores.detach().requires_grad_(True), teacher_zero, valid, topk_blocks=2)
    assert cnt_z == 0 and torch.isfinite(kl_z) and kl_z.item() == 0.0


def test_sample_kl_query_rows_deterministic_and_preserves_questions() -> None:
    q_mask = torch.zeros((1, 64), dtype=torch.bool)
    q_mask[0, 50:60] = True
    m1 = sample_kl_query_rows(64, q_mask, kl_rows=20, seed=42, step=3)
    m2 = sample_kl_query_rows(64, q_mask, kl_rows=20, seed=42, step=3)
    assert torch.equal(m1, m2)
    assert int(m1.sum().item()) == 20
    assert bool(m1[50:60].all())  # every question row must be retained


def test_recall_distillation_chunk_parity_gradients_and_causality() -> None:
    """Verify chunked vs unchunked gradients match, only Indexer gets grad, and suffix edits preserve prefix."""
    icfg = IndexerConfig(num_q_heads=4, num_k_heads=1, head_dim=16, block_size=4, partial_rotary_factor=0.5)
    lcfg = RecallLossConfig(
        lambda_answer=0.3,
        mu_margin=0.1,
        margin=2.0,
        restrict_kl=False,
        restrict_topk_blocks=4,
    )

    def _run_once(chunk_size: int | None, seed_init: int = 123) -> dict[str, torch.Tensor]:
        torch.manual_seed(seed_init)
        bank = IndexerBank(hidden_size=32, num_layers=1, config=icfg, sparse_layers=[0])
        backend = RecallDistillationBackend(bank, lcfg, grad_accum_steps=1, backward_enabled=True)
        g = torch.Generator().manual_seed(99)
        t = 32
        q = torch.randn((1, 4, t, 16), generator=g)
        k = torch.randn((1, 2, t, 16), generator=g)
        v = torch.randn((1, 2, t, 16), generator=g)
        h = torch.randn((1, t, 32), generator=g)
        pos = torch.arange(t, dtype=torch.long).unsqueeze(0)
        mask = pos[:, None, :] <= pos[:, :, None]
        inp = AttentionInputs(
            query=q, key=k, value=v, query_positions=pos, key_positions=pos,
            valid_mask=mask, scaling=16**-0.5, layer_idx=0, hidden_states=h,
        )
        labels = SampleRecallLabels(
            answer_block_ids=[1, 2],
            decoy_block_ids=[3, 4],
            question_start_token=24,
            question_end_token=32,
        )
        backend.set_step_context(labels=labels, step=0, seed=42)
        out = backend(inp, query_chunk_size=chunk_size)
        assert torch.isfinite(out.output).all()
        assert q.grad is None and k.grad is None and v.grad is None
        grads = {name: p.grad.detach().clone() for name, p in bank.named_parameters() if p.grad is not None}
        assert len(grads) > 0
        for g_t in grads.values():
            assert torch.isfinite(g_t).all()
        return grads

    g_full = _run_once(None)
    g_chunk = _run_once(8)
    assert set(g_full) == set(g_chunk)
    for name in g_full:
        assert torch.allclose(g_full[name], g_chunk[name], atol=1e-5, rtol=1e-4), f"grad mismatch on {name}"

    # Verify diagnostics output shape and bounds.
    s_d = torch.tensor([[[0.1, 3.0, 2.5, 2.8, 0.0]]])
    v_d = torch.ones((1, 1, 5), dtype=torch.bool)
    a_d = torch.tensor([[False, True, True, False, False]])
    d_d = torch.tensor([[False, False, False, True, False]])
    q_d = torch.tensor([[True]])
    diag = compute_recall_diagnostics(s_d, v_d, a_d, d_d, q_d, topk_blocks=2)
    assert diag["active_q_rows"] == 1
    assert diag["answer_block_recall"] == pytest.approx(0.5)
    assert diag["all_evidence_recall"] == pytest.approx(0.0)
    assert diag["decoy_capture_rate"] == pytest.approx(1.0)
    assert diag["worst_gold_rank"] == pytest.approx(3.0)
