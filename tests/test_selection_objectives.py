"""CPU unit tests for Selection-Error-targeted distillation objectives."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from hhsa.training.selection_objectives import (
    compute_attention_output_distill_loss,
    compute_teacher_topk_ranking_loss,
)


def test_teacher_topk_ranking_loss_gradient_direction_and_nan_safety() -> None:
    torch.manual_seed(0)
    b, m, n_blk = 1, 4, 16
    scores = torch.randn((b, m, n_blk), requires_grad=True)
    # Row 0: <2 valid blocks; Row 1: zero teacher mass; Rows 2-3: normal
    valid = torch.ones((b, m, n_blk), dtype=torch.bool)
    valid[0, 0, 1:] = False
    teacher = torch.softmax(torch.randn((b, m, n_blk)) * 2.0, dim=-1)
    teacher[0, 1, :] = 0.0

    loss_sum, active, diag = compute_teacher_topk_ranking_loss(
        scores,
        teacher,
        valid,
        topk_blocks=4,
        max_pos_fraction=0.25,
        hard_neg_blocks=4,
        margin=1.0,
    )
    assert active == 2
    assert torch.isfinite(loss_sum)
    assert loss_sum.item() > 0.0
    assert 0.0 <= diag["mean_topk_recall_proxy"] <= 1.0

    loss_sum.backward()
    assert scores.grad is not None
    assert torch.isfinite(scores.grad).all()
    # Inactive rows must have exact zero grad
    assert torch.all(scores.grad[0, 0] == 0.0)
    assert torch.all(scores.grad[0, 1] == 0.0)

    # Active row 2: Teacher Top-4 blocks get negative grad (pushed UP)
    t_top4 = torch.topk(teacher[0, 2], k=4).indices
    assert (scores.grad[0, 2, t_top4] < 0.0).all()
    # Hard negatives outside Teacher Top-4 get positive grad (pushed DOWN)
    pos_mask = torch.zeros(n_blk, dtype=torch.bool)
    pos_mask[t_top4] = True
    neg_grads = scores.grad[0, 2, ~pos_mask]
    assert (neg_grads >= 0.0).all()
    assert (neg_grads > 0.0).sum().item() == 4


def test_teacher_topk_ranking_loss_improves_topk_recall() -> None:
    torch.manual_seed(7)
    b, m, n_blk = 1, 6, 32
    valid = torch.ones((b, m, n_blk), dtype=torch.bool)
    teacher = torch.softmax(torch.randn((b, m, n_blk)) * 3.0, dim=-1)
    scores = torch.nn.Parameter(torch.randn((b, m, n_blk)) * 0.5)
    opt = torch.optim.Adam([scores], lr=0.2)

    _, _, diag0 = compute_teacher_topk_ranking_loss(scores, teacher, valid, topk_blocks=4)
    for _ in range(40):
        opt.zero_grad()
        loss_sum, active, _ = compute_teacher_topk_ranking_loss(scores, teacher, valid, topk_blocks=4)
        (loss_sum / active).backward()
        opt.step()
    _, _, diag1 = compute_teacher_topk_ranking_loss(scores, teacher, valid, topk_blocks=4)
    assert diag1["mean_topk_recall_proxy"] > diag0["mean_topk_recall_proxy"]
    assert diag1["mean_topk_recall_proxy"] >= 0.95


def test_attention_output_distill_exact_dense_convergence_and_grad() -> None:
    torch.manual_seed(11)
    b, hq, hkv, tk, d = 1, 4, 2, 32, 16
    r = 4
    n_blk = tk // r  # 8 blocks
    scaling = 1.0 / math.sqrt(d)

    q_full = torch.randn((b, hq, tk, d))
    k_full = torch.randn((b, hkv, tk, d))
    v_full = torch.randn((b, hkv, tk, d))
    # Exact dense causal SDPA
    k_rep = k_full.repeat_interleave(hq // hkv, dim=1)
    v_rep = v_full.repeat_interleave(hq // hkv, dim=1)
    out_full = F.scaled_dot_product_attention(q_full, k_rep, v_rep, is_causal=True, scale=scaling)

    # Evaluate on last 4 query positions (q_pos = 28..31 -> q_blk = 7 -> 7 eligible past blocks 0..6)
    row_idx = torch.arange(28, 32, dtype=torch.long)
    q_chunk = q_full[:, :, row_idx, :]
    o_dense = out_full[:, :, row_idx, :]
    q_pos = row_idx.unsqueeze(0)  # [1, 4]
    valid = torch.zeros((b, 4, n_blk), dtype=torch.bool)
    valid[:, :, :7] = True

    # Uniform teacher probs over valid blocks
    teacher = valid.to(torch.float32) / valid.sum(dim=-1, keepdim=True).to(torch.float32)

    # When all 7 blocks are in support and scores >> theta, gated output matches dense exact output
    high_scores = torch.full((b, 4, n_blk), 20.0)
    high_scores[:, :, 7] = -20.0
    loss_exact, active, diag_exact = compute_attention_output_distill_loss(
        high_scores,
        teacher,
        valid,
        q_chunk,
        k_full,
        v_full,
        o_dense,
        q_pos,
        scaling=scaling,
        block_size=r,
        topk_blocks=7,
        support_topk_blocks=7,
        gate_tau=0.05,
        mandatory_sink_blocks=1,
    )
    assert active == 4
    assert diag_exact["mean_rel_l2"] < 0.05

    # Differentiable optimization with K=3 reduces Rel-L2 monotonically and leaves Q/K/V untouched
    scores = torch.nn.Parameter(torch.randn((b, 4, n_blk)) * 0.2)
    opt = torch.optim.Adam([scores], lr=0.25)
    loss0, act0, d0 = compute_attention_output_distill_loss(
        scores,
        teacher,
        valid,
        q_chunk,
        k_full,
        v_full,
        o_dense,
        q_pos,
        scaling=scaling,
        block_size=r,
        topk_blocks=3,
        support_topk_blocks=7,
        gate_tau=0.5,
        mandatory_sink_blocks=1,
    )
    assert act0 == 4
    assert torch.isfinite(loss0)
    for _ in range(35):
        opt.zero_grad()
        ls, ac, _ = compute_attention_output_distill_loss(
            scores,
            teacher,
            valid,
            q_chunk,
            k_full,
            v_full,
            o_dense,
            q_pos,
            scaling=scaling,
            block_size=r,
            topk_blocks=3,
            support_topk_blocks=7,
            gate_tau=0.5,
            mandatory_sink_blocks=1,
        )
        (ls / ac).backward()
        assert scores.grad is not None and torch.isfinite(scores.grad).all()
        opt.step()
    _, _, d1 = compute_attention_output_distill_loss(
        scores,
        teacher,
        valid,
        q_chunk,
        k_full,
        v_full,
        o_dense,
        q_pos,
        scaling=scaling,
        block_size=r,
        topk_blocks=3,
        support_topk_blocks=7,
        gate_tau=0.5,
        mandatory_sink_blocks=1,
    )
    assert d1["mean_rel_l2"] < d0["mean_rel_l2"]
