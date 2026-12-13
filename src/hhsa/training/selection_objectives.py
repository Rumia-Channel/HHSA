"""Selection-Error-targeted distillation objectives (CPU-designed & unit-tested).

Structural 128K ablation on ``arm3_stage0_L8192`` established that ~79-80% of AMR loss
and ~72-74% of Attention Output Rel-L2 error stem from Indexer **Selection Error**
(especially Candidate Pool -> Final Top-K boundary errors), whereas Full KL dilutes
gradients across low-mass tail blocks and Restricted KL erases the in-set vs out-of-set
boundary contrast.

This module implements two drop-in, streaming-compatible objectives that directly target
Selection Error without materializing O(L^2) attention matrices or unfreezing the host:

1. ``compute_teacher_topk_ranking_loss``:
   Mass-weighted smooth boundary margin loss separating Teacher Top-K blocks from the
   Student's hardest false-positive blocks outside Teacher Top-K. Reuses the existing
   streaming ``teacher_probs`` tensor at near-zero compute/VRAM overhead.

2. ``compute_attention_output_distill_loss``:
   Value-aware differentiable log-sigmoid gated Attention Output Relative-L2 distillation
   against the frozen backbone's exact dense SDPA output ``out_full``, evaluated on a
   compact union support (Student Top-K ∪ Teacher Top-K ∪ mandatory sink + active tail).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def compute_teacher_topk_ranking_loss(
    scores: torch.Tensor,
    teacher_probs: torch.Tensor,
    valid_mask: torch.BoolTensor,
    *,
    topk_blocks: int = 512,
    max_pos_fraction: float = 0.25,
    hard_neg_blocks: int | None = None,
    margin: float = 1.0,
    neg_tau: float = 1.0,
    softplus_tau: float = 1.0,
    weight_by_teacher_mass: bool = True,
) -> tuple[torch.Tensor, int, dict[str, float]]:
    """Compute mass-weighted smooth boundary ranking loss over Teacher Top-K vs Hard Negatives.

    Args:
        scores: Student block logits ``[B, M, N_blk]`` (or ``[M, N_blk]``).
        teacher_probs: Detached block teacher mass ``[B, M, N_blk]`` (or ``[M, N_blk]``).
        valid_mask: Boolean eligible-block mask (Leader: causal completed blocks;
            Follower: ``C_l & causal``).
        topk_blocks: Target positive block budget ``K_blk`` (e.g. 512 for K=2048 @ r=4).
        max_pos_fraction: Upper cap on ``K_i / n_valid`` so short prefixes retain a rich
            negative set (default 0.25 -> >= 75% negative blocks).
        hard_neg_blocks: Number of hardest student false-positive blocks outside Teacher
            Top-K aggregated via smooth LogSumExp. Defaults to ``topk_blocks``.
        margin: Target score separation ``m_rank`` between positives and hard negatives.
        neg_tau: Temperature for smooth LogSumExp over hard negatives (> 0).
        softplus_tau: Temperature for softplus margin smoothness (> 0).
        weight_by_teacher_mass: If True, weight each positive block by its normalized
            teacher mass within Teacher Top-K (aligns directly with AMR).

    Returns:
        ``(loss_sum, active_rows, diagnostics)`` where ``loss_sum`` is summed over active
        rows (matching chunk-invariant scaling in ``GADRecallDistillationBackend``).
    """
    squeeze = scores.ndim == 2
    if squeeze:
        scores = scores.unsqueeze(0)
        teacher_probs = teacher_probs.unsqueeze(0)
        valid_mask = valid_mask.unsqueeze(0)
    if scores.ndim != 3:
        raise ValueError(f"scores must be 2D or 3D, got shape {tuple(scores.shape)}")
    if teacher_probs.shape != scores.shape or valid_mask.shape != scores.shape:
        raise ValueError("scores, teacher_probs, and valid_mask must have identical shapes")
    if neg_tau <= 0.0 or softplus_tau <= 0.0:
        raise ValueError("neg_tau and softplus_tau must be > 0")
    if not (0.0 < max_pos_fraction < 1.0):
        raise ValueError(f"max_pos_fraction must be in (0, 1), got {max_pos_fraction}")

    b, m, n_blk = scores.shape
    device = scores.device
    zero = scores.sum() * 0.0
    if m == 0 or n_blk < 2:
        return zero, 0, {"mean_pos_neg_gap": 0.0, "mean_topk_recall_proxy": 0.0}

    s_fp32 = scores.to(torch.float32)
    t_fp32 = teacher_probs.detach().to(torch.float32).masked_fill(~valid_mask, 0.0)
    n_valid = valid_mask.sum(dim=-1)  # [B, M]
    t_sum = t_fp32.sum(dim=-1)  # [B, M]
    row_active = (n_valid >= 2) & (t_sum > 1e-12)
    active_count = int(row_active.sum().item())
    if active_count == 0:
        return zero, 0, {"mean_pos_neg_gap": 0.0, "mean_topk_recall_proxy": 0.0}

    k_cap = max(1, min(int(topk_blocks), n_blk - 1))
    m_neg_cap = max(1, min(int(hard_neg_blocks if hard_neg_blocks is not None else topk_blocks), n_blk - 1))

    # Per-row adaptive K_i = clip(floor(max_pos_fraction * n_valid), 1, min(k_cap, n_valid - 1))
    k_per_row = torch.clamp(
        torch.floor(n_valid.to(torch.float32) * float(max_pos_fraction)).to(torch.long),
        min=1,
        max=k_cap,
    )
    k_per_row = torch.minimum(k_per_row, (n_valid - 1).clamp_min(1))

    with torch.no_grad():
        t_masked = t_fp32.masked_fill(~valid_mask, float("-inf"))
        _, t_top_idx = torch.topk(t_masked, k=k_cap, dim=-1, largest=True, sorted=True)
        rank_grid = torch.arange(k_cap, device=device, dtype=torch.long)[None, None, :]
        pos_in_top = rank_grid < k_per_row.unsqueeze(-1)
        pos_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
        pos_mask.scatter_(dim=-1, index=t_top_idx, src=pos_in_top)
        pos_mask = pos_mask & valid_mask & row_active.unsqueeze(-1)

        neg_pool_mask = valid_mask & (~pos_mask) & row_active.unsqueeze(-1)
        n_neg_avail = neg_pool_mask.sum(dim=-1)
        # Ensure every active row has both >=1 positive and >=1 negative
        has_both = row_active & pos_mask.any(dim=-1) & (n_neg_avail >= 1)
        active_count = int(has_both.sum().item())
        if active_count == 0:
            return zero, 0, {"mean_pos_neg_gap": 0.0, "mean_topk_recall_proxy": 0.0}

        pos_mask = pos_mask & has_both.unsqueeze(-1)
        neg_pool_mask = neg_pool_mask & has_both.unsqueeze(-1)

        # Hard negatives: top m_neg_cap highest-scoring student blocks outside Teacher Top-K
        s_neg_det = s_fp32.detach().masked_fill(~neg_pool_mask, float("-inf"))
        _, neg_top_idx = torch.topk(s_neg_det, k=m_neg_cap, dim=-1, largest=True, sorted=True)
        neg_cap_per_row = torch.minimum(
            torch.full_like(n_neg_avail, m_neg_cap), n_neg_avail.clamp_min(1)
        )
        neg_rank_grid = torch.arange(m_neg_cap, device=device, dtype=torch.long)[None, None, :]
        neg_in_top = neg_rank_grid < neg_cap_per_row.unsqueeze(-1)
        hard_neg_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
        hard_neg_mask.scatter_(dim=-1, index=neg_top_idx, src=neg_in_top)
        hard_neg_mask = hard_neg_mask & neg_pool_mask

        # Positive weights
        if weight_by_teacher_mass:
            raw_w = t_fp32.masked_fill(~pos_mask, 0.0)
            w_sum = raw_w.sum(dim=-1, keepdim=True)
            uniform_w = pos_mask.to(torch.float32) / pos_mask.sum(dim=-1, keepdim=True).clamp_min(1).to(torch.float32)
            pos_w = torch.where(w_sum > 1e-12, raw_w / w_sum.clamp_min(1e-12), uniform_w)
        else:
            pos_w = pos_mask.to(torch.float32) / pos_mask.sum(dim=-1, keepdim=True).clamp_min(1).to(torch.float32)

        # Diagnostic: student Top-K_i recall against Teacher Top-K_i
        s_valid_det = s_fp32.detach().masked_fill(~valid_mask, float("-inf"))
        _, s_top_idx = torch.topk(s_valid_det, k=k_cap, dim=-1, largest=True, sorted=True)
        s_top_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
        s_top_mask.scatter_(dim=-1, index=s_top_idx, src=pos_in_top)
        s_top_mask = s_top_mask & valid_mask
        hits = (s_top_mask & pos_mask).sum(dim=-1).to(torch.float32)
        pos_cnt = pos_mask.sum(dim=-1).clamp_min(1).to(torch.float32)
        mean_recall_proxy = float((hits[has_both] / pos_cnt[has_both]).mean().item())

    # Smooth LogSumExp boundary over hard negatives (differentiable w.r.t. student scores!)
    # s_neg_lse = tau * (logsumexp(s_j / tau) - log(|N_i|))
    neg_logits = (s_fp32 / float(neg_tau)).masked_fill(~hard_neg_mask, float("-inf"))
    # Guard inactive rows so logsumexp never produces -inf -> NaN in backward
    safe_neg_logits = torch.where(
        has_both.unsqueeze(-1),
        neg_logits,
        torch.zeros_like(neg_logits),
    )
    n_hard = hard_neg_mask.sum(dim=-1).clamp_min(1).to(torch.float32)
    s_neg_boundary = float(neg_tau) * (
        torch.logsumexp(safe_neg_logits, dim=-1) - torch.log(n_hard)
    )  # [B, M]

    # Weighted softplus margin over positive blocks
    gap = s_fp32 - s_neg_boundary.unsqueeze(-1)  # [B, M, N_blk]
    # Zero out non-positive slots BEFORE softplus so gradients only flow to pos & hard_neg
    safe_gap = torch.where(pos_mask, gap, torch.zeros_like(gap))
    per_blk_loss = F.softplus((float(margin) - safe_gap) / float(softplus_tau)) * float(softplus_tau)
    per_row_loss = (per_blk_loss * pos_w).sum(dim=-1)
    loss_sum = torch.where(has_both, per_row_loss, torch.zeros_like(per_row_loss)).sum()

    with torch.no_grad():
        mean_gap = float(((gap * pos_w).sum(dim=-1)[has_both]).mean().item())

    return loss_sum, active_count, {
        "mean_pos_neg_gap": mean_gap,
        "mean_topk_recall_proxy": mean_recall_proxy,
    }


def compute_attention_output_distill_loss(
    scores: torch.Tensor,
    teacher_probs: torch.Tensor,
    valid_mask: torch.BoolTensor,
    query_chunk: torch.Tensor,
    key_full: torch.Tensor,
    value_full: torch.Tensor,
    out_dense_chunk: torch.Tensor,
    q_pos_chunk: torch.LongTensor,
    *,
    scaling: float,
    block_size: int = 4,
    topk_blocks: int = 512,
    support_topk_blocks: int | None = None,
    max_pos_fraction: float | None = None,
    gate_tau: float = 1.0,
    mandatory_sink_blocks: int = 1,
    block_slot_ids: torch.LongTensor | None = None,
    row_chunk_size: int = 16,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, int, dict[str, float]]:
    """Differentiable log-sigmoid gated Attention Output Relative-L2 distillation loss.

    Approximates discrete Top-K sparse attention on a compact union support
    ``U_i = (Student Top-K_sup ∪ Teacher Top-K_sup ∪ Sink) ∩ valid_i`` plus the active
    current-block recent tail ``[q_blk * r .. q_pos]``. Each past block ``b ∈ U_i``
    receives a differentiable log-gate ``log sigmoid((s_{i,b} - theta_i) / gate_tau)``
    added to frozen backbone token attention logits, where ``theta_i`` is the detached
    ``K``-th largest student score. Mandatory sink blocks and the active recent tail
    always receive log-gate ``0.0`` (matching HHSA inference).

    Gradients flow ONLY into ``scores`` (frozen ``Q/K/V`` and ``out_dense_chunk`` are
    strictly detached).
    """
    if scores.ndim != 3:
        raise ValueError(f"scores must be [B, M, N_blk], got {tuple(scores.shape)}")
    if gate_tau <= 0.0:
        raise ValueError(f"gate_tau must be > 0, got {gate_tau}")

    b, m, n_blk = scores.shape
    _bq, hq, mq, d = query_chunk.shape
    _bk, hkv, tk, dk = key_full.shape
    if mq != m or _bq != b or _bk != b or dk != d:
        raise ValueError("Shape mismatch among scores, query_chunk, and key_full")
    if value_full.shape != key_full.shape or out_dense_chunk.shape != query_chunk.shape:
        raise ValueError("Shape mismatch for value_full or out_dense_chunk")
    if hq % hkv != 0:
        raise ValueError(f"hq={hq} must be divisible by hkv={hkv}")

    device = scores.device
    r = max(1, int(block_size))
    zero = scores.sum() * 0.0
    if m == 0 or n_blk == 0:
        return zero, 0, {"mean_rel_l2": 0.0, "mean_support_blocks": 0.0}

    n_valid = valid_mask.sum(dim=-1)  # [B, M]
    row_active = n_valid >= 2
    active_count = int(row_active.sum().item())
    if active_count == 0:
        return zero, 0, {"mean_rel_l2": 0.0, "mean_support_blocks": 0.0}

    k_sup = max(1, min(int(support_topk_blocks if support_topk_blocks is not None else topk_blocks), n_blk))
    k_thresh = max(1, min(int(topk_blocks), n_blk))
    n_rep = hq // hkv
    q_det = query_chunk.detach().to(torch.float32) * float(scaling)
    k_det = key_full.detach()
    v_det = value_full.detach()
    o_dense = out_dense_chunk.detach().to(torch.float32)
    s_fp32 = scores.to(torch.float32)

    loss_terms: list[torch.Tensor] = []
    rel_l2_sum = 0.0
    support_blk_sum = 0.0
    counted_rows = 0
    step = max(1, int(row_chunk_size))

    for bi in range(b):
        for r0 in range(0, m, step):
            r1 = min(m, r0 + step)
            act_c = row_active[bi, r0:r1]
            if not bool(act_c.any().item()):
                continue

            for local_i in range(r1 - r0):
                mi = r0 + local_i
                if not bool(act_c[local_i].item()):
                    continue

                v_mask_i = valid_mask[bi, mi]  # [N_blk]
                n_val_i = int(n_valid[bi, mi].item())
                s_i = s_fp32[bi, mi]  # [N_blk] (requires grad!)
                t_i = teacher_probs[bi, mi].detach().to(torch.float32)

                with torch.no_grad():
                    s_det_i = s_i.detach().masked_fill(~v_mask_i, float("-inf"))
                    t_det_i = t_i.masked_fill(~v_mask_i, float("-inf"))
                    if max_pos_fraction is not None:
                        k_frac = max(1, int(n_val_i * float(max_pos_fraction)))
                        k_th_i = min(k_thresh, k_frac, max(1, n_val_i - 1))
                    else:
                        k_th_i = min(k_thresh, n_val_i)
                    k_sp_i = min(k_sup, n_val_i)

                    all_kept = k_th_i >= n_val_i
                    if all_kept:
                        theta_i = None
                    else:
                        top_vals_th, _ = torch.topk(s_det_i, k=k_th_i + 1, largest=True, sorted=True)
                        # Exact midpoint between the k-th kept block and (k+1)-th excluded block
                        theta_i = 0.5 * (top_vals_th[-2] + top_vals_th[-1])

                    _, s_idx = torch.topk(s_det_i, k=k_sp_i, largest=True, sorted=False)
                    _, t_idx = torch.topk(t_det_i, k=k_sp_i, largest=True, sorted=False)

                    u_mask = torch.zeros((n_blk,), dtype=torch.bool, device=device)
                    u_mask.scatter_(0, s_idx, True)
                    u_mask.scatter_(0, t_idx, True)
                    n_sink = max(0, int(mandatory_sink_blocks))
                    if block_slot_ids is not None:
                        slot_ids_i = block_slot_ids[bi, mi]  # [M_cand]
                        if n_sink > 0:
                            u_mask = u_mask | ((slot_ids_i >= 0) & (slot_ids_i < n_sink))
                    else:
                        if n_sink > 0:
                            u_mask[: min(n_sink, n_blk)] = True
                    u_mask = u_mask & v_mask_i
                    u_slots = torch.nonzero(u_mask, as_tuple=False).squeeze(-1)  # [U] indices into s_i
                    n_u = int(u_slots.shape[0])
                    if n_u == 0:
                        continue
                    u_blks = (
                        slot_ids_i.index_select(0, u_slots)
                        if block_slot_ids is not None
                        else u_slots
                    )  # [U] actual global block IDs

                    # Expand past support blocks to token indices [U * r]
                    offs = torch.arange(r, device=device, dtype=torch.long)
                    past_toks = (u_blks[:, None] * r + offs[None, :]).reshape(-1)  # [U*r]

                    # Active current-block recent tail [q_blk * r .. q_pos]
                    q_pos_i = int(q_pos_chunk[bi, mi].item())
                    q_blk_i = q_pos_i // r
                    tail_start = q_blk_i * r
                    tail_end = min(tk, q_pos_i + 1)
                    if tail_end > tail_start:
                        tail_toks = torch.arange(tail_start, tail_end, device=device, dtype=torch.long)
                        all_toks = torch.cat([past_toks, tail_toks], dim=0)
                        n_tail = int(tail_toks.shape[0])
                    else:
                        all_toks = past_toks
                        n_tail = 0

                    # Gather frozen K, V for support tokens only
                    k_u = k_det[bi, :, all_toks, :].to(torch.float32)  # [Hkv, T_u, D]
                    v_u = v_det[bi, :, all_toks, :].to(torch.float32)  # [Hkv, T_u, D]
                    if n_rep > 1:
                        k_u = k_u.repeat_interleave(n_rep, dim=0)  # [Hq, T_u, D]
                        v_u = v_u.repeat_interleave(n_rep, dim=0)  # [Hq, T_u, D]

                    q_i = q_det[bi, :, mi, :]  # [Hq, D]
                    base_logits = torch.einsum("hd,htd->ht", q_i, k_u)  # [Hq, T_u]
                    is_sink_blk = u_blks < n_sink

                # Differentiable block log-gate for past support blocks (0.0 for sink & active tail)
                s_u = s_i.index_select(0, u_slots)  # [U] (grad flows here!)
                if theta_i is None:
                    blk_log_gate = s_u * 0.0
                else:
                    blk_log_gate = F.logsigmoid((s_u - theta_i) / float(gate_tau))
                    blk_log_gate = torch.where(is_sink_blk, torch.zeros_like(blk_log_gate), blk_log_gate)
                past_tok_gate = blk_log_gate.repeat_interleave(r)  # [U * r]
                if n_tail > 0:
                    tok_gate = torch.cat(
                        [past_tok_gate, torch.zeros((n_tail,), dtype=torch.float32, device=device)],
                        dim=0,
                    )
                else:
                    tok_gate = past_tok_gate

                gated_logits = base_logits + tok_gate.unsqueeze(0)  # [Hq, T_u]
                attn_w = torch.softmax(gated_logits, dim=-1)  # [Hq, T_u]
                o_hat = torch.einsum("ht,htd->hd", attn_w, v_u)  # [Hq, D]

                o_ref = o_dense[bi, :, mi, :]  # [Hq, D]
                diff_sq = (o_hat - o_ref).pow(2).sum(dim=-1)  # [Hq]
                ref_sq = o_ref.pow(2).sum(dim=-1).clamp_min(float(eps))  # [Hq]
                rel_l2_sq = (diff_sq / ref_sq).mean()
                loss_terms.append(rel_l2_sq)

                with torch.no_grad():
                    rel_l2_sum += float((diff_sq / ref_sq).sqrt().mean().item())
                    support_blk_sum += float(n_u)
                    counted_rows += 1

    if not loss_terms:
        return zero, 0, {"mean_rel_l2": 0.0, "mean_support_blocks": 0.0}

    loss_sum = torch.stack(loss_terms).sum()
    return loss_sum, counted_rows, {
        "mean_rel_l2": rel_l2_sum / max(1, counted_rows),
        "mean_support_blocks": support_blk_sum / max(1, counted_rows),
    }
