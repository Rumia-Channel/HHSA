"""Token-level causal Top-K selector using logical positions and XPU-safe operations."""

from __future__ import annotations

import torch


@torch.no_grad()
def select_topk_tokens_from_scores(
    scores: torch.Tensor,
    key_positions: torch.LongTensor,
    effective_mask: torch.BoolTensor,
    token_budget: int,
    return_positions: bool = False,
) -> tuple[torch.BoolTensor, torch.LongTensor | None]:
    """Select top-`token_budget` valid keys per query without calling XPU `sort`.

    Tie-breaking at the Top-K boundary prefers keys with larger logical `key_positions`
    independently of physical key order, floating-point scale, or sequence length.
    Queries with fewer than or equal to `token_budget` valid keys select all valid keys
    (exact Dense limit).
    """
    b, tq_c, tk = effective_mask.shape
    device = effective_mask.device

    if token_budget <= 0 or tk == 0:
        empty_mask = torch.zeros_like(effective_mask, dtype=torch.bool)
        if not return_positions:
            return empty_mask, None
        pos_width = max(0, token_budget)
        return empty_mask, torch.full((b, tq_c, pos_width), -1, dtype=torch.long, device=device)

    scores_fp32 = scores.detach().to(torch.float32)
    masked_scores = scores_fp32.masked_fill(~effective_mask, float("-inf"))
    k_top = min(token_budget, tk)

    num_valid = effective_mask.sum(dim=-1)  # [B, Tq_c]
    top_vals, top_idx = torch.topk(masked_scores, k=k_top, dim=-1)
    kth_val = top_vals[..., -1:]  # [B, Tq_c, 1]

    kth_finite = torch.isfinite(kth_val)
    strictly_above = effective_mask & kth_finite & (masked_scores > kth_val)
    at_kth = effective_mask & kth_finite & (masked_scores == kth_val)

    n_above = strictly_above.sum(dim=-1)
    n_at = at_kth.sum(dim=-1)
    need = (k_top - n_above).clamp_min(0)
    has_cutoff_ties = (kth_finite.squeeze(-1) & ((n_above + n_at) > k_top)).any()

    if bool(has_cutoff_ties.item()):
        # Break ties at kth_val strictly by larger logical key_positions (XPU-safe, no sort).
        pos_fp32 = key_positions.clamp_min(0).to(torch.float32)[:, None, :].expand(b, tq_c, tk)
        tie_scores = pos_fp32.masked_fill(~at_kth, float("-inf"))
        _, tie_idx = torch.topk(tie_scores, k=k_top, dim=-1)
        ranks = torch.arange(k_top, device=device, dtype=torch.long).view(1, 1, k_top)
        tie_keep = ranks < need.unsqueeze(-1)
        tie_mask = torch.zeros_like(effective_mask, dtype=torch.bool)
        tie_mask.scatter_(dim=-1, index=tie_idx, src=tie_keep)
        tie_mask = tie_mask & at_kth
        sel_mask = strictly_above | tie_mask
    else:
        sel_mask = torch.zeros_like(effective_mask, dtype=torch.bool)
        sel_mask.scatter_(dim=-1, index=top_idx, value=True)
        sel_mask = sel_mask & effective_mask

    # Exact Dense limit when num_valid <= token_budget (or kth_val was -inf).
    sel_mask = torch.where((num_valid <= token_budget).unsqueeze(-1), effective_mask, sel_mask)

    if not return_positions:
        return sel_mask, None

    k_pos_exp = key_positions[:, None, :].expand(b, tq_c, tk)
    sel_pos_scores = key_positions.clamp_min(0).to(torch.float32)[:, None, :].expand(b, tq_c, tk)
    sel_pos_scores = sel_pos_scores.masked_fill(~sel_mask, -1.0)
    _, pos_order = torch.topk(sel_pos_scores, k=k_top, dim=-1)
    valid_slots = torch.gather(sel_mask, dim=-1, index=pos_order)
    gathered_pos = torch.gather(k_pos_exp, dim=-1, index=pos_order)
    sel_positions = torch.where(
        valid_slots, gathered_pos, torch.full_like(gathered_pos, -1)
    )
    if k_top < token_budget:
        pad = torch.full(
            (b, tq_c, token_budget - k_top), -1, dtype=torch.long, device=device
        )
        sel_positions = torch.cat([sel_positions, pad], dim=-1)
    return sel_mask, sel_positions
