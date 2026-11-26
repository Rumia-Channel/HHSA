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


def _extract_selected_positions(
    sel_mask: torch.BoolTensor,
    key_positions: torch.LongTensor,
    token_budget: int,
) -> torch.LongTensor:
    """Extract sorted-descending logical positions of selected keys padded to `token_budget`."""
    b, tq_c, tk = sel_mask.shape
    device = sel_mask.device
    if token_budget <= 0 or tk == 0:
        return torch.full((b, tq_c, max(0, token_budget)), -1, dtype=torch.long, device=device)

    k_top = min(token_budget, tk)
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
    return sel_positions


def _cap_tail_mask(
    tail_mask: torch.BoolTensor,
    key_positions: torch.LongTensor,
    budget: int,
) -> torch.BoolTensor:
    """Ensure tail_mask selects at most `budget` tokens (preferring most recent valid tail tokens)."""
    if budget <= 0:
        return torch.zeros_like(tail_mask)
    tk = key_positions.shape[1]
    k_cap = min(budget, tk)
    if k_cap == 0:
        return torch.zeros_like(tail_mask)
    tail_count = tail_mask.sum(dim=-1)
    if not (tail_count > budget).any():
        return tail_mask
    tail_scores = (
        key_positions[:, None, :]
        .to(torch.float32)
        .expand_as(tail_mask)
        .masked_fill(~tail_mask, float("-inf"))
    )
    top_vals, top_idx = torch.topk(tail_scores, k=k_cap, dim=-1)
    capped = torch.zeros_like(tail_mask)
    capped.scatter_(dim=-1, index=top_idx, src=torch.isfinite(top_vals))
    capped = capped & tail_mask
    return torch.where((tail_count > budget).unsqueeze(-1), capped, tail_mask)


@torch.no_grad()
def select_topk_blocks_from_scores(
    block_scores: torch.Tensor,
    block_positions: torch.LongTensor,
    block_eligible_mask: torch.BoolTensor,
    query_positions: torch.LongTensor,
    key_positions: torch.LongTensor,
    effective_mask: torch.BoolTensor,
    token_to_block: torch.LongTensor,
    token_budget: int,
    block_size: int,
    *,
    is_contiguous_blocks: bool = False,
    return_positions: bool = False,
) -> tuple[torch.BoolTensor, torch.BoolTensor, torch.LongTensor | None]:
    """Select top completed micro-blocks after deducting mandatory tail tokens from `token_budget`.

    Args:
        block_scores: `[B, Tq_c, N_blk]` FP32 block scores.
        block_positions: `[B, N_blk]` logical start positions (`b * r`, `-1` invalid).
        block_eligible_mask: `[B, Tq_c, N_blk]` completed causal blocks with valid tokens.
        query_positions: `[B, Tq_c]` query positions.
        key_positions: `[B, Tk]` key positions.
        effective_mask: `[B, Tq_c, Tk]` causal & padding valid mask.
        token_to_block: `[B, Tk]` mapping keys -> `0..N_blk-1` (`-1` if unmapped/tail).
        token_budget: total key token budget `K`.
        block_size: micro-block size `r >= 1`.

    Returns:
        `(sel_token_mask [B, Tq_c, Tk], sel_blocks_mask [B, Tq_c, N_blk], sel_positions_or_None)`.
    """
    if block_size == 1:
        sel_mask, sel_pos = select_topk_tokens_from_scores(
            block_scores, key_positions, effective_mask, token_budget, return_positions=return_positions
        )
        return sel_mask, sel_mask, sel_pos

    b, tq_c, tk = effective_mask.shape
    num_blks = block_eligible_mask.shape[-1]
    device = effective_mask.device

    if token_budget <= 0 or tk == 0:
        empty_tok = torch.zeros_like(effective_mask, dtype=torch.bool)
        empty_blk = torch.zeros_like(block_eligible_mask, dtype=torch.bool)
        if not return_positions:
            return empty_tok, empty_blk, None
        return (
            empty_tok,
            empty_blk,
            torch.full((b, tq_c, max(0, token_budget)), -1, dtype=torch.long, device=device),
        )

    num_valid = effective_mask.sum(dim=-1)
    q_blk = torch.div(query_positions, block_size, rounding_mode="floor")
    k_blk = torch.div(key_positions, block_size, rounding_mode="floor")

    tail_mask = effective_mask & (k_blk[:, None, :] == q_blk[:, :, None])
    tail_mask = _cap_tail_mask(tail_mask, key_positions, token_budget)
    tail_count = tail_mask.sum(dim=-1)

    comp_valid = effective_mask & (k_blk[:, None, :] < q_blk[:, :, None])
    n_blocks_q = (token_budget - tail_count).clamp_min(0) // block_size  # [B, Tq_c]
    max_n_blocks = int(n_blocks_q.max().item())

    dense_override = (num_valid <= token_budget).unsqueeze(-1)
    if max_n_blocks <= 0 or num_blks == 0 or not block_eligible_mask.any():
        sel_mask = torch.where(dense_override, effective_mask, tail_mask)
        sel_blocks = torch.where(
            dense_override, block_eligible_mask, torch.zeros_like(block_eligible_mask, dtype=torch.bool)
        )
        sel_pos = _extract_selected_positions(sel_mask, key_positions, token_budget) if return_positions else None
        return sel_mask, sel_blocks, sel_pos

    scores_fp32 = block_scores.detach().to(torch.float32)
    masked_blk_scores = scores_fp32.masked_fill(~block_eligible_mask, float("-inf"))
    k_blk_top = min(max_n_blocks, num_blks)

    top_vals, top_blks = torch.topk(masked_blk_scores, k=k_blk_top, dim=-1)
    row_k = n_blocks_q.clamp(min=0, max=k_blk_top)
    kth_slot = (row_k - 1).clamp_min(0).unsqueeze(-1)
    kth_val = torch.gather(top_vals, dim=-1, index=kth_slot)  # [B, Tq_c, 1]
    row_active = (row_k > 0) & torch.isfinite(kth_val.squeeze(-1))

    strictly_above = block_eligible_mask & row_active.unsqueeze(-1) & (masked_blk_scores > kth_val)
    at_kth = block_eligible_mask & row_active.unsqueeze(-1) & (masked_blk_scores == kth_val)
    n_above = strictly_above.sum(dim=-1)
    n_at = at_kth.sum(dim=-1)
    need = (row_k - n_above).clamp_min(0)
    has_cutoff_ties = (row_active & ((n_above + n_at) > row_k)).any()

    if bool(has_cutoff_ties.item()):
        bpos_fp32 = block_positions.clamp_min(0).to(torch.float32)[:, None, :].expand(b, tq_c, num_blks)
        tie_scores = bpos_fp32.masked_fill(~at_kth, float("-inf"))
        _, tie_idx = torch.topk(tie_scores, k=k_blk_top, dim=-1)
        ranks = torch.arange(k_blk_top, device=device, dtype=torch.long).view(1, 1, k_blk_top)
        tie_keep = (ranks < need.unsqueeze(-1)) & row_active.unsqueeze(-1)
        tie_mask = torch.zeros_like(block_eligible_mask, dtype=torch.bool)
        tie_mask.scatter_(dim=-1, index=tie_idx, src=tie_keep)
        tie_mask = tie_mask & at_kth
        selected_blocks = strictly_above | tie_mask
    else:
        ranks = torch.arange(k_blk_top, device=device, dtype=torch.long).view(1, 1, k_blk_top)
        take_blk = (ranks < row_k.unsqueeze(-1)) & torch.isfinite(top_vals)
        selected_blocks = torch.zeros_like(block_eligible_mask, dtype=torch.bool)
        selected_blocks.scatter_(dim=-1, index=top_blks, src=take_blk)
        selected_blocks = selected_blocks & block_eligible_mask

    if is_contiguous_blocks:
        comp_sel = (
            selected_blocks.unsqueeze(-1)
            .expand(b, tq_c, num_blks, block_size)
            .reshape(b, tq_c, num_blks * block_size)[:, :, :tk]
        )
        if num_blks * block_size < tk:
            pad_tail = torch.zeros((b, tq_c, tk - num_blks * block_size), dtype=torch.bool, device=device)
            comp_sel = torch.cat([comp_sel, pad_tail], dim=-1)
        comp_sel = comp_sel & comp_valid
    else:
        mapped = token_to_block[:, None, :] >= 0
        idx_exp = token_to_block.clamp_min(0)[:, None, :].expand(b, tq_c, tk)
        comp_sel = torch.gather(selected_blocks, dim=-1, index=idx_exp) & mapped & comp_valid

    sel_mask = torch.where(dense_override, effective_mask, tail_mask | comp_sel)
    selected_blocks_out = torch.where(dense_override, block_eligible_mask, selected_blocks)
    sel_pos = (
        _extract_selected_positions(sel_mask, key_positions, token_budget) if return_positions else None
    )
    return sel_mask, selected_blocks_out, sel_pos
