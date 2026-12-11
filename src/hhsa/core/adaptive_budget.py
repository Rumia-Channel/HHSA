"""Phase 8 / 8C: opt-in, strictly teacher-free adaptive and temporal block budgets.

This module implements the three independent mechanisms registered as Candidates F, G and I
in ``docs/hhsa_optimization_roadmap.md``:

* Candidate F -- per-query Adaptive Top-K (``compute_adaptive_topk_blocks``).
* Candidate G -- per-query Adaptive leader Candidate pool (``compute_adaptive_pool_blocks``).
* Candidate I -- Decode temporal candidate reuse (``TemporalDecodePoolCache``).

Every mechanism is a *pure inference-time* rule. Nothing here reads teacher attention,
Oracle probabilities, labels or future tokens: the only inputs are the causal Indexer block
scores, the causal block eligibility mask, logical query/key positions (used solely to
deduct the observed causal tail and to enforce causality) and the current query hidden
state (used only for a cosine drift check in Candidate I). All helpers are
``torch.no_grad`` and keep the fixed ``r=4`` micro-block granularity, mandatory sink blocks
and the existing Dense-limit rule.

Defaults are inert: with ``adaptive_topk_enabled=False``,
``adaptive_pool_enabled=False`` and ``temporal_decode_reuse_interval=1`` none of these
functions is called by :class:`hhsa.core.phase5_reuse.Phase5ReuseBackend`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hhsa.core.selector import _cap_tail_mask, _extract_selected_positions

__all__ = [
    "AdaptiveTopKResult",
    "AdaptivePoolResult",
    "TemporalPoolState",
    "TemporalStepDecision",
    "TemporalDecodePoolCache",
    "compute_adaptive_topk_blocks",
    "compute_adaptive_pool_blocks",
    "select_blocks_with_budget",
    "positive_concentration",
    "interpolate_adaptive_budget",
]


# --------------------------------------------------------------------------------------
# Small shared helpers
# --------------------------------------------------------------------------------------


def _as_int_tensor(value: int | torch.Tensor, like: torch.Tensor) -> torch.LongTensor:
    target_shape = like.shape[:-1]
    if isinstance(value, torch.Tensor):
        out = value.to(device=like.device, dtype=torch.long)
        if out.ndim == 0:
            return torch.full(target_shape, int(out.item()), dtype=torch.long, device=like.device)
        return out
    return torch.full(target_shape, int(value), dtype=torch.long, device=like.device)


def positive_concentration(
    block_scores: torch.Tensor,
    block_eligible_mask: torch.BoolTensor,
    top_blocks: int,
    *,
    fallback: float = 0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-query concentration of the top-``top_blocks`` positive scores.

    ``conc = sum(top_B positive eligible scores) / clamp_min(sum(all positive eligible
    scores), eps)``. ReLU-negative scores contribute nothing. When a query has no positive
    eligible score at all (``sum <= eps``) the neutral fallback ``0.5`` is returned, which
    keeps the base budget instead of biasing the mechanism on unreachable/flat rows.
    """
    if block_scores.ndim != 3:
        raise ValueError(f"block_scores must be [B, Tq, N_blk], got {tuple(block_scores.shape)}")
    if block_eligible_mask.shape != block_scores.shape:
        raise ValueError(
            "block_eligible_mask shape must match block_scores, got "
            f"{tuple(block_eligible_mask.shape)} vs {tuple(block_scores.shape)}"
        )
    scores = block_scores.detach().to(torch.float32)
    eligible = block_eligible_mask.to(torch.bool)
    positive = torch.where(eligible, scores.clamp_min(0.0), torch.zeros_like(scores))
    sum_all = positive.sum(dim=-1)
    n_blk = int(positive.shape[-1])
    k = min(max(0, int(top_blocks)), n_blk)
    if k <= 0:
        top_sum = torch.zeros_like(sum_all)
    else:
        top_sum = torch.topk(positive, k=k, dim=-1, sorted=False).values.sum(dim=-1)
    has_mass = sum_all > float(eps)
    safe = torch.where(has_mass, sum_all, torch.ones_like(sum_all))
    conc = top_sum / safe
    return torch.where(has_mass, conc, torch.full_like(conc, float(fallback)))


def interpolate_adaptive_budget(
    concentration: torch.Tensor,
    base_budget: int | float,
    min_budget: int | float,
    max_budget: int | float,
    *,
    high_thresh: float,
    low_thresh: float,
) -> torch.Tensor:
    """Map concentration to a budget in ``[min_budget, max_budget]``.

    ``conc >= high_thresh`` linearly shrinks from ``base_budget`` towards ``min_budget``
    (``conc == 1`` reaches the minimum); ``conc <= low_thresh`` linearly expands from
    ``base_budget`` towards ``max_budget`` (``conc == 0`` reaches the maximum); the neutral
    band in between keeps ``base_budget``. The thresholds themselves map to the base
    budget, so the mechanism never discontinuously jumps at a threshold.
    """
    if not (0.0 <= low_thresh < high_thresh <= 1.0):
        raise ValueError(
            "expected 0 <= low_thresh < high_thresh <= 1, got "
            f"low_thresh={low_thresh}, high_thresh={high_thresh}"
        )
    conc = concentration.detach().to(torch.float32)
    base = float(base_budget)
    lo = float(min_budget)
    hi = float(max_budget)
    if lo > base or hi < base:
        raise ValueError(
            f"budget bounds must bracket the base budget, got min={lo}, base={base}, max={hi}"
        )
    high_span = max(1.0 - float(high_thresh), 1e-12)
    low_span = max(float(low_thresh), 1e-12)
    high_t = ((conc - float(high_thresh)) / high_span).clamp(0.0, 1.0)
    low_t = ((float(low_thresh) - conc) / low_span).clamp(0.0, 1.0)
    shrink = base - (base - lo) * high_t
    grow = base + (hi - base) * low_t
    return torch.where(conc >= float(high_thresh), shrink, torch.where(conc <= float(low_thresh), grow, torch.full_like(conc, base)))


def _tail_count(
    query_positions: torch.LongTensor | None,
    *,
    block_size: int,
    shape: torch.Size,
    device: torch.device,
    token_budget: torch.LongTensor | None = None,
) -> torch.LongTensor:
    """Observed causal-tail length per query (``q_pos - q_blk*r + 1``)."""
    r = max(1, int(block_size))
    if query_positions is None:
        return torch.zeros(shape, dtype=torch.long, device=device)
    q = query_positions.to(device=device, dtype=torch.long).clamp_min(0)
    q_blk = torch.div(q, r, rounding_mode="floor")
    tail = q - q_blk * r + 1
    if token_budget is not None:
        tail = torch.minimum(tail, token_budget.to(device=device, dtype=torch.long).clamp_min(0))
    return tail


def _sink_block_mask(
    block_eligible_mask: torch.BoolTensor,
    *,
    block_size: int,
    mandatory_sink_blocks: int,
    block_positions: torch.LongTensor | None,
) -> torch.BoolTensor:
    """Earliest ``mandatory_sink_blocks`` eligible causal blocks per query."""
    s = int(mandatory_sink_blocks)
    if s <= 0 or block_eligible_mask.shape[-1] == 0:
        return torch.zeros_like(block_eligible_mask, dtype=torch.bool)
    if block_positions is not None:
        r = max(1, int(block_size))
        bpos = block_positions.to(device=block_eligible_mask.device, dtype=torch.long)
        bpos_exp = bpos[:, None, :].expand_as(block_eligible_mask)
        sentinel = 1 << 60
        min_bpos = torch.where(
            block_eligible_mask,
            bpos_exp.clamp_min(0),
            torch.full_like(bpos_exp, sentinel),
        ).amin(dim=-1, keepdim=True)
        return (
            block_eligible_mask
            & (bpos_exp >= min_bpos)
            & (bpos_exp < (min_bpos + s * r))
        )
    cumulative = block_eligible_mask.to(torch.long).cumsum(dim=-1)
    return block_eligible_mask & (cumulative <= s)


@torch.no_grad()
def _select_top_blocks_masked(
    block_scores: torch.Tensor,
    block_eligible_mask: torch.BoolTensor,
    remaining: torch.LongTensor,
    *,
    block_positions: torch.LongTensor | None,
) -> torch.BoolTensor:
    """Masked Top-K without sink handling, with deterministic cutoff tie-breaking.

    Tie-breaking matches :mod:`hhsa.core.selector`: at the exact cutoff value, blocks with
    larger logical start positions win. When positions are unavailable, the physical block
    order (larger index first) is used as the deterministic tie-break.
    """
    b, tq, n_blk = block_scores.shape
    device = block_scores.device
    selected = torch.zeros_like(block_eligible_mask, dtype=torch.bool)
    if n_blk == 0:
        return selected
    remaining = remaining.clamp(min=0, max=n_blk)
    k_max = int(remaining.max().item()) if remaining.numel() else 0
    if k_max <= 0:
        return selected

    scores_fp32 = block_scores.detach().to(torch.float32)
    masked = scores_fp32.masked_fill(~block_eligible_mask, float("-inf"))
    top_vals, top_idx = torch.topk(masked, k=min(k_max, n_blk), dim=-1)
    kth_slot = (remaining - 1).clamp_min(0).unsqueeze(-1)
    kth_val = torch.gather(top_vals, dim=-1, index=kth_slot)
    row_active = (remaining > 0) & torch.isfinite(kth_val.squeeze(-1))

    strictly_above = (
        block_eligible_mask & row_active.unsqueeze(-1) & (masked > kth_val)
    )
    at_kth = block_eligible_mask & row_active.unsqueeze(-1) & (masked == kth_val)
    n_above = strictly_above.sum(dim=-1)
    n_at = at_kth.sum(dim=-1)
    need = (remaining - n_above).clamp_min(0)
    has_ties = bool((row_active & ((n_above + n_at) > remaining)).any().item())
    if has_ties:
        if block_positions is not None:
            tie_base = block_positions.to(device=device, dtype=torch.float32)
            tie_base = tie_base[:, None, :].expand(b, tq, n_blk)
        else:
            tie_base = torch.arange(n_blk, device=device, dtype=torch.float32)
            tie_base = tie_base.view(1, 1, n_blk).expand(b, tq, n_blk)
        tie_scores = tie_base.masked_fill(~at_kth, float("-inf"))
        _, tie_idx = torch.topk(tie_scores, k=min(k_max, n_blk), dim=-1)
        ranks = torch.arange(min(k_max, n_blk), device=device, dtype=torch.long).view(1, 1, -1)
        tie_keep = (ranks < need.unsqueeze(-1)) & row_active.unsqueeze(-1)
        selected.scatter_(dim=-1, index=tie_idx, src=tie_keep)
        selected = selected & at_kth
        selected = selected | strictly_above
    else:
        ranks = torch.arange(min(k_max, n_blk), device=device, dtype=torch.long).view(1, 1, -1)
        take = (ranks < remaining.unsqueeze(-1)) & torch.isfinite(top_vals)
        selected.scatter_(dim=-1, index=top_idx, src=take)
        selected = selected & block_eligible_mask
    return selected


@torch.no_grad()
def select_blocks_with_budget(
    block_scores: torch.Tensor,
    block_eligible_mask: torch.BoolTensor,
    block_budget: int | torch.Tensor,
    *,
    block_size: int = 4,
    block_positions: torch.LongTensor | None = None,
    mandatory_sink_blocks: int = 0,
) -> tuple[torch.BoolTensor, torch.LongTensor]:
    """Select an exact per-query number of completed blocks, always keeping the sinks.

    ``block_budget`` may be a scalar or a ``[B, Tq]`` tensor. Mandatory sink blocks are
    selected *in addition to* the score-ranked budget share but are counted inside it, so
    the returned block count is ``min(block_budget, eligible_count)`` (or the sink count if
    that alone exceeds the budget).
    """
    if block_scores.ndim != 3:
        raise ValueError(f"block_scores must be [B, Tq, N_blk], got {tuple(block_scores.shape)}")
    eligible = block_eligible_mask.to(torch.bool)
    if eligible.shape != block_scores.shape:
        raise ValueError("block_eligible_mask must have the same shape as block_scores")
    r = max(1, int(block_size))
    budget = _as_int_tensor(block_budget, eligible)
    if budget.ndim == 2:
        budget = budget.unsqueeze(-1)
    if budget.shape != (eligible.shape[0], eligible.shape[1], 1):
        raise ValueError(
            f"block_budget must be scalar or [B, Tq] matching {tuple(eligible.shape[:2])}, "
            f"got {tuple(budget.shape)}"
        )
    budget = budget.squeeze(-1)

    eligible_count = eligible.sum(dim=-1)
    sink_mask = _sink_block_mask(
        eligible,
        block_size=r,
        mandatory_sink_blocks=mandatory_sink_blocks,
        block_positions=block_positions,
    )
    sink_count = sink_mask.sum(dim=-1)
    target = budget.clamp(min=0)
    # Preserve mandatory sinks even when the numeric budget is smaller than the sink span.
    target = torch.maximum(target, sink_count)
    target = torch.minimum(target, eligible_count)
    remaining = (target - sink_count).clamp_min(0)

    non_sink_eligible = eligible & ~sink_mask
    non_sink_scores = block_scores.detach().to(torch.float32).masked_fill(
        ~non_sink_eligible, float("-inf")
    )
    chosen = _select_top_blocks_masked(
        non_sink_scores,
        non_sink_eligible,
        remaining,
        block_positions=block_positions,
    )
    selected = sink_mask | chosen
    return selected, selected.sum(dim=-1).to(torch.long)


@torch.no_grad()
def _cap_tail_per_row(
    tail_mask: torch.BoolTensor,
    key_positions: torch.LongTensor,
    tail_budget: torch.LongTensor,
) -> torch.BoolTensor:
    """``_cap_tail_mask`` with a per-query budget (looped over the few distinct values)."""
    if tail_mask.shape[0] == 0 or tail_mask.shape[1] == 0:
        return tail_mask
    out = tail_mask.clone()
    unique = torch.unique(tail_budget.to(device=tail_mask.device, dtype=torch.long))
    for value in unique.tolist():
        rows = (tail_budget.to(device=tail_mask.device) == int(value))
        if not bool(rows.any().item()):
            continue
        capped = _cap_tail_mask(tail_mask, key_positions, max(0, int(value)))
        out = torch.where(rows.unsqueeze(-1), capped, out)
    return out

@torch.no_grad()
def _observed_tail_count(
    query_positions: torch.LongTensor | None,
    key_positions: torch.LongTensor | None,
    effective_mask: torch.BoolTensor | None,
    *,
    block_size: int,
    shape: torch.Size,
    device: torch.device,
    token_budget: torch.LongTensor,
) -> torch.LongTensor:
    """Valid causal tokens observed in the current incomplete block.

    When the token-level causal mask is available, mirror the fixed selector exactly and
    count only valid same-document tokens. The position-only fallback is used by pure
    block-level callers that do not have token context; it remains exact for contiguous
    all-valid sequences.
    """
    r = max(1, int(block_size))
    if r == 1:
        return torch.zeros(shape, dtype=torch.long, device=device)
    if query_positions is not None and key_positions is not None and effective_mask is not None:
        q_blk = torch.div(query_positions, r, rounding_mode="floor")
        k_blk = torch.div(key_positions, r, rounding_mode="floor")
        tail_mask = effective_mask & (k_blk[:, None, :] == q_blk[:, :, None])
        tail_mask = _cap_tail_per_row(tail_mask, key_positions, token_budget)
        return tail_mask.sum(dim=-1).to(torch.long)
    return _tail_count(
        query_positions,
        block_size=r,
        shape=shape,
        device=device,
        token_budget=token_budget,
    )


@torch.no_grad()
def _expand_blocks_to_token_mask(
    selected_blocks: torch.BoolTensor,
    *,
    key_positions: torch.LongTensor,
    block_size: int,
    is_contiguous_blocks: bool,
    token_to_block: torch.LongTensor | None,
) -> torch.BoolTensor:
    """Expand ``[B, Tq, N_blk]`` selected blocks to a ``[B, Tq, Tk]`` token mask."""
    b, tq, num_blks = selected_blocks.shape
    block_size = max(1, int(block_size))
    tk = int(key_positions.shape[-1])
    if num_blks == 0 or tk == 0:
        return torch.zeros((b, tq, tk), dtype=torch.bool, device=selected_blocks.device)
    if block_size == 1:
        return selected_blocks
    if is_contiguous_blocks:
        out = (
            selected_blocks.unsqueeze(-1)
            .expand(b, tq, num_blks, block_size)
            .reshape(b, tq, num_blks * block_size)[:, :, :tk]
        )
        if num_blks * block_size < tk:
            pad = torch.zeros(
                (b, tq, tk - num_blks * block_size),
                dtype=torch.bool,
                device=selected_blocks.device,
            )
            out = torch.cat([out, pad], dim=-1)
        return out
    if token_to_block is None:
        raise ValueError("token_to_block is required for non-contiguous blocks")
    if token_to_block.ndim == 1:
        token_to_block = token_to_block.unsqueeze(0).expand(b, -1)
    mapped = token_to_block[:, None, :] >= 0
    idx_exp = token_to_block.clamp_min(0)[:, None, :].expand(b, tq, tk)
    return torch.gather(selected_blocks, dim=-1, index=idx_exp) & mapped


@torch.no_grad()
def _expand_adaptive_token_mask(
    selected_blocks: torch.BoolTensor,
    block_eligible_mask: torch.BoolTensor,
    query_positions: torch.LongTensor,
    key_positions: torch.LongTensor,
    effective_mask: torch.BoolTensor,
    token_to_block: torch.LongTensor | None,
    *,
    token_budget: torch.LongTensor,
    tail_count: torch.LongTensor,
    dense_override: torch.BoolTensor,
    block_size: int,
    is_contiguous_blocks: bool,
) -> torch.BoolTensor:
    """Causal token mask for variable per-query block budgets."""
    r = max(1, int(block_size))
    if r == 1:
        selected = selected_blocks & effective_mask
        return torch.where(dense_override.unsqueeze(-1), effective_mask, selected)
    q_blk = torch.div(query_positions, r, rounding_mode="floor")
    k_blk = torch.div(key_positions, r, rounding_mode="floor")
    tail_mask = effective_mask & (k_blk[:, None, :] == q_blk[:, :, None])
    tail_mask = _cap_tail_per_row(tail_mask, key_positions, tail_count)
    comp_valid = effective_mask & (k_blk[:, None, :] < q_blk[:, :, None])
    comp_sel = (
        _expand_blocks_to_token_mask(
            selected_blocks,
            key_positions=key_positions,
            block_size=r,
            is_contiguous_blocks=is_contiguous_blocks,
            token_to_block=token_to_block,
        )
        & comp_valid
    )
    return torch.where(dense_override.unsqueeze(-1), effective_mask, tail_mask | comp_sel)


# --------------------------------------------------------------------------------------
# Candidate F -- Adaptive Top-K
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AdaptiveTopKResult:
    """Result of Candidate F for one query chunk.

    Attributes:
        selected_blocks: ``[B, Tq, N_blk]`` boolean selected completed blocks.
        token_budget: ``[B, Tq]`` snapped per-query ``K_q`` (multiple of ``r``, in
            ``[min_token_budget, max_token_budget]``).
        block_budget: ``[B, Tq]`` number of selected completed blocks.
        concentration: ``[B, Tq]`` top-``B_base`` positive score concentration in ``[0, 1]``.
        dense_override: ``[B, Tq]`` rows whose ``num_valid <= K_q`` (legacy Dense limit).
        tail_count: ``[B, Tq]`` observed causal tail tokens deducted from ``K_q``.
        sel_mask: optional ``[B, Tq, Tk]`` causal token mask (when token context was given).
        sel_positions: optional ``[B, Tq, K_width]`` sorted logical positions (``-1`` pad).
    """

    selected_blocks: torch.BoolTensor
    token_budget: torch.LongTensor
    block_budget: torch.LongTensor
    concentration: torch.Tensor
    dense_override: torch.BoolTensor
    tail_count: torch.LongTensor
    effective_k: torch.LongTensor
    sel_mask: torch.BoolTensor | None = None
    sel_positions: torch.LongTensor | None = None

    @property
    def n_blocks_q(self) -> torch.LongTensor:
        return self.block_budget

    @property
    def sel_blocks(self) -> torch.BoolTensor:
        return self.selected_blocks

    def __iter__(self):
        # Drop-in compatible with the existing `(sel_mask, sel_blocks, sel_pos)` selector.
        yield self.sel_mask
        yield self.selected_blocks
        yield self.sel_positions


@torch.no_grad()
def compute_adaptive_topk_blocks(
    block_scores: torch.Tensor,
    block_eligible_mask: torch.BoolTensor,
    *,
    block_size: int = 4,
    token_budget: int = 512,
    min_token_budget: int | None = None,
    max_token_budget: int | None = None,
    high_thresh: float = 0.65,
    low_thresh: float = 0.30,
    base_top_blocks: int | None = None,
    mandatory_sink_blocks: int = 1,
    query_positions: torch.LongTensor | None = None,
    key_positions: torch.LongTensor | None = None,
    effective_mask: torch.BoolTensor | None = None,
    num_valid: torch.LongTensor | None = None,
    block_positions: torch.LongTensor | None = None,
    token_to_block: torch.LongTensor | None = None,
    is_contiguous_blocks: bool = False,
    return_positions: bool = False,
    positions_width: int | None = None,
) -> AdaptiveTopKResult:
    """Teacher-free Candidate F: choose a per-query Top-K token budget ``K_q``.

    ``conc`` is the positive-score concentration in the ``B_base`` best completed blocks.
    Peaked rows (``conc >= high_thresh``) shrink ``K_q`` towards ``min_token_budget``;
    diffuse rows (``conc <= low_thresh``) expand it towards ``max_token_budget``. The
    budget is snapped to the ``r`` micro-block grid after deducting the observed causal
    tail, the mandatory sink blocks are always kept, and rows with
    ``num_valid <= K_q`` keep the exact legacy Dense limit.

    Only causal Indexer scores / masks and logical positions are inspected; no teacher
    distribution or future token is ever read.
    """
    if block_scores.ndim != 3:
        raise ValueError(
            f"block_scores must be [B, Tq, N_blk], got {tuple(block_scores.shape)}"
        )
    eligible = block_eligible_mask.to(torch.bool)
    if eligible.shape != block_scores.shape:
        raise ValueError("block_eligible_mask must match block_scores shape")
    r = max(1, int(block_size))
    base_k = max(0, int(token_budget))
    if base_k <= 0:
        b, tq, n_blk = block_scores.shape
        empty_blocks = torch.zeros_like(eligible)
        zero = torch.zeros((b, tq), dtype=torch.long, device=block_scores.device)
        return AdaptiveTopKResult(
            selected_blocks=empty_blocks,
            token_budget=zero,
            block_budget=zero,
            concentration=torch.full(
                (b, tq), 0.5, dtype=torch.float32, device=block_scores.device
            ),
            dense_override=torch.zeros((b, tq), dtype=torch.bool, device=block_scores.device),
            tail_count=zero,
            effective_k=zero,
        )
    lo_k = int(min_token_budget) if min_token_budget is not None else max(r, base_k // 2)
    hi_k = int(max_token_budget) if max_token_budget is not None else max(base_k, base_k * 2)
    lo_k = max(r, min(lo_k, base_k))
    hi_k = max(base_k, hi_k)
    if hi_k < lo_k:
        raise ValueError(f"max_token_budget ({hi_k}) must be >= min_token_budget ({lo_k})")

    base_blocks = (
        int(base_top_blocks)
        if base_top_blocks is not None
        else max(1, (base_k // r) // 2)
    )
    concentration = positive_concentration(block_scores, eligible, base_blocks)
    target = interpolate_adaptive_budget(
        concentration,
        base_k,
        lo_k,
        hi_k,
        high_thresh=float(high_thresh),
        low_thresh=float(low_thresh),
    )
    # Snap to the micro-block token grid while respecting the pre-registered bounds.
    lo_grid = ((lo_k + r - 1) // r) * r
    hi_grid = (hi_k // r) * r
    if hi_grid < lo_grid:
        raise ValueError(
            f"token budget bounds [{lo_k}, {hi_k}] do not admit a multiple of r={r}"
        )
    snapped = torch.round(target / float(r)).to(torch.long) * r
    k_q = snapped.clamp(min=lo_grid, max=hi_grid)

    b, tq, _n_blk = block_scores.shape
    device = block_scores.device
    effective_mask_local = effective_mask
    if effective_mask_local is not None and effective_mask_local.shape[0] != b:
        raise ValueError("effective_mask batch does not match block_scores")
    if num_valid is None and effective_mask_local is not None:
        num_valid = effective_mask_local.sum(dim=-1).to(torch.long)
    if num_valid is not None:
        num_valid = num_valid.to(device=device, dtype=torch.long)
        dense_override = num_valid <= k_q
    else:
        dense_override = torch.zeros((b, tq), dtype=torch.bool, device=device)

    raw_tail = _observed_tail_count(
        query_positions,
        key_positions,
        effective_mask_local,
        block_size=r,
        shape=(b, tq),
        device=device,
        token_budget=k_q,
    )
    tail = torch.minimum(raw_tail, k_q)
    n_blocks = torch.div((k_q - tail).clamp_min(0), r, rounding_mode="floor")
    eligible_count = eligible.sum(dim=-1).to(torch.long)
    n_blocks = torch.minimum(n_blocks, eligible_count)
    if int(mandatory_sink_blocks) > 0:
        n_blocks = torch.maximum(
            n_blocks, torch.minimum(torch.full_like(n_blocks, int(mandatory_sink_blocks)), eligible_count)
        )

    selected, block_budget = select_blocks_with_budget(
        block_scores,
        eligible,
        n_blocks,
        block_size=r,
        block_positions=block_positions,
        mandatory_sink_blocks=int(mandatory_sink_blocks),
    )
    selected = torch.where(dense_override.unsqueeze(-1), eligible, selected)
    block_budget = torch.where(dense_override, eligible_count, block_budget)
    effective_k = tail + block_budget * r
    effective_k = torch.where(dense_override, num_valid if num_valid is not None else effective_k, effective_k)

    sel_mask: torch.BoolTensor | None = None
    sel_positions: torch.LongTensor | None = None
    if (
        effective_mask_local is not None
        and query_positions is not None
        and key_positions is not None
        and (r == 1 or token_to_block is not None or is_contiguous_blocks)
    ):
        assert effective_mask_local is not None
        assert query_positions is not None
        assert key_positions is not None
        sel_mask = _expand_adaptive_token_mask(
            selected,
            eligible,
            query_positions,
            key_positions,
            effective_mask_local,
            token_to_block,
            token_budget=k_q,
            tail_count=tail,
            dense_override=dense_override,
            block_size=r,
            is_contiguous_blocks=bool(is_contiguous_blocks),
        )
        if return_positions:
            width = (
                int(positions_width)
                if positions_width is not None
                else int(k_q.max().item()) if k_q.numel() else 0
            )
            sel_positions = _extract_selected_positions(
                sel_mask, key_positions, max(0, width)
            )

    return AdaptiveTopKResult(
        selected_blocks=selected,
        token_budget=k_q,
        block_budget=block_budget,
        concentration=concentration,
        dense_override=dense_override,
        tail_count=tail,
        effective_k=effective_k,
        sel_mask=sel_mask,
        sel_positions=sel_positions,
    )


# --------------------------------------------------------------------------------------
# Candidate G -- Adaptive leader candidate pool
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AdaptivePoolResult:
    """Result of Candidate G for one leader query chunk.

    The final Top-K token budget is untouched; only the leader candidate pool ``C_q`` is
    adapted. ``candidate_budget`` is the snapped per-query ``C_q`` (multiple of ``r``,
    ``>= token_budget`` and inside ``[min_candidate_budget, max_candidate_budget]``).
    """

    selected_blocks: torch.BoolTensor
    candidate_budget: torch.LongTensor
    block_budget: torch.LongTensor
    concentration: torch.Tensor
    concentration_base: torch.Tensor
    dense_override: torch.BoolTensor
    tail_count: torch.LongTensor

    @property
    def effective_c(self) -> torch.LongTensor:
        return self.candidate_budget

    @property
    def sel_blocks(self) -> torch.BoolTensor:
        return self.selected_blocks

    def __iter__(self):
        yield self.selected_blocks
        yield self.candidate_budget
        yield self.block_budget


@torch.no_grad()
def compute_adaptive_pool_blocks(
    block_scores: torch.Tensor,
    block_eligible_mask: torch.BoolTensor,
    *,
    block_size: int = 4,
    token_budget: int = 512,
    candidate_budget: int = 2048,
    min_candidate_budget: int | None = None,
    max_candidate_budget: int | None = None,
    high_thresh: float = 0.65,
    low_thresh: float = 0.30,
    base_candidate_blocks: int | None = None,
    mandatory_sink_blocks: int = 1,
    query_positions: torch.LongTensor | None = None,
    key_positions: torch.LongTensor | None = None,
    effective_mask: torch.BoolTensor | None = None,
    num_valid: torch.LongTensor | None = None,
    block_positions: torch.LongTensor | None = None,
) -> AdaptivePoolResult:
    """Teacher-free Candidate G: choose a per-query leader candidate pool ``C_q``.

    The confidence signal is the concentration of the ``C_min / r`` best blocks relative
    to the total positive causal score mass, exposed together with the wider
    ``C_base / r`` concentration. A peaked leader query can keep the smallest pool; a
    diffuse one expands towards ``max_candidate_budget``. The final ``token_budget`` is
    never changed -- only how many completed blocks reach the follower rerankers.
    """
    if block_scores.ndim != 3:
        raise ValueError(
            f"block_scores must be [B, Tq, N_blk], got {tuple(block_scores.shape)}"
        )
    eligible = block_eligible_mask.to(torch.bool)
    if eligible.shape != block_scores.shape:
        raise ValueError("block_eligible_mask must match block_scores shape")
    r = max(1, int(block_size))
    base_c = max(0, int(candidate_budget))
    k_token = max(0, int(token_budget))
    if base_c <= 0:
        b, tq, _ = block_scores.shape
        empty = torch.zeros_like(eligible)
        zero = torch.zeros((b, tq), dtype=torch.long, device=block_scores.device)
        conc = torch.full((b, tq), 0.5, dtype=torch.float32, device=block_scores.device)
        return AdaptivePoolResult(
            selected_blocks=empty,
            candidate_budget=zero,
            block_budget=zero,
            concentration=conc,
            concentration_base=conc,
            dense_override=torch.zeros((b, tq), dtype=torch.bool, device=block_scores.device),
            tail_count=zero,
        )
    lo_c = (
        int(min_candidate_budget)
        if min_candidate_budget is not None
        else max(k_token, base_c // 2)
    )
    hi_c = (
        int(max_candidate_budget)
        if max_candidate_budget is not None
        else max(base_c, base_c * 2)
    )
    lo_c = max(k_token, min(lo_c, base_c))
    hi_c = max(base_c, hi_c)
    if hi_c < lo_c:
        raise ValueError(f"max_candidate_budget ({hi_c}) must be >= min_candidate_budget ({lo_c})")

    min_blocks = max(1, (lo_c // r))
    base_blocks = (
        int(base_candidate_blocks)
        if base_candidate_blocks is not None
        else max(min_blocks, (base_c // r))
    )
    concentration = positive_concentration(block_scores, eligible, min_blocks)
    concentration_base = positive_concentration(block_scores, eligible, base_blocks)
    target = interpolate_adaptive_budget(
        concentration,
        base_c,
        lo_c,
        hi_c,
        high_thresh=float(high_thresh),
        low_thresh=float(low_thresh),
    )
    snapped = torch.round(target / float(r)).to(torch.long) * r
    lo_grid_c = ((lo_c + r - 1) // r) * r
    hi_grid_c = (hi_c // r) * r
    if hi_grid_c < lo_grid_c:
        raise ValueError(
            f"candidate budget bounds [{lo_c}, {hi_c}] do not admit a multiple of r={r}"
        )
    c_q = snapped.clamp(min=lo_grid_c, max=hi_grid_c)
    # Keep the pool on the r-grid while never falling below the fixed final Top-K budget.
    min_grid_c = ((k_token + r - 1) // r) * r
    c_q = torch.maximum(c_q, torch.full_like(c_q, min_grid_c)).clamp(max=hi_grid_c)

    b, tq, _n_blk = block_scores.shape
    device = block_scores.device
    if num_valid is None and effective_mask is not None:
        num_valid = effective_mask.sum(dim=-1).to(torch.long)
    if num_valid is not None:
        num_valid = num_valid.to(device=device, dtype=torch.long)
        dense_override = num_valid <= c_q
    else:
        dense_override = torch.zeros((b, tq), dtype=torch.bool, device=device)

    raw_tail = _observed_tail_count(
        query_positions,
        key_positions,
        effective_mask,
        block_size=r,
        shape=(b, tq),
        device=device,
        token_budget=c_q,
    )
    tail = torch.minimum(raw_tail, c_q)
    n_pool = torch.div((c_q - tail).clamp_min(0), r, rounding_mode="floor")
    eligible_count = eligible.sum(dim=-1).to(torch.long)
    n_pool = torch.minimum(n_pool, eligible_count)
    # A candidate pool can never be smaller than the final Top-K allowance.
    n_final = torch.div((torch.full_like(c_q, k_token) - tail).clamp_min(0), r, rounding_mode="floor")
    n_pool = torch.maximum(n_pool, torch.minimum(n_final, eligible_count))
    if int(mandatory_sink_blocks) > 0:
        n_pool = torch.maximum(
            n_pool, torch.minimum(torch.full_like(n_pool, int(mandatory_sink_blocks)), eligible_count)
        )

    selected, block_budget = select_blocks_with_budget(
        block_scores,
        eligible,
        n_pool,
        block_size=r,
        block_positions=block_positions,
        mandatory_sink_blocks=int(mandatory_sink_blocks),
    )
    selected = torch.where(dense_override.unsqueeze(-1), eligible, selected)
    block_budget = torch.where(dense_override, eligible_count, block_budget)

    return AdaptivePoolResult(
        selected_blocks=selected,
        candidate_budget=c_q,
        block_budget=block_budget,
        concentration=concentration,
        concentration_base=concentration_base,
        dense_override=dense_override,
        tail_count=tail,
    )


# --------------------------------------------------------------------------------------
# Candidate I -- Decode temporal candidate reuse
# --------------------------------------------------------------------------------------


@dataclass
class TemporalPoolState:
    """Per-``(request_id, layer_idx)`` temporal state for Candidate I."""

    request_id: str
    layer_idx: int
    ref_query_position: int
    ref_block: int
    ref_hidden: torch.Tensor | None
    pool_block_ids: torch.LongTensor
    reuse_count: int = 0
    refresh_count: int = 0

    @property
    def cached_pool_size(self) -> int:
        return int(self.pool_block_ids.numel())


@dataclass(frozen=True)
class TemporalStepDecision:
    """Whether the current Decode step must run a full leader block search."""

    refresh: bool
    step: int
    reason: str
    cached_blocks: int = 0


class TemporalDecodePoolCache:
    """Candidate I: Decode-only temporal candidate-pool reuse across ``tau`` steps.

    State is strictly isolated by ``(request_id, layer_idx)``. Only single-token Decode
    (``Tq == 1``) is supported; the caller must never feed a Prefill chunk here. Every
    ``tau = interval`` steps the leader re-runs the full block search. Between refreshes
    the cached pool is unioned with all blocks that became complete since the refresh
    (``[ref_q_blk .. cur_q_blk - 1]``) plus the mandatory sink blocks
    (``< cur_q_blk``), and Top-K is reranked inside that causal union. A unit-normalized
    query-hidden cosine drift above ``drift_threshold`` forces an early refresh.

    The cache is teacher-free: it stores only integer block ids and the reference query
    hidden state, never teacher attention or future tokens.
    """

    def __init__(
        self,
        interval: int = 1,
        drift_threshold: float = 0.05,
        *,
        block_size: int = 4,
        max_entries: int = 4096,
    ) -> None:
        if int(interval) < 1:
            raise ValueError(f"interval must be >= 1, got {interval}")
        if float(drift_threshold) < 0.0:
            raise ValueError(f"drift_threshold must be >= 0, got {drift_threshold}")
        if int(block_size) < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        self.interval = int(interval)
        self.drift_threshold = float(drift_threshold)
        self.block_size = int(block_size)
        self.max_entries = int(max_entries)
        self._state: dict[tuple[str, int], TemporalPoolState] = {}
        self.total_refreshes = 0
        self.total_reuses = 0

    # -- introspection -----------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        """Candidate I is inert at ``tau == 1`` (the accepted default)."""
        return self.interval > 1

    def __len__(self) -> int:
        return len(self._state)

    def __contains__(self, key: object) -> bool:
        return key in self._state

    def state_for(self, request_id: str, layer_idx: int) -> TemporalPoolState | None:
        return self._state.get((str(request_id), int(layer_idx)))

    # -- step lifecycle ----------------------------------------------------------------
    @torch.no_grad()
    def begin_step(
        self,
        request_id: str,
        layer_idx: int,
        *,
        query_position: int | torch.Tensor,
        query_hidden: torch.Tensor | None = None,
    ) -> TemporalStepDecision:
        """Decide whether this Decode step refreshes the full leader block search."""
        if not self.enabled:
            return TemporalStepDecision(refresh=True, step=0, reason="disabled")
        if isinstance(query_position, torch.Tensor):
            q_pos = int(query_position.reshape(-1)[0].detach().item())
        else:
            q_pos = int(query_position)
        state = self.state_for(request_id, layer_idx)
        if state is None:
            return TemporalStepDecision(refresh=True, step=0, reason="init")
        step = q_pos - int(state.ref_query_position)
        if step < 0:
            return TemporalStepDecision(
                refresh=True, step=step, reason="stale", cached_blocks=state.cached_pool_size
            )
        if step >= self.interval:
            return TemporalStepDecision(
                refresh=True,
                step=step,
                reason="interval",
                cached_blocks=state.cached_pool_size,
            )
        if (
            query_hidden is not None
            and state.ref_hidden is not None
            and self.drift_threshold > 0.0
        ):
            drift = self.query_drift(state.ref_hidden, query_hidden)
            if bool(drift > self.drift_threshold):
                return TemporalStepDecision(
                    refresh=True, step=step, reason="drift", cached_blocks=state.cached_pool_size
                )
        return TemporalStepDecision(
            refresh=False, step=step, reason="reuse", cached_blocks=state.cached_pool_size
        )

    @staticmethod
    @torch.no_grad()
    def query_drift(ref_hidden: torch.Tensor, query_hidden: torch.Tensor) -> float:
        """``1 - cos(h_t, h_ref)`` on unit-normalized hidden states."""
        if ref_hidden is None or query_hidden is None:
            return 0.0
        a = ref_hidden.reshape(-1).detach().to(torch.float32)
        # The reference state is kept on CPU (one small vector per layer), so move the
        # current hidden vector to the same device before the cosine reduction.
        b = query_hidden.reshape(-1).detach().to(device=a.device, dtype=torch.float32)
        if a.numel() != b.numel() or a.numel() == 0:
            return 0.0
        cos = F.cosine_similarity(a, b, dim=0, eps=1e-8)
        return float((1.0 - cos).clamp(0.0, 2.0).item())

    @torch.no_grad()
    def record_refresh(
        self,
        request_id: str,
        layer_idx: int,
        *,
        pool_block_ids: torch.Tensor,
        query_position: int | torch.Tensor,
        query_hidden: torch.Tensor | None = None,
    ) -> TemporalPoolState:
        """Store a fresh full-search leader pool and reset the step reference."""
        if isinstance(query_position, torch.Tensor):
            q_pos = int(query_position.reshape(-1)[0].detach().item())
        else:
            q_pos = int(query_position)
        ids = self._normalise_ids(pool_block_ids)
        ref_hidden = (
            F.normalize(
                query_hidden.reshape(-1).detach().to(torch.float32).cpu(), dim=0, eps=1e-6
            )
            if query_hidden is not None
            else None
        )
        key = (str(request_id), int(layer_idx))
        state = TemporalPoolState(
            request_id=str(request_id),
            layer_idx=int(layer_idx),
            ref_query_position=q_pos,
            ref_block=q_pos // self.block_size,
            ref_hidden=ref_hidden,
            pool_block_ids=ids,
            reuse_count=0,
            refresh_count=(self._state[key].refresh_count + 1 if key in self._state else 1),
        )
        if key not in self._state and self.max_entries > 0 and len(self._state) >= self.max_entries:
            # Deterministic FIFO eviction: a long-lived server must not grow without bound.
            oldest = next(iter(self._state))
            del self._state[oldest]
        self._state[key] = state
        self.total_refreshes += 1
        return state

    @torch.no_grad()
    def record_reuse(
        self,
        request_id: str,
        layer_idx: int,
        *,
        union_block_ids: torch.Tensor | None = None,
    ) -> TemporalPoolState | None:
        """Advance the cached pool on a reuse step (optionally with the new union)."""
        state = self.state_for(request_id, layer_idx)
        if state is None:
            return None
        if union_block_ids is not None:
            state.pool_block_ids = self._normalise_ids(union_block_ids)
        state.reuse_count += 1
        self.total_reuses += 1
        return state

    @torch.no_grad()
    def build_union_pool(
        self,
        request_id: str,
        layer_idx: int,
        *,
        cur_q_blk: int,
        n_blk: int,
        mandatory_sink_blocks: int = 1,
    ) -> torch.LongTensor:
        """Causal union of the cached pool, newly completed blocks and sink blocks.

        Newly completed blocks are ``[ref_q_blk .. cur_q_blk - 1]`` (the block containing
        the refresh query position becomes complete once the query moves past it) and the
        mandatory sinks are the earliest ``mandatory_sink_blocks`` blocks below
        ``cur_q_blk``. Everything with a block id ``>= cur_q_blk`` or ``>= n_blk`` is
        excluded, so no future or invalid block can enter the candidate set.
        """
        state = self.state_for(request_id, layer_idx)
        if state is None:
            return torch.empty(0, dtype=torch.long)
        cur_blk = max(0, int(cur_q_blk))
        limit = min(max(0, int(n_blk)), cur_blk)
        if limit <= 0:
            return torch.empty(0, dtype=torch.long)
        cached = state.pool_block_ids.to(torch.long).reshape(-1)
        cached = cached[(cached >= 0) & (cached < limit)]
        start = max(0, int(state.ref_block))
        new = torch.arange(start, limit, dtype=torch.long)
        sinks = torch.arange(
            0, min(max(0, int(mandatory_sink_blocks)), limit), dtype=torch.long
        )
        union = torch.cat([cached.cpu(), new.cpu(), sinks.cpu()])
        union = torch.unique(union, sorted=True)
        return union.to(torch.long)

    @torch.no_grad()
    def reset_state(self, request_id: str | None = None) -> int:
        """Drop all state (or all layers of one request); returns the removed entry count."""
        if request_id is None:
            removed = len(self._state)
            self._state.clear()
            return removed
        req = str(request_id)
        keys = [key for key in self._state if key[0] == req]
        for key in keys:
            del self._state[key]
        return len(keys)

    # Alias kept for callers that use the shorter name.
    reset = reset_state

    @staticmethod
    def _normalise_ids(value: torch.Tensor | None) -> torch.LongTensor:
        if value is None:
            return torch.empty(0, dtype=torch.long)
        ids = torch.as_tensor(value).detach().to(device="cpu", dtype=torch.long).reshape(-1)
        ids = ids[ids >= 0]
        if ids.numel() == 0:
            return torch.empty(0, dtype=torch.long)
        return torch.unique(ids, sorted=True).to(torch.long)
