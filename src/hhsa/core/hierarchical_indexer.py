"""Phase 4 CSA2-style hierarchical search, cross-layer candidate sharing, and reranking."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from hhsa.cache.candidate_cache import CandidateCache, CandidatePoolEntry
from hhsa.core.compressor import aggregate_teacher_to_blocks
from hhsa.core.contracts import AttentionInputs, AttentionOutput, validate_attention_inputs
from hhsa.core.indexer import IndexerBank, compute_indexer_kl_loss
from hhsa.core.observer import AttentionObserver
from hhsa.core.selector import (
    _cap_tail_mask,
    _extract_selected_positions,
    select_topk_blocks_from_scores,
)
from hhsa.core.sparse_attention import prepare_indexer_block_state, run_sparse_core_chunk
from hhsa.kernels.torch_reference import dense_attention_reference, repeat_kv
from hhsa.kernels.triton_sparse import triton_available


@dataclass(frozen=True)
class HierarchicalConfig:
    """Configuration for fixed-interval or explicit selective group candidate sharing + reranking."""

    group_size: int = 2
    candidate_budget: int = 2048
    token_budget: int = 512
    release_after_group: bool = True
    warmup_full_layers: int = 0
    mandatory_sink_blocks: int = 0
    follower_to_leader: dict[int, int] | None = None

    def validate(self) -> None:
        if self.group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {self.group_size}")
        if self.token_budget < 0:
            raise ValueError(f"token_budget must be >= 0, got {self.token_budget}")
        if self.candidate_budget < self.token_budget:
            raise ValueError(
                f"candidate_budget ({self.candidate_budget}) must be >= token_budget ({self.token_budget})"
            )
        if self.warmup_full_layers < 0:
            raise ValueError(
                f"warmup_full_layers must be >= 0, got {self.warmup_full_layers}"
            )
        if self.mandatory_sink_blocks < 0:
            raise ValueError(
                f"mandatory_sink_blocks must be >= 0, got {self.mandatory_sink_blocks}"
            )
        if self.follower_to_leader is not None:
            norm = {int(f): int(l) for f, l in self.follower_to_leader.items()}
            for follower, leader in norm.items():
                if leader < 0 or follower < 0:
                    raise ValueError(
                        f"follower_to_leader layer indices must be non-negative, got {follower}<-{leader}"
                    )
                if leader >= follower:
                    raise ValueError(
                        f"follower_to_leader must be strictly causal (leader < follower), got {follower}<-{leader}"
                    )
                if leader in norm:
                    raise ValueError(
                        f"leader layer {leader} cannot itself be a follower (no chained reindex pools)"
                    )


@dataclass(frozen=True)
class LayerSearchPlan:
    """Per-layer schedule assigning leader ('full') vs follower ('reindex') role."""

    layer_idx: int
    group_id: int
    mode: str
    leader_layer: int
    is_last_in_group: bool


def build_layer_search_schedule(
    sparse_layers: Iterable[int],
    group_size: int,
    *,
    warmup_full_layers: int = 0,
    follower_to_leader: dict[int, int] | None = None,
) -> dict[int, LayerSearchPlan]:
    """Partition `sparse_layers` dynamically via uniform grouping or explicit selective mapping."""
    g = int(group_size)
    if g < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    w_req = int(warmup_full_layers)
    if w_req < 0:
        raise ValueError(f"warmup_full_layers must be >= 0, got {warmup_full_layers}")
    ordered = sorted({int(i) for i in sparse_layers})
    ordered_set = set(ordered)
    schedule: dict[int, LayerSearchPlan] = {}

    if follower_to_leader is not None:
        mapping = {int(f): int(l) for f, l in follower_to_leader.items()}
        for follower, leader in mapping.items():
            if follower not in ordered_set or leader not in ordered_set:
                raise ValueError(
                    f"follower_to_leader pair ({follower}<-{leader}) references layer outside sparse_layers={ordered}"
                )
            if leader >= follower:
                raise ValueError(
                    f"follower_to_leader must be strictly causal (leader < follower), got {follower}<-{leader}"
                )
            if leader in mapping:
                raise ValueError(
                    f"leader layer {leader} cannot itself be a follower (no chained reindex pools)"
                )
        leaders = [lid for lid in ordered if lid not in mapping]
        leader_gid = {lid: idx for idx, lid in enumerate(leaders)}
        group_members: dict[int, list[int]] = {lid: [lid] for lid in leaders}
        for follower in ordered:
            if follower in mapping:
                group_members[mapping[follower]].append(follower)
        for lid in ordered:
            leader = mapping.get(lid, lid)
            members = group_members[leader]
            schedule[lid] = LayerSearchPlan(
                layer_idx=lid,
                group_id=leader_gid[leader],
                mode="full" if lid == leader else "reindex",
                leader_layer=leader,
                is_last_in_group=(lid == members[-1]),
            )
        return schedule

    n = len(ordered)
    w = min(w_req, n)
    for pos, lid in enumerate(ordered):
        if pos < w:
            schedule[lid] = LayerSearchPlan(
                layer_idx=lid,
                group_id=pos,
                mode="full",
                leader_layer=lid,
                is_last_in_group=True,
            )
        else:
            rel = pos - w
            gid = w + (rel // g)
            leader_pos = w + (rel // g) * g
            end_pos = min(n, leader_pos + g)
            schedule[lid] = LayerSearchPlan(
                layer_idx=lid,
                group_id=gid,
                mode="full" if pos == leader_pos else "reindex",
                leader_layer=ordered[leader_pos],
                is_last_in_group=(pos == end_pos - 1),
            )
    return schedule


def estimate_hierarchical_scored_targets(
    num_layers: int,
    seq_len: int,
    block_size: int,
    candidate_budget: int,
    group_size: int,
    *,
    warmup_full_layers: int = 0,
) -> dict[str, float]:
    """Analytical score-target complexity from AGENTS.md §9 (distinct from measured speed)."""
    r = max(1, int(block_size))
    l_cnt = int(num_layers)
    g = int(group_size)
    w_req = int(warmup_full_layers)
    if l_cnt <= 0 or g <= 0:
        raise ValueError("num_layers and group_size must be positive")
    if w_req < 0:
        raise ValueError("warmup_full_layers must be non-negative")
    w = min(w_req, l_cnt)
    rem = l_cnt - w
    num_groups = w + ((rem + g - 1) // g if rem > 0 else 0)
    n_blk = float(seq_len) / float(r)
    c_blk = min(float(candidate_budget) / float(r), n_blk)
    ind_qsa = float(l_cnt) * n_blk
    hier = float(num_groups) * n_blk + float(l_cnt - num_groups) * c_blk
    tok_r1 = float(l_cnt) * float(seq_len)
    return {
        "num_layers": float(l_cnt),
        "warmup_full_layers": float(w),
        "num_groups": float(num_groups),
        "seq_len": float(seq_len),
        "block_size": float(r),
        "candidate_budget": float(candidate_budget),
        "group_size": float(g),
        "independent_qsa_targets": ind_qsa,
        "hierarchical_targets": hier,
        "token_r1_targets": tok_r1,
        "reduction_vs_qsa": (ind_qsa / hier) if hier > 0 else 0.0,
        "reduction_vs_r1": (tok_r1 / hier) if hier > 0 else 0.0,
    }


def apply_mandatory_sink_priority(
    scores: torch.Tensor,
    block_positions: torch.LongTensor,
    block_eligible_mask: torch.BoolTensor,
    *,
    block_size: int,
    mandatory_sink_blocks: int,
) -> torch.Tensor:
    """Boost each query's earliest `mandatory_sink_blocks` causal blocks so candidate pool preserves attention sinks.

    Strictly budget-neutral: downstream `select_topk_blocks_from_scores` still obeys
    `(candidate_budget - tail_count) // block_size` and causal/document boundaries.
    """
    s = int(mandatory_sink_blocks)
    if s <= 0 or block_eligible_mask.shape[-1] == 0:
        return scores
    r = max(1, int(block_size))
    bpos_exp = block_positions[:, None, :].expand_as(block_eligible_mask)
    sentinel = 1 << 60
    min_bpos = torch.where(
        block_eligible_mask,
        bpos_exp.clamp_min(0),
        torch.full_like(bpos_exp, sentinel),
    ).amin(dim=-1, keepdim=True)
    sink_span = s * r
    sink_mask = (
        block_eligible_mask
        & (bpos_exp >= min_bpos)
        & (bpos_exp < (min_bpos + sink_span))
    )
    if not bool(sink_mask.any().item()):
        return scores
    scores_fp32 = scores.detach().to(torch.float32)
    row_max = (
        scores_fp32.masked_fill(~block_eligible_mask, 0.0)
        .amax(dim=-1, keepdim=True)
        .clamp_min(0.0)
    )
    offset = (bpos_exp - min_bpos).clamp(min=0, max=sink_span)
    boost = row_max + 1e4 + (sink_span - offset).to(torch.float32)
    return torch.where(sink_mask, boost, scores_fp32)


@torch.no_grad()
def extract_candidate_pool_from_mask(
    pool_blocks_mask: torch.BoolTensor,
    block_positions: torch.LongTensor,
    block_segment_ids: torch.LongTensor | None = None,
) -> tuple[torch.LongTensor, torch.LongTensor | None]:
    """Extract logical block start positions `[B, Tq_c, M_pool]` (`-1` padded) without `sort`."""
    b, tq_c, n_blk = pool_blocks_mask.shape
    device = pool_blocks_mask.device
    if n_blk == 0:
        empty = torch.empty((b, tq_c, 0), dtype=torch.long, device=device)
        return empty, (torch.empty_like(empty) if block_segment_ids is not None else None)

    counts = pool_blocks_mask.sum(dim=-1)
    m_pool = int(counts.max().item())
    if m_pool == 0:
        empty = torch.empty((b, tq_c, 0), dtype=torch.long, device=device)
        return empty, (torch.empty_like(empty) if block_segment_ids is not None else None)

    # All True blocks have score >= 1.0 > -1.0, so topk(k=m_pool) captures every selected block
    pos_scores = block_positions.clamp_min(0).to(torch.float32)[:, None, :].expand(b, tq_c, n_blk) + 1.0
    masked = torch.where(pool_blocks_mask, pos_scores, torch.full_like(pos_scores, -1.0))
    _, order = torch.topk(masked, k=m_pool, dim=-1)

    valid_slots = torch.gather(pool_blocks_mask, dim=-1, index=order)
    pos_exp = block_positions[:, None, :].expand(b, tq_c, n_blk)
    cand_pos = torch.where(valid_slots, torch.gather(pos_exp, dim=-1, index=order), -1)

    if block_segment_ids is None:
        return cand_pos, None
    seg_exp = block_segment_ids[:, None, :].expand(b, tq_c, n_blk)
    cand_seg = torch.where(valid_slots, torch.gather(seg_exp, dim=-1, index=order), -1)
    return cand_pos, cand_seg


@torch.no_grad()
def map_candidate_pool_to_block_slots(
    cand_block_positions: torch.LongTensor,
    cand_block_doc_ids: torch.LongTensor | None,
    block_positions: torch.LongTensor,
    block_segment_ids: torch.LongTensor | None,
    block_eligible_mask: torch.BoolTensor,
    *,
    block_size: int,
    is_contiguous_blocks: bool,
) -> tuple[torch.LongTensor, torch.BoolTensor, torch.BoolTensor]:
    """Map cached logical candidate positions back to physical block slots `[B, Tq_c, M]`."""
    b, tq_c, m = cand_block_positions.shape
    n_blk = block_eligible_mask.shape[-1]
    device = block_eligible_mask.device

    cand_pos = cand_block_positions.to(device=device)
    cand_doc = cand_block_doc_ids.to(device=device) if cand_block_doc_ids is not None else None

    if m == 0 or n_blk == 0:
        return (
            torch.full((b, tq_c, m), -1, dtype=torch.long, device=device),
            torch.zeros((b, tq_c, m), dtype=torch.bool, device=device),
            torch.zeros_like(block_eligible_mask, dtype=torch.bool),
        )

    if is_contiguous_blocks and (cand_doc is None or block_segment_ids is None):
        r = max(1, int(block_size))
        raw_slot = torch.div(cand_pos.clamp_min(0), r, rounding_mode="floor")
        on_grid = (cand_pos >= 0) & ((cand_pos % r) == 0) & (raw_slot < n_blk)
        safe_slot = raw_slot.clamp(0, n_blk - 1)
        blk_ok = torch.gather(block_eligible_mask, dim=-1, index=safe_slot)
        cand_elig = on_grid & blk_ok
        cand_slot_idx = torch.where(cand_elig, safe_slot, -1)
    else:
        valid_blk = block_positions >= 0
        slot_chunks: list[torch.Tensor] = []
        elig_chunks: list[torch.Tensor] = []
        for ms in range(0, m, 128):
            me = min(ms + 128, m)
            cp = cand_pos[:, :, ms:me]
            match = (
                (cp.unsqueeze(-1) == block_positions[:, None, None, :])
                & (cp.unsqueeze(-1) >= 0)
                & valid_blk[:, None, None, :]
                & block_eligible_mask[:, :, None, :]
            )
            if cand_doc is not None and block_segment_ids is not None:
                cd = cand_doc[:, :, ms:me]
                match = (
                    match
                    & (cd.unsqueeze(-1) == block_segment_ids[:, None, None, :])
                    & (cd.unsqueeze(-1) >= 0)
                )
            has_m = match.any(dim=-1)
            slot_m = torch.where(has_m, match.to(torch.int32).argmax(dim=-1), -1)
            slot_chunks.append(slot_m)
            elig_chunks.append(has_m)
        cand_slot_idx = torch.cat(slot_chunks, dim=-1)
        cand_elig = torch.cat(elig_chunks, dim=-1)

    pool_buf = torch.zeros(
        (*block_eligible_mask.shape[:-1], n_blk + 1), dtype=torch.bool, device=device
    )
    safe_slots = cand_slot_idx.clamp_min(0)
    pool_idx = torch.where(cand_elig, safe_slots, n_blk)
    pool_buf.scatter_(dim=-1, index=pool_idx, src=cand_elig)
    pool_blocks_mask = pool_buf[..., :n_blk] & block_eligible_mask

    # Deduplicate only when duplicate valid block slots were injected into the candidate list.
    if bool((cand_elig.sum(dim=-1) > pool_blocks_mask.sum(dim=-1)).any().item()):
        slots_cpu = safe_slots.masked_fill(~cand_elig, -1).detach().cpu()
        keep_cpu = torch.zeros_like(cand_elig, dtype=torch.bool, device="cpu")
        for bi in range(b):
            for qi in range(tq_c):
                seen: set[int] = set()
                for mi, sv in enumerate(slots_cpu[bi, qi].tolist()):
                    if sv >= 0 and sv not in seen:
                        seen.add(sv)
                        keep_cpu[bi, qi, mi] = True
        cand_elig = cand_elig & keep_cpu.to(device=device)
        cand_slot_idx = torch.where(cand_elig, cand_slot_idx, -1)

    return cand_slot_idx, cand_elig, pool_blocks_mask


@torch.no_grad()
def select_topk_blocks_from_candidates(
    cand_scores: torch.Tensor,
    cand_slot_idx: torch.LongTensor,
    cand_block_positions: torch.LongTensor,
    cand_elig: torch.BoolTensor,
    block_eligible_mask: torch.BoolTensor,
    query_positions: torch.LongTensor,
    key_positions: torch.LongTensor,
    effective_mask: torch.BoolTensor,
    token_to_block: torch.LongTensor | None,
    token_budget: int,
    block_size: int,
    *,
    is_contiguous_blocks: bool = False,
    return_positions: bool = False,
) -> tuple[torch.BoolTensor, torch.BoolTensor, torch.LongTensor | None]:
    """Select final Top-K blocks strictly from the reranked candidate pool `[B, Tq_c, M]`."""
    b, tq_c, tk = effective_mask.shape
    num_blks = block_eligible_mask.shape[-1]
    m_cand = cand_elig.shape[-1]
    device = effective_mask.device
    r = max(1, int(block_size))

    if token_budget <= 0 or tk == 0:
        empty_tok = torch.zeros_like(effective_mask, dtype=torch.bool)
        empty_blk = torch.zeros_like(block_eligible_mask, dtype=torch.bool)
        sel_pos = (
            torch.full((b, tq_c, max(0, token_budget)), -1, dtype=torch.long, device=device)
            if return_positions
            else None
        )
        return empty_tok, empty_blk, sel_pos

    num_valid = effective_mask.sum(dim=-1)
    dense_override = (num_valid <= token_budget).unsqueeze(-1)

    if r == 1:
        tail_mask = torch.zeros_like(effective_mask, dtype=torch.bool)
        comp_valid = effective_mask
        n_blocks_q = torch.full((b, tq_c), token_budget, dtype=torch.long, device=device)
    else:
        q_blk = torch.div(query_positions, r, rounding_mode="floor")
        k_blk = torch.div(key_positions, r, rounding_mode="floor")
        tail_mask = effective_mask & (k_blk[:, None, :] == q_blk[:, :, None])
        tail_mask = _cap_tail_mask(tail_mask, key_positions, token_budget)
        tail_count = tail_mask.sum(dim=-1)
        comp_valid = effective_mask & (k_blk[:, None, :] < q_blk[:, :, None])
        n_blocks_q = (token_budget - tail_count).clamp_min(0) // r

    valid_cand_cnt = cand_elig.sum(dim=-1)
    max_take = int(torch.minimum(n_blocks_q, valid_cand_cnt).max().item()) if m_cand > 0 else 0

    if max_take <= 0 or num_blks == 0 or not cand_elig.any():
        sel_mask = torch.where(dense_override, effective_mask, tail_mask)
        sel_blks = torch.where(
            dense_override, block_eligible_mask, torch.zeros_like(block_eligible_mask, dtype=torch.bool)
        )
        sel_pos = (
            _extract_selected_positions(sel_mask, key_positions, token_budget)
            if return_positions
            else None
        )
        return sel_mask, sel_blks, sel_pos

    k_top = min(max_take, m_cand)
    row_k = torch.minimum(n_blocks_q, valid_cand_cnt).clamp(min=0, max=k_top)

    masked_scores = cand_scores.detach().to(torch.float32).masked_fill(~cand_elig, float("-inf"))
    top_vals, top_cidx = torch.topk(masked_scores, k=k_top, dim=-1)
    kth_slot = (row_k - 1).clamp_min(0).unsqueeze(-1)
    kth_val = torch.gather(top_vals, dim=-1, index=kth_slot)
    row_active = (row_k > 0) & torch.isfinite(kth_val.squeeze(-1))

    strictly_above = cand_elig & row_active.unsqueeze(-1) & (masked_scores > kth_val)
    at_kth = cand_elig & row_active.unsqueeze(-1) & (masked_scores == kth_val)
    n_above = strictly_above.sum(dim=-1)
    n_at = at_kth.sum(dim=-1)
    need = (row_k - n_above).clamp_min(0)
    has_ties = (row_active & ((n_above + n_at) > row_k)).any()

    if bool(has_ties.item()):
        cpos_fp32 = cand_block_positions.to(device=device).clamp_min(0).to(torch.float32)
        tie_scores = cpos_fp32.masked_fill(~at_kth, float("-inf"))
        _, tie_idx = torch.topk(tie_scores, k=k_top, dim=-1)
        ranks = torch.arange(k_top, device=device, dtype=torch.long).view(1, 1, k_top)
        tie_keep = (ranks < need.unsqueeze(-1)) & row_active.unsqueeze(-1)
        tie_mask = torch.zeros_like(cand_elig, dtype=torch.bool)
        tie_mask.scatter_(dim=-1, index=tie_idx, src=tie_keep)
        sel_cands = strictly_above | (tie_mask & at_kth)
    else:
        ranks = torch.arange(k_top, device=device, dtype=torch.long).view(1, 1, k_top)
        take_cand = (ranks < row_k.unsqueeze(-1)) & torch.isfinite(top_vals)
        sel_cands = torch.zeros_like(cand_elig, dtype=torch.bool)
        sel_cands.scatter_(dim=-1, index=top_cidx, src=take_cand)
        sel_cands = sel_cands & cand_elig

    sel_buf = torch.zeros(
        (*block_eligible_mask.shape[:-1], num_blks + 1), dtype=torch.bool, device=device
    )
    sel_idx = torch.where(sel_cands, cand_slot_idx.clamp_min(0), num_blks)
    sel_buf.scatter_(dim=-1, index=sel_idx, src=sel_cands)
    selected_blocks = sel_buf[..., :num_blks] & block_eligible_mask

    if r == 1:
        comp_sel = selected_blocks & comp_valid
    elif is_contiguous_blocks:
        comp_sel = (
            selected_blocks.unsqueeze(-1)
            .expand(b, tq_c, num_blks, r)
            .reshape(b, tq_c, num_blks * r)[:, :, :tk]
        )
        if num_blks * r < tk:
            pad_tail = torch.zeros((b, tq_c, tk - num_blks * r), dtype=torch.bool, device=device)
            comp_sel = torch.cat([comp_sel, pad_tail], dim=-1)
        comp_sel = comp_sel & comp_valid
    else:
        assert token_to_block is not None
        mapped = token_to_block[:, None, :] >= 0
        idx_exp = token_to_block.clamp_min(0)[:, None, :].expand(b, tq_c, tk)
        comp_sel = torch.gather(selected_blocks, dim=-1, index=idx_exp) & mapped & comp_valid

    sel_mask = torch.where(dense_override, effective_mask, tail_mask | comp_sel)
    selected_blocks_out = torch.where(dense_override, block_eligible_mask, selected_blocks)
    sel_pos = (
        _extract_selected_positions(sel_mask, key_positions, token_budget)
        if return_positions
        else None
    )
    return sel_mask, selected_blocks_out, sel_pos


def _expand_blocks_to_tokens(
    blocks_mask: torch.BoolTensor,
    *,
    tk: int,
    block_size: int,
    token_to_block: torch.LongTensor | None,
    is_contiguous_blocks: bool,
) -> torch.BoolTensor:
    b, tq_c, num_blks = blocks_mask.shape
    if block_size == 1:
        return blocks_mask
    if is_contiguous_blocks:
        out = (
            blocks_mask.unsqueeze(-1)
            .expand(b, tq_c, num_blks, block_size)
            .reshape(b, tq_c, num_blks * block_size)[:, :, :tk]
        )
        if num_blks * block_size < tk:
            pad = torch.zeros(
                (b, tq_c, tk - num_blks * block_size), dtype=torch.bool, device=blocks_mask.device
            )
            out = torch.cat([out, pad], dim=-1)
        return out
    assert token_to_block is not None
    mapped = token_to_block[:, None, :] >= 0
    idx_exp = token_to_block.clamp_min(0)[:, None, :].expand(b, tq_c, tk)
    return torch.gather(blocks_mask, dim=-1, index=idx_exp) & mapped


@dataclass
class _HierLayerStats:
    mode: str
    group_id: int
    query_count: int = 0
    eligible_count: int = 0
    active_kl_count: int = 0
    kl_sum: float = 0.0
    mass_recall_sum: float = 0.0
    mass_recall_eligible_sum: float = 0.0
    candidate_recall_eligible_sum: float = 0.0
    token_oracle_recall_eligible_sum: float = 0.0
    scored_candidates_sum: float = 0.0
    scored_candidates_eligible_sum: float = 0.0
    independent_block_candidates_eligible_sum: float = 0.0
    token_level_candidates_eligible_sum: float = 0.0
    effective_tokens_sum: float = 0.0
    effective_tokens_eligible_sum: float = 0.0
    effective_tokens_min: int | None = None
    effective_tokens_max: int | None = None
    pool_eligible_count: int = 0
    pool_candidate_recall_eligible_sum: float = 0.0
    pool_mass_recall_eligible_sum: float = 0.0
    pool_blocks_eligible_sum: float = 0.0
    elig_mass_chunks: list[np.ndarray] = field(default_factory=list)
    elig_cand_chunks: list[np.ndarray] = field(default_factory=list)
    elig_tok_cand_chunks: list[np.ndarray] = field(default_factory=list)
    elig_pool_cand_chunks: list[np.ndarray] = field(default_factory=list)
    elig_pool_mass_chunks: list[np.ndarray] = field(default_factory=list)


class HierarchicalEvalDiagnostics:
    """Device-reduced accumulator for Phase 4 quality, pool recall, and target reduction."""

    def __init__(
        self,
        *,
        token_budget: int,
        candidate_budget: int,
        group_size: int,
        block_size: int = 4,
        teacher_pool: str = "sum",
        warmup_full_layers: int = 0,
        mandatory_sink_blocks: int = 0,
        collect_quantiles: bool = True,
    ) -> None:
        self.token_budget = int(token_budget)
        self.candidate_budget = int(candidate_budget)
        self.group_size = int(group_size)
        self.block_size = int(block_size)
        self.teacher_pool = str(teacher_pool)
        self.warmup_full_layers = int(warmup_full_layers)
        self.mandatory_sink_blocks = int(mandatory_sink_blocks)
        self.collect_quantiles = collect_quantiles
        self._layers: dict[int, _HierLayerStats] = {}
        self.candidate_cache_peak_bytes: int = 0
        self.candidate_cache_end_bytes: int = 0

    def reset(self) -> None:
        self._layers.clear()
        self.candidate_cache_peak_bytes = 0
        self.candidate_cache_end_bytes = 0

    def observe_cache_stats(self, cache: CandidateCache) -> None:
        self.candidate_cache_peak_bytes = max(
            self.candidate_cache_peak_bytes, cache.peak_memory_bytes()
        )
        self.candidate_cache_end_bytes = cache.memory_bytes()

    @torch.no_grad()
    def record_chunk(
        self,
        *,
        layer_idx: int,
        plan: LayerSearchPlan,
        kl_scores: torch.Tensor,
        kl_mask: torch.BoolTensor,
        cand_slot_idx: torch.LongTensor | None,
        teacher_probs: torch.Tensor,
        effective_mask: torch.BoolTensor,
        sel_mask: torch.BoolTensor,
        block_eligible_mask: torch.BoolTensor | None,
        selected_blocks_mask: torch.BoolTensor | None,
        pool_blocks_mask: torch.BoolTensor | None,
        token_to_block: torch.LongTensor | None,
        is_contiguous_blocks: bool,
        query_positions: torch.LongTensor,
        key_positions: torch.LongTensor,
    ) -> None:
        b, tq_c, tk = effective_mask.shape
        device = effective_mask.device
        valid_queries = effective_mask.any(dim=-1)
        num_valid = effective_mask.sum(dim=-1)
        eff_tok = sel_mask.sum(dim=-1)
        teacher_fp32 = teacher_probs.to(torch.float32)
        mass_rec = (teacher_fp32 * sel_mask.to(torch.float32)).sum(dim=-1)

        if self.token_budget > 0 and tk > 0:
            k_top = min(self.token_budget, tk)
            oracle_scores = teacher_fp32.masked_fill(~effective_mask, -1.0)
            _, oracle_idx = torch.topk(oracle_scores, k=k_top, dim=-1)
            oracle_mask = torch.zeros_like(effective_mask, dtype=torch.bool)
            oracle_mask.scatter_(dim=-1, index=oracle_idx, value=True)
            oracle_mask = oracle_mask & effective_mask
            oracle_mask = torch.where(
                (num_valid <= self.token_budget).unsqueeze(-1), effective_mask, oracle_mask
            )
            tok_overlap = (sel_mask & oracle_mask).sum(dim=-1).to(torch.float32)
            tok_cand_rec = tok_overlap / oracle_mask.sum(dim=-1).clamp_min(1).to(torch.float32)
        else:
            oracle_mask = torch.zeros_like(effective_mask, dtype=torch.bool)
            tok_cand_rec = torch.zeros((b, tq_c), dtype=torch.float32, device=device)

        pool_cand_rec: torch.Tensor | None = None
        pool_mass_rec: torch.Tensor | None = None
        pool_blk_cnt: torch.Tensor | None = None

        if self.block_size <= 1 or block_eligible_mask is None:
            ind_blk_cnt = num_valid
            scored_cnt = num_valid if plan.mode == "full" else kl_mask.sum(dim=-1)
            cand_rec = tok_cand_rec
            teacher_target = (
                teacher_fp32
                if (plan.mode == "full" or cand_slot_idx is None)
                else torch.gather(teacher_fp32, dim=-1, index=cand_slot_idx.clamp_min(0))
            )
            kl_sum_t, active_cnt = compute_indexer_kl_loss(kl_scores, teacher_target, kl_mask)
            if plan.mode == "reindex" and pool_blocks_mask is not None:
                pool_blk_cnt = pool_blocks_mask.sum(dim=-1)
                p_ov = (pool_blocks_mask & oracle_mask).sum(dim=-1).to(torch.float32)
                p_den = oracle_mask.sum(dim=-1)
                pool_cand_rec = torch.where(
                    p_den > 0, p_ov / p_den.clamp_min(1).to(torch.float32), torch.ones_like(p_ov)
                )
                pool_mass_rec = (teacher_fp32 * pool_blocks_mask.to(torch.float32)).sum(dim=-1)
        else:
            ind_blk_cnt = block_eligible_mask.sum(dim=-1)
            scored_cnt = (
                ind_blk_cnt
                if plan.mode == "full"
                else (pool_blocks_mask.sum(dim=-1) if pool_blocks_mask is not None else kl_mask.sum(dim=-1))
            )
            num_blks = block_eligible_mask.shape[-1]
            q_blk = torch.div(query_positions, self.block_size, rounding_mode="floor")
            k_blk = torch.div(key_positions, self.block_size, rounding_mode="floor")
            tail_mask = effective_mask & (k_blk[:, None, :] == q_blk[:, :, None])
            tail_mask = _cap_tail_mask(tail_mask, key_positions, self.token_budget)
            tail_count = tail_mask.sum(dim=-1)
            n_blocks_q = (self.token_budget - tail_count).clamp_min(0) // self.block_size
            comp_valid = effective_mask & (k_blk[:, None, :] < q_blk[:, :, None])

            assert token_to_block is not None
            teacher_blk = aggregate_teacher_to_blocks(
                teacher_fp32,
                comp_valid,
                token_to_block,
                num_blks,
                block_eligible_mask,
                block_size=self.block_size,
                is_contiguous=is_contiguous_blocks,
                mode=self.teacher_pool,
            )
            if cand_slot_idx is not None and kl_scores.shape[-1] == cand_slot_idx.shape[-1]:
                teacher_kl = (
                    torch.gather(teacher_blk, dim=-1, index=cand_slot_idx.clamp_min(0))
                    if num_blks > 0
                    else torch.zeros_like(kl_scores, dtype=torch.float32)
                )
            else:
                teacher_kl = teacher_blk
            kl_sum_t, active_cnt = compute_indexer_kl_loss(kl_scores, teacher_kl, kl_mask)

            max_nb = int(n_blocks_q.max().item())
            if max_nb > 0 and num_blks > 0:
                k_blk_top = min(max_nb, num_blks)
                blk_oracle_scores = teacher_blk.masked_fill(~block_eligible_mask, -1.0)
                top_vals, oracle_bidx = torch.topk(blk_oracle_scores, k=k_blk_top, dim=-1)
                ranks = torch.arange(k_blk_top, device=device, dtype=torch.long).view(
                    1, 1, k_blk_top
                )
                take_blk = (ranks < n_blocks_q.unsqueeze(-1)) & (top_vals >= 0.0)
                oracle_blk_mask = torch.zeros_like(block_eligible_mask, dtype=torch.bool)
                oracle_blk_mask.scatter_(dim=-1, index=oracle_bidx, src=take_blk)
                oracle_blk_mask = oracle_blk_mask & block_eligible_mask
                oracle_blk_mask = torch.where(
                    (num_valid <= self.token_budget).unsqueeze(-1),
                    block_eligible_mask,
                    oracle_blk_mask,
                )
            else:
                oracle_blk_mask = torch.zeros_like(block_eligible_mask, dtype=torch.bool)

            blk_oracle_cnt = oracle_blk_mask.sum(dim=-1)
            if selected_blocks_mask is not None and num_blks > 0:
                blk_overlap = (selected_blocks_mask & oracle_blk_mask).sum(dim=-1).to(torch.float32)
                cand_rec = torch.where(
                    blk_oracle_cnt > 0,
                    blk_overlap / blk_oracle_cnt.clamp_min(1).to(torch.float32),
                    torch.ones_like(blk_overlap),
                )
            else:
                cand_rec = torch.ones((b, tq_c), dtype=torch.float32, device=device)

            if plan.mode == "reindex" and pool_blocks_mask is not None:
                pool_blk_cnt = pool_blocks_mask.sum(dim=-1)
                p_ov = (pool_blocks_mask & oracle_blk_mask).sum(dim=-1).to(torch.float32)
                pool_cand_rec = torch.where(
                    blk_oracle_cnt > 0,
                    p_ov / blk_oracle_cnt.clamp_min(1).to(torch.float32),
                    torch.ones_like(p_ov),
                )
                pool_comp_tok = (
                    _expand_blocks_to_tokens(
                        pool_blocks_mask,
                        tk=tk,
                        block_size=self.block_size,
                        token_to_block=token_to_block,
                        is_contiguous_blocks=is_contiguous_blocks,
                    )
                    & comp_valid
                )
                pool_tok_union = torch.where(
                    (num_valid <= self.candidate_budget).unsqueeze(-1),
                    effective_mask,
                    tail_mask | pool_comp_tok,
                )
                pool_mass_rec = (teacher_fp32 * pool_tok_union.to(torch.float32)).sum(dim=-1)

        kl_sum_val = float(kl_sum_t.detach().item())

        if valid_queries.device.type != "cpu":
            valid_queries = valid_queries.detach().cpu()
            num_valid = num_valid.detach().cpu()
            eff_tok = eff_tok.detach().cpu()
            mass_rec = mass_rec.detach().cpu()
            cand_rec = cand_rec.detach().cpu()
            tok_cand_rec = tok_cand_rec.detach().cpu()
            scored_cnt = scored_cnt.detach().cpu()
            ind_blk_cnt = ind_blk_cnt.detach().cpu()
            if pool_cand_rec is not None:
                pool_cand_rec = pool_cand_rec.detach().cpu()
            if pool_mass_rec is not None:
                pool_mass_rec = pool_mass_rec.detach().cpu()
            if pool_blk_cnt is not None:
                pool_blk_cnt = pool_blk_cnt.detach().cpu()

        if not valid_queries.any():
            return

        vq = valid_queries
        m_all = mass_rec[vq]
        e_all = eff_tok[vq]
        nv_all = num_valid[vq]
        c_all = cand_rec[vq]
        tc_all = tok_cand_rec[vq]
        sc_all = scored_cnt[vq]
        ib_all = ind_blk_cnt[vq]

        stats = self._layers.get(layer_idx)
        if stats is None:
            stats = _HierLayerStats(mode=plan.mode, group_id=plan.group_id)
            self._layers[layer_idx] = stats
        stats.query_count += int(m_all.numel())
        stats.active_kl_count += active_cnt
        stats.kl_sum += kl_sum_val
        stats.mass_recall_sum += float(m_all.sum().item())
        stats.effective_tokens_sum += float(e_all.sum().item())
        stats.scored_candidates_sum += float(sc_all.sum().item())

        cur_min = int(e_all.min().item())
        cur_max = int(e_all.max().item())
        stats.effective_tokens_min = (
            cur_min if stats.effective_tokens_min is None else min(stats.effective_tokens_min, cur_min)
        )
        stats.effective_tokens_max = (
            cur_max if stats.effective_tokens_max is None else max(stats.effective_tokens_max, cur_max)
        )

        elig = nv_all >= self.token_budget
        if elig.any():
            m_el = m_all[elig]
            c_el = c_all[elig]
            tc_el = tc_all[elig]
            e_el = e_all[elig]
            sc_el = sc_all[elig]
            ib_el = ib_all[elig]
            nv_el = nv_all[elig]
            stats.eligible_count += int(m_el.numel())
            stats.mass_recall_eligible_sum += float(m_el.sum().item())
            stats.candidate_recall_eligible_sum += float(c_el.sum().item())
            stats.token_oracle_recall_eligible_sum += float(tc_el.sum().item())
            stats.effective_tokens_eligible_sum += float(e_el.sum().item())
            stats.scored_candidates_eligible_sum += float(sc_el.sum().item())
            stats.independent_block_candidates_eligible_sum += float(ib_el.sum().item())
            stats.token_level_candidates_eligible_sum += float(nv_el.sum().item())
            if self.collect_quantiles:
                stats.elig_mass_chunks.append(m_el.numpy().astype(np.float32, copy=False))
                stats.elig_cand_chunks.append(c_el.numpy().astype(np.float32, copy=False))
                stats.elig_tok_cand_chunks.append(tc_el.numpy().astype(np.float32, copy=False))

            if pool_cand_rec is not None and pool_mass_rec is not None and pool_blk_cnt is not None:
                pc_el = pool_cand_rec[vq][elig]
                pm_el = pool_mass_rec[vq][elig]
                pb_el = pool_blk_cnt[vq][elig]
                stats.pool_eligible_count += int(pc_el.numel())
                stats.pool_candidate_recall_eligible_sum += float(pc_el.sum().item())
                stats.pool_mass_recall_eligible_sum += float(pm_el.sum().item())
                stats.pool_blocks_eligible_sum += float(pb_el.sum().item())
                if self.collect_quantiles:
                    stats.elig_pool_cand_chunks.append(pc_el.numpy().astype(np.float32, copy=False))
                    stats.elig_pool_mass_chunks.append(pm_el.numpy().astype(np.float32, copy=False))

    def _aggregate_layers(self, items: list[_HierLayerStats]) -> dict[str, Any] | None:
        tot_q = sum(s.query_count for s in items)
        if tot_q == 0:
            return None
        tot_el = sum(s.eligible_count for s in items)
        tot_kl_cnt = sum(s.active_kl_count for s in items)
        tot_kl = sum(s.kl_sum for s in items)
        tot_mr = sum(s.mass_recall_sum for s in items)
        tot_mr_el = sum(s.mass_recall_eligible_sum for s in items)
        tot_cr_el = sum(s.candidate_recall_eligible_sum for s in items)
        tot_tcr_el = sum(s.token_oracle_recall_eligible_sum for s in items)
        tot_sc = sum(s.scored_candidates_sum for s in items)
        tot_sc_el = sum(s.scored_candidates_eligible_sum for s in items)
        tot_ib_el = sum(s.independent_block_candidates_eligible_sum for s in items)
        tot_nv_el = sum(s.token_level_candidates_eligible_sum for s in items)
        tot_eff = sum(s.effective_tokens_sum for s in items)
        tot_eff_el = sum(s.effective_tokens_eligible_sum for s in items)
        tot_pool_el = sum(s.pool_eligible_count for s in items)
        tot_pcr_el = sum(s.pool_candidate_recall_eligible_sum for s in items)
        tot_pmr_el = sum(s.pool_mass_recall_eligible_sum for s in items)
        tot_pblk_el = sum(s.pool_blocks_eligible_sum for s in items)

        mins = [s.effective_tokens_min for s in items if s.effective_tokens_min is not None]
        maxs = [s.effective_tokens_max for s in items if s.effective_tokens_max is not None]

        def _p05(chunks: list[np.ndarray]) -> float | None:
            if not self.collect_quantiles or not chunks:
                return None
            return float(np.percentile(np.concatenate(chunks), 5))

        sc_el_mean = (tot_sc_el / tot_el) if tot_el > 0 else None
        ib_el_mean = (tot_ib_el / tot_el) if tot_el > 0 else None
        nv_el_mean = (tot_nv_el / tot_el) if tot_el > 0 else None

        return {
            "layer_count": len(items),
            "query_count": tot_q,
            "eligible_count": tot_el,
            "active_kl_count": tot_kl_cnt,
            "kl_mean": (tot_kl / tot_kl_cnt) if tot_kl_cnt > 0 else None,
            "mass_recall_all_mean": tot_mr / tot_q,
            "mass_recall_eligible_mean": (tot_mr_el / tot_el) if tot_el > 0 else None,
            "mass_recall_eligible_p05": _p05([c for s in items for c in s.elig_mass_chunks]),
            "candidate_recall_eligible_mean": (tot_cr_el / tot_el) if tot_el > 0 else None,
            "candidate_recall_eligible_p05": _p05([c for s in items for c in s.elig_cand_chunks]),
            "token_oracle_recall_eligible_mean": (tot_tcr_el / tot_el) if tot_el > 0 else None,
            "token_oracle_recall_eligible_p05": _p05(
                [c for s in items for c in s.elig_tok_cand_chunks]
            ),
            "pool_eligible_count": tot_pool_el,
            "pool_candidate_recall_eligible_mean": (
                (tot_pcr_el / tot_pool_el) if tot_pool_el > 0 else None
            ),
            "pool_candidate_recall_eligible_p05": _p05(
                [c for s in items for c in s.elig_pool_cand_chunks]
            ),
            "pool_mass_recall_eligible_mean": (
                (tot_pmr_el / tot_pool_el) if tot_pool_el > 0 else None
            ),
            "pool_mass_recall_eligible_p05": _p05(
                [c for s in items for c in s.elig_pool_mass_chunks]
            ),
            "pool_blocks_eligible_mean": (tot_pblk_el / tot_pool_el) if tot_pool_el > 0 else None,
            "scored_candidates_mean": tot_sc / tot_q,
            "scored_candidates_eligible_mean": sc_el_mean,
            "independent_block_candidates_eligible_mean": ib_el_mean,
            "token_level_candidates_eligible_mean": nv_el_mean,
            "score_target_reduction_vs_qsa": (
                (ib_el_mean / sc_el_mean) if (ib_el_mean and sc_el_mean and sc_el_mean > 0) else None
            ),
            "score_target_reduction_vs_r1": (
                (nv_el_mean / sc_el_mean) if (nv_el_mean and sc_el_mean and sc_el_mean > 0) else None
            ),
            "total_scored_candidates": int(round(tot_sc)),
            "effective_tokens_mean": tot_eff / tot_q,
            "effective_tokens_eligible_mean": (tot_eff_el / tot_el) if tot_el > 0 else None,
            "effective_tokens_min": min(mins) if mins else None,
            "effective_tokens_max": max(maxs) if maxs else None,
        }

    def summary(self) -> dict[str, Any]:
        ordered = [self._layers[lid] for lid in sorted(self._layers) if self._layers[lid].query_count > 0]
        per_layer: dict[str, Any] = {}
        for lid in sorted(self._layers):
            s = self._layers[lid]
            if s.query_count == 0:
                continue
            entry = self._aggregate_layers([s])
            assert entry is not None
            entry["mode"] = s.mode
            entry["group_id"] = s.group_id
            per_layer[str(lid)] = entry

        full_items = [s for s in ordered if s.mode == "full"]
        reidx_items = [s for s in ordered if s.mode == "reindex"]
        return {
            "token_budget": self.token_budget,
            "candidate_budget": self.candidate_budget,
            "group_size": self.group_size,
            "warmup_full_layers": self.warmup_full_layers,
            "mandatory_sink_blocks": self.mandatory_sink_blocks,
            "block_size": self.block_size,
            "teacher_pool": self.teacher_pool,
            "candidate_cache_peak_bytes": self.candidate_cache_peak_bytes,
            "candidate_cache_end_bytes": self.candidate_cache_end_bytes,
            "global": self._aggregate_layers(ordered),
            "full_layers": self._aggregate_layers(full_items),
            "reindex_layers": self._aggregate_layers(reidx_items),
            "layers": per_layer,
        }


class HierarchicalSparseAttentionBackend:
    """Adapter backend implementing CSA2-style fixed-interval group candidate sharing.

    Group leaders (`mode == "full"`) score all eligible keys/blocks and publish a logical
    candidate pool of token-equivalent size `candidate_budget` into `CandidateCache`.
    Group followers (`mode == "reindex"`) restrict their Indexer scoring exclusively to
    those candidates and select final Top-`token_budget` keys/blocks using Dense-mask
    reference math (`AGENTS.md` §3.3).
    """

    def __init__(
        self,
        indexer_bank: IndexerBank,
        config: HierarchicalConfig,
        *,
        diagnostics: HierarchicalEvalDiagnostics | None = None,
        return_selected_positions: bool = False,
        record_last_scores: bool = False,
        core_kernel: str = "dense_mask",
    ) -> None:
        if core_kernel not in ("dense_mask", "triton"):
            raise ValueError(f"core_kernel must be 'dense_mask' or 'triton', got {core_kernel!r}")
        config.validate()
        self.indexer_bank = indexer_bank
        self.config = config
        self.diagnostics = diagnostics
        self.return_selected_positions = return_selected_positions
        self.record_last_scores = record_last_scores
        self.core_kernel = core_kernel
        self.schedule = build_layer_search_schedule(
            indexer_bank.layer_indices,
            group_size=config.group_size,
            warmup_full_layers=config.warmup_full_layers,
            follower_to_leader=config.follower_to_leader,
        )
        self._ephemeral_cache = CandidateCache()
        self.last_scores: dict[int, torch.Tensor] = {}
        self.last_selected_positions: dict[int, torch.LongTensor] = {}
        self.last_candidate_positions: dict[int, torch.LongTensor] = {}

    def _resolve_cache_and_req(
        self, inputs: AttentionInputs
    ) -> tuple[CandidateCache, str]:
        req = str(inputs.request_id) if inputs.request_id else "default"
        if inputs.candidate_state is not None:
            if not isinstance(inputs.candidate_state, CandidateCache):
                raise TypeError(f"Expected CandidateCache, got {type(inputs.candidate_state)}")
            return inputs.candidate_state, req
        sparse_layers = self.indexer_bank.layer_indices
        if sparse_layers and int(inputs.layer_idx) == sparse_layers[0]:
            self._ephemeral_cache.clear()
        return self._ephemeral_cache, req

    @torch.no_grad()
    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        validate_attention_inputs(inputs)
        layer_idx = int(inputs.layer_idx)
        if not self.indexer_bank.has_layer(layer_idx):
            return dense_attention_reference(
                inputs, query_chunk_size=query_chunk_size, observer=observer
            )
        if inputs.hidden_states is None:
            raise ValueError("HierarchicalSparseAttentionBackend requires inputs.hidden_states.")

        layer_indexer = self.indexer_bank.get_layer(layer_idx)
        plan = self.schedule[layer_idx]
        r = int(self.indexer_bank.config.block_size)
        b, hq, tq, _d = inputs.query.shape
        _bk, hkv, tk, _dk = inputs.key.shape
        dv = inputs.value.shape[-1]
        n_rep = hq // hkv

        logical_causal = (
            (inputs.query_positions[:, :, None] >= 0)
            & (inputs.key_positions[:, None, :] >= 0)
            & (inputs.key_positions[:, None, :] <= inputs.query_positions[:, :, None])
        )
        effective_mask = inputs.valid_mask & logical_causal

        prepared = prepare_indexer_block_state(
            inputs, layer_indexer, effective_mask, block_size=r
        )
        blk_keys = prepared.block_keys
        blk_pos = prepared.block_positions
        blk_elig_full = prepared.block_eligible_mask
        token_to_block = prepared.token_to_block
        blk_seg_ids = prepared.block_segment_ids
        is_contig = prepared.is_contiguous_blocks
        n_blk = prepared.num_blocks

        cand_cache, request_id = self._resolve_cache_and_req(inputs)
        use_triton_fast = (
            self.core_kernel == "triton"
            and self.diagnostics is None
            and observer is None
            and not inputs.return_attn_probs
            and not inputs.training
            and triton_available()
            and inputs.query.is_cuda
            and inputs.query.dtype in (torch.float32, torch.bfloat16)
        )
        if use_triton_fast:
            k_rep_t = None
            v_rep = None
        else:
            k_rep = repeat_kv(inputs.key, n_rep)
            v_rep = repeat_kv(inputs.value, n_rep)
            k_rep_t = k_rep.transpose(2, 3)

        if query_chunk_size is None or query_chunk_size <= 0 or tq <= query_chunk_size:
            chunk_bounds = [(0, tq)]
        else:
            chunk_bounds = [
                (start, min(start + query_chunk_size, tq))
                for start in range(0, tq, query_chunk_size)
            ]

        out_full = torch.empty((b, hq, tq, dv), dtype=inputs.query.dtype, device=inputs.query.device)
        attn_chunks: list[torch.Tensor] | None = [] if inputs.return_attn_probs else None
        score_chunks: list[torch.Tensor] | None = [] if self.record_last_scores else None
        pos_chunks: list[torch.Tensor] | None = [] if self.return_selected_positions else None
        cand_chunks: list[torch.Tensor] | None = [] if self.record_last_scores else None

        for start, end in chunk_bounds:
            q_chunk = inputs.query[:, :, start:end, :]
            h_chunk = inputs.hidden_states[:, start:end, :]
            q_pos_chunk = inputs.query_positions[:, start:end]
            mask_chunk = effective_mask[:, start:end, :]
            q_doc_chunk = (
                inputs.doc_ids[:, start:end] if inputs.doc_ids is not None else None
            )
            blk_elig_chunk = (
                mask_chunk if r == 1 else blk_elig_full[:, start:end, :]  # type: ignore[index]
            )

            cand_slot_idx: torch.LongTensor | None = None
            pool_blocks_chunk: torch.BoolTensor | None = None

            if plan.mode == "full":
                if n_blk > 0:
                    idx_scores = layer_indexer.score_chunk(h_chunk, q_pos_chunk, blk_keys)
                else:
                    idx_scores = torch.empty(
                        (b, end - start, 0), dtype=torch.float32, device=inputs.query.device
                    )
                sel_mask, sel_blocks_chunk, sel_pos = select_topk_blocks_from_scores(
                    idx_scores,
                    blk_pos,
                    blk_elig_chunk,
                    q_pos_chunk,
                    inputs.key_positions,
                    mask_chunk,
                    token_to_block if token_to_block is not None else inputs.key_positions,
                    self.config.token_budget,
                    r,
                    is_contiguous_blocks=is_contig,
                    return_positions=self.return_selected_positions,
                )
                kl_scores = idx_scores
                kl_mask = blk_elig_chunk

                if not plan.is_last_in_group:
                    if start == 0:
                        cand_cache.release_group(request_id, plan.group_id)
                    pool_scores = apply_mandatory_sink_priority(
                        idx_scores,
                        blk_pos,
                        blk_elig_chunk,
                        block_size=r,
                        mandatory_sink_blocks=self.config.mandatory_sink_blocks,
                    )
                    _, pool_blocks_mask, _ = select_topk_blocks_from_scores(
                        pool_scores,
                        blk_pos,
                        blk_elig_chunk,
                        q_pos_chunk,
                        inputs.key_positions,
                        mask_chunk,
                        token_to_block if token_to_block is not None else inputs.key_positions,
                        self.config.candidate_budget,
                        r,
                        is_contiguous_blocks=is_contig,
                        return_positions=False,
                    )
                    is_full_pool = bool(pool_blocks_mask.equal(blk_elig_chunk))
                    cand_pos_c, cand_seg_c = extract_candidate_pool_from_mask(
                        pool_blocks_mask, blk_pos, blk_seg_ids
                    )
                    cand_cache.put_chunk(
                        CandidatePoolEntry(
                            request_id=request_id,
                            group_id=plan.group_id,
                            leader_layer=plan.leader_layer,
                            chunk_start=start,
                            chunk_end=end,
                            block_size=r,
                            candidate_budget=self.config.candidate_budget,
                            is_full_pool=is_full_pool,
                            block_positions=cand_pos_c,
                            block_doc_ids=cand_seg_c,
                            query_positions=q_pos_chunk,
                            query_doc_ids=q_doc_chunk,
                        )
                    )
                    if cand_chunks is not None:
                        cand_chunks.append(cand_pos_c.detach().cpu())
            else:
                entry = cand_cache.get_chunk(
                    request_id=request_id,
                    group_id=plan.group_id,
                    chunk_start=start,
                    chunk_end=end,
                    query_positions=q_pos_chunk,
                    query_doc_ids=q_doc_chunk,
                    release=(self.config.release_after_group and plan.is_last_in_group),
                )
                if cand_chunks is not None:
                    cand_chunks.append(entry.block_positions.detach().cpu())

                if entry.is_full_pool:
                    pool_blocks_chunk = blk_elig_chunk
                    if n_blk > 0:
                        idx_scores = layer_indexer.score_chunk(h_chunk, q_pos_chunk, blk_keys)
                    else:
                        idx_scores = torch.empty(
                            (b, end - start, 0), dtype=torch.float32, device=inputs.query.device
                        )
                    sel_mask, sel_blocks_chunk, sel_pos = select_topk_blocks_from_scores(
                        idx_scores,
                        blk_pos,
                        blk_elig_chunk,
                        q_pos_chunk,
                        inputs.key_positions,
                        mask_chunk,
                        token_to_block if token_to_block is not None else inputs.key_positions,
                        self.config.token_budget,
                        r,
                        is_contiguous_blocks=is_contig,
                        return_positions=self.return_selected_positions,
                    )
                    kl_scores = idx_scores
                    kl_mask = blk_elig_chunk
                else:
                    cand_slot_idx, cand_elig, pool_blocks_chunk = map_candidate_pool_to_block_slots(
                        entry.block_positions,
                        entry.block_doc_ids,
                        blk_pos,
                        blk_seg_ids,
                        blk_elig_chunk,
                        block_size=r,
                        is_contiguous_blocks=is_contig,
                    )
                    cand_scores = layer_indexer.score_candidates(
                        h_chunk, q_pos_chunk, blk_keys, cand_slot_idx
                    )
                    sel_mask, sel_blocks_chunk, sel_pos = select_topk_blocks_from_candidates(
                        cand_scores,
                        cand_slot_idx,
                        entry.block_positions,
                        cand_elig,
                        blk_elig_chunk,
                        q_pos_chunk,
                        inputs.key_positions,
                        mask_chunk,
                        token_to_block,
                        self.config.token_budget,
                        r,
                        is_contiguous_blocks=is_contig,
                        return_positions=self.return_selected_positions,
                    )
                    idx_scores = cand_scores
                    kl_scores = cand_scores
                    kl_mask = cand_elig

            chunk_out, teacher_a, probs_out = run_sparse_core_chunk(
                q_chunk=q_chunk,
                k_rep_t=k_rep_t,
                v_rep=v_rep,
                scaling=inputs.scaling,
                sel_mask=sel_mask,
                mask_chunk=mask_chunk,
                q_pos_chunk=q_pos_chunk,
                key_positions=inputs.key_positions,
                layer_idx=layer_idx,
                out_dtype=inputs.query.dtype,
                dropout_p=inputs.dropout_p,
                training=inputs.training,
                return_attn_probs=inputs.return_attn_probs,
                observer=observer,
                compute_teacher=(self.diagnostics is not None),
                core_kernel=self.core_kernel,
                k_raw=inputs.key,
                v_raw=inputs.value,
                max_slots=self.config.token_budget,
            )

            if self.diagnostics is not None:
                assert teacher_a is not None
                self.diagnostics.observe_cache_stats(cand_cache)
                self.diagnostics.record_chunk(
                    layer_idx=layer_idx,
                    plan=plan,
                    kl_scores=kl_scores,
                    kl_mask=kl_mask,
                    cand_slot_idx=cand_slot_idx,
                    teacher_probs=teacher_a,
                    effective_mask=mask_chunk,
                    sel_mask=sel_mask,
                    block_eligible_mask=(None if r == 1 else blk_elig_chunk),
                    selected_blocks_mask=sel_blocks_chunk,
                    pool_blocks_mask=pool_blocks_chunk,
                    token_to_block=token_to_block,
                    is_contiguous_blocks=is_contig,
                    query_positions=q_pos_chunk,
                    key_positions=inputs.key_positions,
                )

            if score_chunks is not None:
                masked_out_scores = idx_scores.masked_fill(~kl_mask, float("-inf"))
                score_chunks.append(masked_out_scores.detach().cpu())
            if pos_chunks is not None and sel_pos is not None:
                pos_chunks.append(sel_pos)

            out_full[:, :, start:end, :] = chunk_out
            if attn_chunks is not None and probs_out is not None:
                attn_chunks.append(probs_out)

        if score_chunks is not None:
            max_s = max(s.shape[-1] for s in score_chunks)
            padded_s = [
                s
                if s.shape[-1] == max_s
                else torch.cat(
                    [
                        s,
                        torch.full(
                            (*s.shape[:-1], max_s - s.shape[-1]),
                            float("-inf"),
                            dtype=s.dtype,
                        ),
                    ],
                    dim=-1,
                )
                for s in score_chunks
            ]
            self.last_scores[layer_idx] = torch.cat(padded_s, dim=1)
        if cand_chunks is not None and cand_chunks:
            max_m = max(c.shape[-1] for c in cand_chunks)
            padded_c = [
                c
                if c.shape[-1] == max_m
                else torch.cat(
                    [c, torch.full((*c.shape[:-1], max_m - c.shape[-1]), -1, dtype=c.dtype)],
                    dim=-1,
                )
                for c in cand_chunks
            ]
            self.last_candidate_positions[layer_idx] = torch.cat(padded_c, dim=1)

        selected_positions = torch.cat(pos_chunks, dim=1) if pos_chunks is not None else None
        if selected_positions is not None and self.record_last_scores:
            self.last_selected_positions[layer_idx] = selected_positions.detach().cpu()

        return AttentionOutput(
            output=out_full,
            selected_positions=selected_positions,
            diagnostics={
                "attn_weights": torch.cat(attn_chunks, dim=2) if attn_chunks is not None else None
            },
        )
