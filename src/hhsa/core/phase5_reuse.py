"""Phase 5 Final Top-K direct reuse and teacher-free adaptive hierarchical sharing."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from hhsa.cache.candidate_cache import CandidateCache, CandidatePoolEntry
from hhsa.core.compressor import aggregate_teacher_to_blocks
from hhsa.core.contracts import AttentionInputs, AttentionOutput, validate_attention_inputs
from hhsa.core.hierarchical_indexer import (
    _expand_blocks_to_tokens,
    apply_mandatory_sink_priority,
    build_layer_search_schedule,
    extract_candidate_pool_from_mask,
    map_candidate_pool_to_block_slots,
    select_topk_blocks_from_candidates,
)
from hhsa.core.indexer import IndexerBank, TokenIndexer, compute_indexer_kl_loss
from hhsa.core.observer import AttentionObserver
from hhsa.core.selector import (
    _cap_tail_mask,
    _extract_selected_positions,
    select_topk_blocks_from_scores,
)
from hhsa.core.sparse_attention import prepare_indexer_block_state, run_sparse_core_chunk
from hhsa.kernels.torch_reference import dense_attention_reference, repeat_kv

VALID_LAYER_MODES = ("full", "reindex", "reuse")
VALID_ADAPTIVE_MODES = (
    "fixed",
    "query_drift_reuse",
    "query_drift_refresh",
    "cand_score_margin_refresh",
)


@dataclass(frozen=True)
class Phase5Config:
    """Configuration for Phase 5 Top-K direct reuse and teacher-free adaptive sharing."""

    group_size: int = 4
    candidate_budget: int = 2048
    token_budget: int = 512
    release_after_group: bool = True
    warmup_full_layers: int = 0
    mandatory_sink_blocks: int = 1
    default_follower_mode: str = "reindex"
    layer_mode_overrides: dict[int, str] | None = None
    adaptive_mode: str = "fixed"
    adaptive_threshold: float = 0.08
    adaptive_min_layer: int = 0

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
            raise ValueError(f"warmup_full_layers must be >= 0, got {self.warmup_full_layers}")
        if self.mandatory_sink_blocks < 0:
            raise ValueError(f"mandatory_sink_blocks must be >= 0, got {self.mandatory_sink_blocks}")
        if self.default_follower_mode not in ("reindex", "reuse"):
            raise ValueError(
                f"default_follower_mode must be 'reindex' or 'reuse', got {self.default_follower_mode!r}"
            )
        if self.adaptive_mode not in VALID_ADAPTIVE_MODES:
            raise ValueError(
                f"adaptive_mode must be one of {VALID_ADAPTIVE_MODES}, got {self.adaptive_mode!r}"
            )
        if self.adaptive_min_layer < 0:
            raise ValueError(f"adaptive_min_layer must be >= 0, got {self.adaptive_min_layer}")
        if self.layer_mode_overrides is not None:
            for lid, mode in self.layer_mode_overrides.items():
                if mode not in VALID_LAYER_MODES:
                    raise ValueError(
                        f"layer_mode_overrides[{lid}] must be in {VALID_LAYER_MODES}, got {mode!r}"
                    )


@dataclass(frozen=True)
class Phase5LayerPlan:
    """Per-layer schedule linking Phase 4 group ownership with Phase 5 base execution mode."""

    layer_idx: int
    group_id: int
    base_mode: str
    leader_layer: int
    is_leader: bool
    is_last_in_group: bool


def build_phase5_schedule(
    sparse_layers: Iterable[int],
    config: Phase5Config,
) -> dict[int, Phase5LayerPlan]:
    """Build deterministic per-layer schedule for Phase 5 reuse & adaptive sharing."""
    config.validate()
    base_sched = build_layer_search_schedule(
        sparse_layers,
        config.group_size,
        warmup_full_layers=config.warmup_full_layers,
    )
    overrides = {int(k): str(v) for k, v in (config.layer_mode_overrides or {}).items()}
    plans: dict[int, Phase5LayerPlan] = {}
    for lid, bplan in base_sched.items():
        is_leader = bplan.mode == "full"
        if lid in overrides:
            mode = overrides[lid]
            if is_leader and mode != "full":
                raise ValueError(
                    f"Group/warmup leader layer {lid} cannot be overridden to {mode!r}; must remain 'full'."
                )
        else:
            mode = "full" if is_leader else config.default_follower_mode
        plans[lid] = Phase5LayerPlan(
            layer_idx=lid,
            group_id=bplan.group_id,
            base_mode=mode,
            leader_layer=bplan.leader_layer,
            is_leader=is_leader,
            is_last_in_group=bplan.is_last_in_group,
        )
    return plans


@torch.no_grad()
def _expand_selected_blocks_to_mask(
    selected_blocks: torch.BoolTensor,
    block_eligible_mask: torch.BoolTensor,
    query_positions: torch.LongTensor,
    key_positions: torch.LongTensor,
    effective_mask: torch.BoolTensor,
    token_to_block: torch.LongTensor | None,
    *,
    token_budget: int,
    block_size: int,
    is_contiguous_blocks: bool,
    return_positions: bool,
) -> tuple[torch.BoolTensor, torch.BoolTensor, torch.LongTensor | None]:
    """Expand `[B, Tq_c, N_blk]` boolean block mask into causal token selection mask."""
    b, tq_c, tk = effective_mask.shape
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
    clean_blks = selected_blocks & block_eligible_mask

    if r == 1:
        sel_mask = torch.where(dense_override, effective_mask, clean_blks & effective_mask)
    else:
        q_blk = torch.div(query_positions, r, rounding_mode="floor")
        k_blk = torch.div(key_positions, r, rounding_mode="floor")
        tail_mask = effective_mask & (k_blk[:, None, :] == q_blk[:, :, None])
        tail_mask = _cap_tail_mask(tail_mask, key_positions, token_budget)
        comp_valid = effective_mask & (k_blk[:, None, :] < q_blk[:, :, None])
        comp_sel = (
            _expand_blocks_to_tokens(
                clean_blks,
                tk=tk,
                block_size=r,
                token_to_block=token_to_block,
                is_contiguous_blocks=is_contiguous_blocks,
            )
            & comp_valid
        )
        sel_mask = torch.where(dense_override, effective_mask, tail_mask | comp_sel)

    sel_blocks_out = torch.where(dense_override, block_eligible_mask, clean_blks)
    sel_pos = (
        _extract_selected_positions(sel_mask, key_positions, token_budget)
        if return_positions
        else None
    )
    return sel_mask, sel_blocks_out, sel_pos


def _score_chunk_subset(
    layer_indexer: TokenIndexer,
    h_chunk: torch.Tensor,
    q_pos_chunk: torch.LongTensor,
    blk_keys: torch.Tensor,
    active_mask: torch.BoolTensor,
) -> torch.Tensor:
    b, tq_c, _ = h_chunk.shape
    n_blk = blk_keys.shape[2]
    if n_blk == 0:
        return torch.empty((b, tq_c, 0), dtype=torch.float32, device=h_chunk.device)
    if bool(active_mask.all().item()):
        return layer_indexer.score_chunk(h_chunk, q_pos_chunk, blk_keys)
    out = torch.full((b, tq_c, n_blk), float("-inf"), dtype=torch.float32, device=h_chunk.device)
    if not bool(active_mask.any().item()):
        return out
    for bi in range(b):
        rmask = active_mask[bi]
        if bool(rmask.any().item()):
            idx = torch.nonzero(rmask, as_tuple=False).squeeze(-1)
            out[bi, idx] = layer_indexer.score_chunk(
                h_chunk[bi : bi + 1, idx, :],
                q_pos_chunk[bi : bi + 1, idx],
                blk_keys[bi : bi + 1],
            )[0]
    return out


def _score_candidates_subset(
    layer_indexer: TokenIndexer,
    h_chunk: torch.Tensor,
    q_pos_chunk: torch.LongTensor,
    blk_keys: torch.Tensor,
    cand_slot_idx: torch.LongTensor,
    active_mask: torch.BoolTensor,
) -> torch.Tensor:
    b, tq_c, m = cand_slot_idx.shape
    if m == 0 or blk_keys.shape[2] == 0:
        return torch.zeros((b, tq_c, m), dtype=torch.float32, device=h_chunk.device)
    if bool(active_mask.all().item()):
        return layer_indexer.score_candidates(h_chunk, q_pos_chunk, blk_keys, cand_slot_idx)
    out = torch.full((b, tq_c, m), float("-inf"), dtype=torch.float32, device=h_chunk.device)
    if not bool(active_mask.any().item()):
        return out
    for bi in range(b):
        rmask = active_mask[bi]
        if bool(rmask.any().item()):
            idx = torch.nonzero(rmask, as_tuple=False).squeeze(-1)
            out[bi, idx] = layer_indexer.score_candidates(
                h_chunk[bi : bi + 1, idx, :],
                q_pos_chunk[bi : bi + 1, idx],
                blk_keys[bi : bi + 1],
                cand_slot_idx[bi : bi + 1, idx, :],
            )[0]
    return out


@torch.no_grad()
def _compute_n_blocks_q(
    query_positions: torch.LongTensor,
    key_positions: torch.LongTensor,
    effective_mask: torch.BoolTensor,
    *,
    token_budget: int,
    block_size: int,
) -> torch.LongTensor:
    r = max(1, int(block_size))
    if r == 1:
        b, tq_c, _ = effective_mask.shape
        return torch.full((b, tq_c), max(0, int(token_budget)), dtype=torch.long, device=effective_mask.device)
    q_blk = torch.div(query_positions, r, rounding_mode="floor")
    k_blk = torch.div(key_positions, r, rounding_mode="floor")
    tail_mask = effective_mask & (k_blk[:, None, :] == q_blk[:, :, None])
    tail_mask = _cap_tail_mask(tail_mask, key_positions, token_budget)
    tail_count = tail_mask.sum(dim=-1)
    return (int(token_budget) - tail_count).clamp_min(0) // r


@torch.no_grad()
def _compute_candidate_margin(
    cand_scores: torch.Tensor,
    cand_elig: torch.BoolTensor,
    n_blocks_q: torch.LongTensor,
) -> torch.Tensor:
    """Teacher-free normalized Top-K margin `(mean_topK - mean_rest) / max(|mean_topK|, 1e-6)`."""
    b, tq_c, m = cand_scores.shape
    device = cand_scores.device
    if m == 0:
        return torch.ones((b, tq_c), dtype=torch.float32, device=device)

    valid_cnt = cand_elig.sum(dim=-1)
    max_take = int(torch.minimum(n_blocks_q, valid_cnt).max().item())
    if max_take <= 0:
        return torch.ones((b, tq_c), dtype=torch.float32, device=device)

    k_top = min(max_take, m)
    row_k = torch.minimum(n_blocks_q, valid_cnt).clamp(min=0, max=k_top)
    masked = cand_scores.detach().to(torch.float32).masked_fill(~cand_elig, float("-inf"))
    top_vals, _ = torch.topk(masked, k=k_top, dim=-1)
    ranks = torch.arange(k_top, device=device, dtype=torch.long).view(1, 1, k_top)
    in_topk = (ranks < row_k.unsqueeze(-1)) & torch.isfinite(top_vals)

    sum_topk = torch.where(in_topk, top_vals, torch.zeros_like(top_vals)).sum(dim=-1)
    cnt_topk = in_topk.sum(dim=-1)
    mean_topk = sum_topk / cnt_topk.clamp_min(1).to(torch.float32)

    sum_all = torch.where(cand_elig, cand_scores.detach().to(torch.float32), 0.0).sum(dim=-1)
    sum_rest = sum_all - sum_topk
    cnt_rest = valid_cnt - cnt_topk
    mean_rest = torch.where(
        cnt_rest > 0,
        sum_rest / cnt_rest.clamp_min(1).to(torch.float32),
        mean_topk,
    )
    denom = mean_topk.abs().clamp_min(1e-6)
    margin = torch.where(
        (cnt_topk > 0) & (cnt_rest > 0),
        (mean_topk - mean_rest) / denom,
        torch.ones_like(mean_topk),
    )
    return margin


def _merge_candidate_rows(
    existing_pos: torch.LongTensor,
    existing_doc: torch.LongTensor | None,
    ref_pos: torch.LongTensor,
    ref_doc: torch.LongTensor | None,
    refresh_mask: torch.BoolTensor,
) -> tuple[torch.LongTensor, torch.LongTensor | None]:
    m_cur = existing_pos.shape[-1]
    m_ref = ref_pos.shape[-1]
    m_max = max(m_cur, m_ref)

    def _pad(t: torch.LongTensor, target: int) -> torch.LongTensor:
        if t.shape[-1] == target:
            return t
        pad = torch.full((*t.shape[:-1], target - t.shape[-1]), -1, dtype=t.dtype, device=t.device)
        return torch.cat([t, pad], dim=-1)

    ex_p = _pad(existing_pos, m_max)
    rf_p = _pad(ref_pos, m_max)
    merged_pos = torch.where(refresh_mask.unsqueeze(-1), rf_p, ex_p)
    if existing_doc is None and ref_doc is None:
        return merged_pos, None
    b, tq_c, _ = merged_pos.shape
    ex_d = _pad(
        existing_doc if existing_doc is not None else torch.full((b, tq_c, m_cur), -1, dtype=torch.long, device=ex_p.device),
        m_max,
    )
    rf_d = _pad(
        ref_doc if ref_doc is not None else torch.full((b, tq_c, m_ref), -1, dtype=torch.long, device=ex_p.device),
        m_max,
    )
    merged_doc = torch.where(refresh_mask.unsqueeze(-1), rf_d, ex_d)
    return merged_pos, merged_doc


@dataclass
class _Phase5LayerStats:
    base_mode: str
    group_id: int
    query_count: int = 0
    eligible_count: int = 0
    active_kl_count: int = 0
    kl_sum: float = 0.0
    full_eligible_count: int = 0
    reindex_eligible_count: int = 0
    reuse_eligible_count: int = 0
    refresh_eligible_count: int = 0
    mass_recall_sum: float = 0.0
    mass_recall_eligible_sum: float = 0.0
    candidate_recall_eligible_sum: float = 0.0
    token_oracle_recall_eligible_sum: float = 0.0
    raw_scored_candidates_sum: float = 0.0
    raw_scored_candidates_eligible_sum: float = 0.0
    decision_scalar_ops_eligible_sum: float = 0.0
    decision_block_equiv_eligible_sum: float = 0.0
    net_scored_targets_eligible_sum: float = 0.0
    independent_block_candidates_eligible_sum: float = 0.0
    token_level_candidates_eligible_sum: float = 0.0
    effective_tokens_sum: float = 0.0
    effective_tokens_eligible_sum: float = 0.0
    effective_tokens_min: int | None = None
    effective_tokens_max: int | None = None
    elig_mass_chunks: list[np.ndarray] = field(default_factory=list)
    elig_cand_chunks: list[np.ndarray] = field(default_factory=list)
    elig_tok_cand_chunks: list[np.ndarray] = field(default_factory=list)


class Phase5EvalDiagnostics:
    """Device-reduced accumulator for Phase 5 reuse/adaptive quality, rates, and net search ops."""

    def __init__(
        self,
        *,
        token_budget: int,
        candidate_budget: int,
        group_size: int,
        block_size: int = 4,
        teacher_pool: str = "sum",
        adaptive_mode: str = "fixed",
        adaptive_threshold: float = 0.08,
        warmup_full_layers: int = 0,
        mandatory_sink_blocks: int = 1,
        collect_quantiles: bool = True,
    ) -> None:
        self.token_budget = int(token_budget)
        self.candidate_budget = int(candidate_budget)
        self.group_size = int(group_size)
        self.block_size = int(block_size)
        self.teacher_pool = str(teacher_pool)
        self.adaptive_mode = str(adaptive_mode)
        self.adaptive_threshold = float(adaptive_threshold)
        self.warmup_full_layers = int(warmup_full_layers)
        self.mandatory_sink_blocks = int(mandatory_sink_blocks)
        self.collect_quantiles = collect_quantiles
        self._layers: dict[int, _Phase5LayerStats] = {}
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
        plan: Phase5LayerPlan,
        exec_code: torch.LongTensor,
        raw_scored_candidates: torch.Tensor,
        decision_scalar_ops: torch.Tensor,
        indexer_block_dim: int,
        kl_sum_val: float,
        active_kl_count: int,
        teacher_probs: torch.Tensor,
        effective_mask: torch.BoolTensor,
        sel_mask: torch.BoolTensor,
        block_eligible_mask: torch.BoolTensor | None,
        selected_blocks_mask: torch.BoolTensor | None,
        token_to_block: torch.LongTensor | None,
        is_contiguous_blocks: bool,
        query_positions: torch.LongTensor,
        key_positions: torch.LongTensor,
    ) -> None:
        """Record one query chunk's diagnostics (`exec_code`: 0=full, 1=reindex, 2=reuse, 3=refresh)."""
        b, tq_c, tk = effective_mask.shape
        device = effective_mask.device
        valid_queries = effective_mask.any(dim=-1)
        if not bool(valid_queries.any().item()):
            return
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
            tok_cand_rec = torch.zeros((b, tq_c), dtype=torch.float32, device=device)

        if self.block_size <= 1 or block_eligible_mask is None:
            ind_blk_cnt = num_valid
            cand_rec = tok_cand_rec
        else:
            ind_blk_cnt = block_eligible_mask.sum(dim=-1)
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

        vq = valid_queries
        m_all = mass_rec[vq].detach().cpu()
        e_all = eff_tok[vq].detach().cpu()
        nv_all = num_valid[vq].detach().cpu()
        c_all = cand_rec[vq].detach().cpu()
        tc_all = tok_cand_rec[vq].detach().cpu()
        rsc_all = raw_scored_candidates.to(torch.float32)[vq].detach().cpu()
        dop_all = decision_scalar_ops.to(torch.float32)[vq].detach().cpu()
        ib_all = ind_blk_cnt.to(torch.float32)[vq].detach().cpu()
        ec_all = exec_code[vq].detach().cpu()

        blk_equiv_all = dop_all / float(max(1, indexer_block_dim))
        net_all = rsc_all + blk_equiv_all

        stats = self._layers.get(layer_idx)
        if stats is None:
            stats = _Phase5LayerStats(base_mode=plan.base_mode, group_id=plan.group_id)
            self._layers[layer_idx] = stats

        stats.query_count += int(m_all.numel())
        stats.active_kl_count += int(active_kl_count)
        stats.kl_sum += float(kl_sum_val)
        stats.mass_recall_sum += float(m_all.sum().item())
        stats.effective_tokens_sum += float(e_all.sum().item())
        stats.raw_scored_candidates_sum += float(rsc_all.sum().item())

        cur_min = int(e_all.min().item())
        cur_max = int(e_all.max().item())
        stats.effective_tokens_min = (
            cur_min if stats.effective_tokens_min is None else min(stats.effective_tokens_min, cur_min)
        )
        stats.effective_tokens_max = (
            cur_max if stats.effective_tokens_max is None else max(stats.effective_tokens_max, cur_max)
        )

        elig = nv_all >= self.token_budget
        if bool(elig.any().item()):
            m_el = m_all[elig]
            c_el = c_all[elig]
            tc_el = tc_all[elig]
            e_el = e_all[elig]
            rsc_el = rsc_all[elig]
            dop_el = dop_all[elig]
            beq_el = blk_equiv_all[elig]
            net_el = net_all[elig]
            ib_el = ib_all[elig]
            nv_el = nv_all[elig]
            ec_el = ec_all[elig]

            stats.eligible_count += int(m_el.numel())
            stats.full_eligible_count += int((ec_el == 0).sum().item())
            stats.reindex_eligible_count += int((ec_el == 1).sum().item())
            stats.reuse_eligible_count += int((ec_el == 2).sum().item())
            stats.refresh_eligible_count += int((ec_el == 3).sum().item())

            stats.mass_recall_eligible_sum += float(m_el.sum().item())
            stats.candidate_recall_eligible_sum += float(c_el.sum().item())
            stats.token_oracle_recall_eligible_sum += float(tc_el.sum().item())
            stats.effective_tokens_eligible_sum += float(e_el.sum().item())
            stats.raw_scored_candidates_eligible_sum += float(rsc_el.sum().item())
            stats.decision_scalar_ops_eligible_sum += float(dop_el.sum().item())
            stats.decision_block_equiv_eligible_sum += float(beq_el.sum().item())
            stats.net_scored_targets_eligible_sum += float(net_el.sum().item())
            stats.independent_block_candidates_eligible_sum += float(ib_el.sum().item())
            stats.token_level_candidates_eligible_sum += float(nv_el.sum().item())

            if self.collect_quantiles:
                stats.elig_mass_chunks.append(m_el.numpy().astype(np.float32, copy=False))
                stats.elig_cand_chunks.append(c_el.numpy().astype(np.float32, copy=False))
                stats.elig_tok_cand_chunks.append(tc_el.numpy().astype(np.float32, copy=False))

    def _aggregate_layers(self, items: list[_Phase5LayerStats]) -> dict[str, Any] | None:
        tot_q = sum(s.query_count for s in items)
        if tot_q == 0:
            return None
        tot_el = sum(s.eligible_count for s in items)
        tot_kl_cnt = sum(s.active_kl_count for s in items)
        tot_kl = sum(s.kl_sum for s in items)

        tot_full = sum(s.full_eligible_count for s in items)
        tot_reidx = sum(s.reindex_eligible_count for s in items)
        tot_reuse = sum(s.reuse_eligible_count for s in items)
        tot_ref = sum(s.refresh_eligible_count for s in items)

        tot_mr = sum(s.mass_recall_sum for s in items)
        tot_mr_el = sum(s.mass_recall_eligible_sum for s in items)
        tot_cr_el = sum(s.candidate_recall_eligible_sum for s in items)
        tot_tcr_el = sum(s.token_oracle_recall_eligible_sum for s in items)
        tot_rsc = sum(s.raw_scored_candidates_sum for s in items)
        tot_rsc_el = sum(s.raw_scored_candidates_eligible_sum for s in items)
        tot_dop_el = sum(s.decision_scalar_ops_eligible_sum for s in items)
        tot_beq_el = sum(s.decision_block_equiv_eligible_sum for s in items)
        tot_net_el = sum(s.net_scored_targets_eligible_sum for s in items)
        tot_ib_el = sum(s.independent_block_candidates_eligible_sum for s in items)
        tot_nv_el = sum(s.token_level_candidates_eligible_sum for s in items)
        tot_eff = sum(s.effective_tokens_sum for s in items)
        tot_eff_el = sum(s.effective_tokens_eligible_sum for s in items)

        mins = [s.effective_tokens_min for s in items if s.effective_tokens_min is not None]
        maxs = [s.effective_tokens_max for s in items if s.effective_tokens_max is not None]

        def _p05(chunks: list[np.ndarray]) -> float | None:
            if not self.collect_quantiles or not chunks:
                return None
            return float(np.percentile(np.concatenate(chunks), 5))

        rsc_el_mean = (tot_rsc_el / tot_el) if tot_el > 0 else None
        net_el_mean = (tot_net_el / tot_el) if tot_el > 0 else None
        ib_el_mean = (tot_ib_el / tot_el) if tot_el > 0 else None
        nv_el_mean = (tot_nv_el / tot_el) if tot_el > 0 else None

        return {
            "layer_count": len(items),
            "query_count": tot_q,
            "eligible_count": tot_el,
            "active_kl_count": tot_kl_cnt,
            "kl_mean": (tot_kl / tot_kl_cnt) if tot_kl_cnt > 0 else None,
            "full_rate_eligible": (tot_full / tot_el) if tot_el > 0 else None,
            "reindex_rate_eligible": (tot_reidx / tot_el) if tot_el > 0 else None,
            "reuse_rate_eligible": (tot_reuse / tot_el) if tot_el > 0 else None,
            "refresh_rate_eligible": (tot_ref / tot_el) if tot_el > 0 else None,
            "mass_recall_all_mean": tot_mr / tot_q,
            "mass_recall_eligible_mean": (tot_mr_el / tot_el) if tot_el > 0 else None,
            "mass_recall_eligible_p05": _p05([c for s in items for c in s.elig_mass_chunks]),
            "candidate_recall_eligible_mean": (tot_cr_el / tot_el) if tot_el > 0 else None,
            "candidate_recall_eligible_p05": _p05([c for s in items for c in s.elig_cand_chunks]),
            "token_oracle_recall_eligible_mean": (tot_tcr_el / tot_el) if tot_el > 0 else None,
            "token_oracle_recall_eligible_p05": _p05(
                [c for s in items for c in s.elig_tok_cand_chunks]
            ),
            "scored_candidates_mean": tot_rsc / tot_q,
            "scored_candidates_eligible_mean": rsc_el_mean,
            "raw_scored_candidates_eligible_mean": rsc_el_mean,
            "decision_scalar_ops_eligible_mean": (tot_dop_el / tot_el) if tot_el > 0 else None,
            "decision_block_equiv_eligible_mean": (tot_beq_el / tot_el) if tot_el > 0 else None,
            "net_scored_targets_eligible_mean": net_el_mean,
            "independent_block_candidates_eligible_mean": ib_el_mean,
            "token_level_candidates_eligible_mean": nv_el_mean,
            "score_target_reduction_vs_qsa_raw": (
                (ib_el_mean / rsc_el_mean) if (ib_el_mean and rsc_el_mean and rsc_el_mean > 0) else None
            ),
            "score_target_reduction_vs_qsa": (
                (ib_el_mean / net_el_mean) if (ib_el_mean and net_el_mean and net_el_mean > 0) else None
            ),
            "score_target_reduction_vs_r1": (
                (nv_el_mean / net_el_mean) if (nv_el_mean and net_el_mean and net_el_mean > 0) else None
            ),
            "total_scored_candidates": int(round(tot_rsc)),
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
            entry["base_mode"] = s.base_mode
            entry["group_id"] = s.group_id
            per_layer[str(lid)] = entry

        follower_items = [s for s in ordered if s.base_mode != "full"]
        return {
            "token_budget": self.token_budget,
            "candidate_budget": self.candidate_budget,
            "group_size": self.group_size,
            "warmup_full_layers": self.warmup_full_layers,
            "mandatory_sink_blocks": self.mandatory_sink_blocks,
            "block_size": self.block_size,
            "teacher_pool": self.teacher_pool,
            "adaptive_mode": self.adaptive_mode,
            "adaptive_threshold": self.adaptive_threshold,
            "candidate_cache_peak_bytes": self.candidate_cache_peak_bytes,
            "candidate_cache_end_bytes": self.candidate_cache_end_bytes,
            "global": self._aggregate_layers(ordered),
            "follower_layers": self._aggregate_layers(follower_items),
            "layers": per_layer,
        }


class Phase5ReuseBackend:
    """Adapter backend implementing Phase 5 Top-K reuse and teacher-free adaptive sharing.

    Strictly forbids accessing Oracle dense teacher probabilities at inference time:
    adaptive gates inspect only causal Indexer candidate scores or unit-normalized query
    hidden states. Uses `CandidateCache` with full per-request/query/doc isolation and
    group release (`candidate_cache_end_bytes == 0`).
    """

    def __init__(
        self,
        indexer_bank: IndexerBank,
        config: Phase5Config,
        *,
        diagnostics: Phase5EvalDiagnostics | None = None,
        return_selected_positions: bool = False,
        record_last_scores: bool = False,
    ) -> None:
        config.validate()
        self.indexer_bank = indexer_bank
        self.config = config
        self.schedule = build_phase5_schedule(indexer_bank.layer_indices, config)
        self.diagnostics = diagnostics
        self.return_selected_positions = return_selected_positions
        self.record_last_scores = record_last_scores
        self._ephemeral_cache: CandidateCache | None = None
        self.last_exec_codes: dict[int, torch.LongTensor] = {}
        self.last_selected_positions: dict[int, torch.LongTensor] = {}

    def _resolve_cache_and_req(self, inputs: AttentionInputs) -> tuple[CandidateCache, str]:
        req_id = str(inputs.request_id) if inputs.request_id else "default"
        if inputs.candidate_state is not None:
            if not isinstance(inputs.candidate_state, CandidateCache):
                raise TypeError(f"Expected CandidateCache, got {type(inputs.candidate_state)}")
            return inputs.candidate_state, req_id
        if self._ephemeral_cache is None:
            self._ephemeral_cache = CandidateCache()
        sparse_layers = self.indexer_bank.layer_indices
        if sparse_layers and int(inputs.layer_idx) == sparse_layers[0]:
            self._ephemeral_cache.clear()
        return self._ephemeral_cache, req_id

    @torch.no_grad()
    def _compute_mixed_kl(
        self,
        *,
        teacher_probs: torch.Tensor,
        mask_chunk: torch.BoolTensor,
        q_pos_chunk: torch.LongTensor,
        key_positions: torch.LongTensor,
        blk_elig_chunk: torch.BoolTensor,
        token_to_block: torch.LongTensor | None,
        is_contiguous_blocks: bool,
        full_scores: torch.Tensor | None,
        full_active: torch.BoolTensor,
        cand_scores: torch.Tensor | None,
        cand_slot_idx: torch.LongTensor | None,
        cand_elig: torch.BoolTensor | None,
        reidx_active: torch.BoolTensor,
    ) -> tuple[float, int]:
        r = max(1, int(self.indexer_bank.config.block_size))
        pool = str(self.indexer_bank.config.teacher_pool)
        has_full = full_scores is not None and bool(full_active.any().item())
        has_reidx = (
            cand_scores is not None
            and cand_slot_idx is not None
            and cand_elig is not None
            and bool(reidx_active.any().item())
        )
        if not has_full and not has_reidx:
            return 0.0, 0

        teacher_fp32 = teacher_probs.to(torch.float32)
        if r <= 1:
            teacher_blk = teacher_fp32
        else:
            q_blk = torch.div(q_pos_chunk, r, rounding_mode="floor")
            k_blk = torch.div(key_positions, r, rounding_mode="floor")
            comp_valid = mask_chunk & (k_blk[:, None, :] < q_blk[:, :, None])
            assert token_to_block is not None
            teacher_blk = aggregate_teacher_to_blocks(
                teacher_fp32,
                comp_valid,
                token_to_block,
                blk_elig_chunk.shape[-1],
                blk_elig_chunk,
                block_size=r,
                is_contiguous=is_contiguous_blocks,
                mode=pool,
            )

        kl_total = 0.0
        cnt_total = 0
        if has_full:
            assert full_scores is not None
            f_mask = blk_elig_chunk & full_active.unsqueeze(-1)
            kl_f, cnt_f = compute_indexer_kl_loss(full_scores, teacher_blk, f_mask)
            kl_total += float(kl_f.detach().item())
            cnt_total += int(cnt_f)
        if has_reidx:
            assert cand_scores is not None and cand_slot_idx is not None and cand_elig is not None
            r_mask = cand_elig & reidx_active.unsqueeze(-1)
            t_cand = (
                torch.gather(teacher_blk, dim=-1, index=cand_slot_idx.clamp_min(0))
                if teacher_blk.shape[-1] > 0
                else torch.zeros_like(cand_scores, dtype=torch.float32)
            )
            kl_r, cnt_r = compute_indexer_kl_loss(cand_scores, t_cand, r_mask)
            kl_total += float(kl_r.detach().item())
            cnt_total += int(cnt_r)
        return kl_total, cnt_total

    def forward(
        self,
        inputs: AttentionInputs,
        *,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        return self.__call__(inputs, query_chunk_size=query_chunk_size, observer=observer)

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
            raise ValueError("Phase5ReuseBackend requires inputs.hidden_states.")

        layer_indexer = self.indexer_bank.get_layer(layer_idx)
        plan = self.schedule[layer_idx]
        r = max(1, int(self.indexer_bank.config.block_size))
        idx_block_dim = int(layer_indexer.config.num_q_heads * layer_indexer.config.head_dim)
        b, hq, tq, _d = inputs.query.shape
        _bk, hkv, _tk, _dk = inputs.key.shape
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

        need_q_repr = self.config.adaptive_mode in ("query_drift_reuse", "query_drift_refresh")
        out_full = torch.empty((b, hq, tq, dv), dtype=inputs.query.dtype, device=inputs.query.device)
        attn_chunks: list[torch.Tensor] | None = [] if inputs.return_attn_probs else None
        pos_chunks: list[torch.Tensor] | None = [] if self.return_selected_positions else None
        exec_chunks: list[torch.LongTensor] | None = [] if self.record_last_scores else None

        for start, end in chunk_bounds:
            q_chunk = inputs.query[:, :, start:end, :]
            h_chunk = inputs.hidden_states[:, start:end, :]
            q_pos_chunk = inputs.query_positions[:, start:end]
            mask_chunk = effective_mask[:, start:end, :]
            q_doc_chunk = inputs.doc_ids[:, start:end] if inputs.doc_ids is not None else None
            blk_elig_chunk = mask_chunk if r == 1 else blk_elig_full[:, start:end, :]
            tqc = end - start
            dev = inputs.query.device

            q_norm_cur = (
                F.normalize(h_chunk.detach().to(torch.float32), dim=-1, eps=1e-6)
                if need_q_repr
                else None
            )
            num_valid = mask_chunk.sum(dim=-1)
            ind_blk_cnt = (
                num_valid if r == 1 else blk_elig_chunk.sum(dim=-1)
            ).to(torch.float32)

            exec_code = torch.zeros((b, tqc), dtype=torch.long, device=dev)
            raw_scored = torch.zeros((b, tqc), dtype=torch.float32, device=dev)
            dec_scalar_ops = torch.zeros((b, tqc), dtype=torch.float32, device=dev)

            full_scores_kl: torch.Tensor | None = None
            full_active_kl = torch.zeros((b, tqc), dtype=torch.bool, device=dev)
            cand_scores_kl: torch.Tensor | None = None
            cand_slot_kl: torch.LongTensor | None = None
            cand_elig_kl: torch.BoolTensor | None = None
            reidx_active_kl = torch.zeros((b, tqc), dtype=torch.bool, device=dev)

            if plan.is_leader or plan.base_mode == "full":
                idx_scores = (
                    layer_indexer.score_chunk(h_chunk, q_pos_chunk, blk_keys)
                    if n_blk > 0
                    else torch.empty((b, tqc, 0), dtype=torch.float32, device=dev)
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
                exec_code.fill_(0)
                raw_scored = ind_blk_cnt
                full_scores_kl = idx_scores
                full_active_kl.fill_(True)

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
                    psel_pos_c, psel_seg_c = extract_candidate_pool_from_mask(
                        sel_blocks_chunk, blk_pos, blk_seg_ids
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
                            prev_sel_block_positions=psel_pos_c,
                            prev_sel_block_doc_ids=psel_seg_c,
                            prev_q_repr=q_norm_cur,
                            leader_q_repr=q_norm_cur,
                        )
                    )
                elif self.config.release_after_group and not plan.is_leader and end == tq:
                    cand_cache.release_group(request_id, plan.group_id)
            else:
                release_now = bool(self.config.release_after_group and plan.is_last_in_group)
                entry = cand_cache.get_chunk(
                    request_id=request_id,
                    group_id=plan.group_id,
                    chunk_start=start,
                    chunk_end=end,
                    query_positions=q_pos_chunk,
                    query_doc_ids=q_doc_chunk,
                    release=release_now,
                )
                eff_adaptive = (
                    self.config.adaptive_mode
                    if plan.layer_idx >= self.config.adaptive_min_layer
                    else "fixed"
                )
                new_cand_pos = entry.block_positions.to(device=dev)
                new_cand_doc = (
                    entry.block_doc_ids.to(device=dev) if entry.block_doc_ids is not None else None
                )
                new_is_full = entry.is_full_pool
                new_leader_q = (
                    entry.leader_q_repr.to(device=dev) if entry.leader_q_repr is not None else None
                )

                if eff_adaptive == "fixed" and plan.base_mode == "reuse":
                    if entry.prev_sel_block_positions is not None:
                        _, _, reused_blks = map_candidate_pool_to_block_slots(
                            entry.prev_sel_block_positions,
                            entry.prev_sel_block_doc_ids,
                            blk_pos,
                            blk_seg_ids,
                            blk_elig_chunk,
                            block_size=r,
                            is_contiguous_blocks=is_contig,
                        )
                    else:
                        reused_blks = torch.zeros_like(blk_elig_chunk, dtype=torch.bool)
                    sel_mask, sel_blocks_chunk, sel_pos = _expand_selected_blocks_to_mask(
                        reused_blks,
                        blk_elig_chunk,
                        q_pos_chunk,
                        inputs.key_positions,
                        mask_chunk,
                        token_to_block,
                        token_budget=self.config.token_budget,
                        block_size=r,
                        is_contiguous_blocks=is_contig,
                        return_positions=self.return_selected_positions,
                    )
                    exec_code.fill_(2)

                elif eff_adaptive == "fixed" and plan.base_mode == "reindex":
                    if entry.is_full_pool:
                        idx_scores = (
                            layer_indexer.score_chunk(h_chunk, q_pos_chunk, blk_keys)
                            if n_blk > 0
                            else torch.empty((b, tqc, 0), dtype=torch.float32, device=dev)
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
                        exec_code.fill_(1)
                        raw_scored = ind_blk_cnt
                        full_scores_kl = idx_scores
                        full_active_kl.fill_(True)
                    else:
                        c_slot, c_elig, pool_blks = map_candidate_pool_to_block_slots(
                            entry.block_positions,
                            entry.block_doc_ids,
                            blk_pos,
                            blk_seg_ids,
                            blk_elig_chunk,
                            block_size=r,
                            is_contiguous_blocks=is_contig,
                        )
                        c_scores = layer_indexer.score_candidates(
                            h_chunk, q_pos_chunk, blk_keys, c_slot
                        )
                        sel_mask, sel_blocks_chunk, sel_pos = select_topk_blocks_from_candidates(
                            c_scores,
                            c_slot,
                            entry.block_positions,
                            c_elig,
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
                        exec_code.fill_(1)
                        raw_scored = pool_blks.sum(dim=-1).to(torch.float32)
                        cand_scores_kl = c_scores
                        cand_slot_kl = c_slot
                        cand_elig_kl = c_elig
                        reidx_active_kl.fill_(True)

                elif eff_adaptive == "query_drift_reuse":
                    assert q_norm_cur is not None
                    has_prev = (
                        entry.prev_sel_block_positions is not None
                        and entry.prev_q_repr is not None
                        and plan.base_mode != "full"
                    )
                    if has_prev:
                        assert entry.prev_q_repr is not None
                        prev_q = entry.prev_q_repr.to(device=dev, dtype=torch.float32)
                        drift = 1.0 - (q_norm_cur * prev_q).sum(dim=-1)
                        reuse_q = (drift <= self.config.adaptive_threshold) & mask_chunk.any(dim=-1)
                        dec_scalar_ops.fill_(float(3 * h_chunk.shape[-1]))
                    else:
                        reuse_q = torch.zeros((b, tqc), dtype=torch.bool, device=dev)

                    _, _, reused_blks = (
                        map_candidate_pool_to_block_slots(
                            entry.prev_sel_block_positions,
                            entry.prev_sel_block_doc_ids,
                            blk_pos,
                            blk_seg_ids,
                            blk_elig_chunk,
                            block_size=r,
                            is_contiguous_blocks=is_contig,
                        )
                        if (entry.prev_sel_block_positions is not None and bool(reuse_q.any().item()))
                        else (None, None, torch.zeros_like(blk_elig_chunk, dtype=torch.bool))
                    )
                    reidx_q = (~reuse_q) & mask_chunk.any(dim=-1)
                    reidx_blks = torch.zeros_like(blk_elig_chunk, dtype=torch.bool)
                    if bool(reidx_q.any().item()):
                        if entry.is_full_pool:
                            f_sub = _score_chunk_subset(
                                layer_indexer, h_chunk, q_pos_chunk, blk_keys, reidx_q
                            )
                            _, reidx_blks, _ = select_topk_blocks_from_scores(
                                f_sub,
                                blk_pos,
                                blk_elig_chunk,
                                q_pos_chunk,
                                inputs.key_positions,
                                mask_chunk,
                                token_to_block if token_to_block is not None else inputs.key_positions,
                                self.config.token_budget,
                                r,
                                is_contiguous_blocks=is_contig,
                                return_positions=False,
                            )
                            raw_scored = torch.where(reidx_q, ind_blk_cnt, raw_scored)
                            full_scores_kl = f_sub
                            full_active_kl = reidx_q
                        else:
                            c_slot, c_elig, pool_blks = map_candidate_pool_to_block_slots(
                                entry.block_positions,
                                entry.block_doc_ids,
                                blk_pos,
                                blk_seg_ids,
                                blk_elig_chunk,
                                block_size=r,
                                is_contiguous_blocks=is_contig,
                            )
                            c_sub = _score_candidates_subset(
                                layer_indexer, h_chunk, q_pos_chunk, blk_keys, c_slot, reidx_q
                            )
                            _, reidx_blks, _ = select_topk_blocks_from_candidates(
                                c_sub,
                                c_slot,
                                entry.block_positions,
                                c_elig,
                                blk_elig_chunk,
                                q_pos_chunk,
                                inputs.key_positions,
                                mask_chunk,
                                token_to_block,
                                self.config.token_budget,
                                r,
                                is_contiguous_blocks=is_contig,
                                return_positions=False,
                            )
                            raw_scored = torch.where(
                                reidx_q, pool_blks.sum(dim=-1).to(torch.float32), raw_scored
                            )
                            cand_scores_kl = c_sub
                            cand_slot_kl = c_slot
                            cand_elig_kl = c_elig
                            reidx_active_kl = reidx_q

                    merged_blks = torch.where(reuse_q.unsqueeze(-1), reused_blks, reidx_blks)
                    sel_mask, sel_blocks_chunk, sel_pos = _expand_selected_blocks_to_mask(
                        merged_blks,
                        blk_elig_chunk,
                        q_pos_chunk,
                        inputs.key_positions,
                        mask_chunk,
                        token_to_block,
                        token_budget=self.config.token_budget,
                        block_size=r,
                        is_contiguous_blocks=is_contig,
                        return_positions=self.return_selected_positions,
                    )
                    exec_code = torch.where(reuse_q, 2, 1)

                elif eff_adaptive == "query_drift_refresh":
                    assert q_norm_cur is not None
                    c_slot, c_elig, pool_blks = map_candidate_pool_to_block_slots(
                        entry.block_positions,
                        entry.block_doc_ids,
                        blk_pos,
                        blk_seg_ids,
                        blk_elig_chunk,
                        block_size=r,
                        is_contiguous_blocks=is_contig,
                    )
                    pool_cnt = pool_blks.sum(dim=-1)
                    elig_blk_cnt = blk_elig_chunk.sum(dim=-1)
                    pool_complete = entry.is_full_pool | (pool_cnt >= elig_blk_cnt)

                    if entry.leader_q_repr is not None and not entry.is_full_pool:
                        lead_q = entry.leader_q_repr.to(device=dev, dtype=torch.float32)
                        drift_l = 1.0 - (q_norm_cur * lead_q).sum(dim=-1)
                        need_refresh = (
                            (~pool_complete)
                            & (drift_l > self.config.adaptive_threshold)
                            & mask_chunk.any(dim=-1)
                        )
                        dec_scalar_ops = torch.where(
                            ~pool_complete,
                            torch.full_like(dec_scalar_ops, float(3 * h_chunk.shape[-1])),
                            0.0,
                        )
                    else:
                        need_refresh = torch.zeros((b, tqc), dtype=torch.bool, device=dev)

                    reidx_q = (~need_refresh) & mask_chunk.any(dim=-1)
                    ref_blks = torch.zeros_like(blk_elig_chunk, dtype=torch.bool)
                    reidx_blks = torch.zeros_like(blk_elig_chunk, dtype=torch.bool)

                    if bool(need_refresh.any().item()):
                        f_sub = _score_chunk_subset(
                            layer_indexer, h_chunk, q_pos_chunk, blk_keys, need_refresh
                        )
                        _, ref_blks, _ = select_topk_blocks_from_scores(
                            f_sub,
                            blk_pos,
                            blk_elig_chunk,
                            q_pos_chunk,
                            inputs.key_positions,
                            mask_chunk,
                            token_to_block if token_to_block is not None else inputs.key_positions,
                            self.config.token_budget,
                            r,
                            is_contiguous_blocks=is_contig,
                            return_positions=False,
                        )
                        raw_scored = torch.where(need_refresh, ind_blk_cnt, raw_scored)
                        full_scores_kl = f_sub
                        full_active_kl = need_refresh

                        if not plan.is_last_in_group:
                            p_scores = apply_mandatory_sink_priority(
                                f_sub,
                                blk_pos,
                                blk_elig_chunk,
                                block_size=r,
                                mandatory_sink_blocks=self.config.mandatory_sink_blocks,
                            )
                            _, p_blks_ref, _ = select_topk_blocks_from_scores(
                                p_scores,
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
                            ref_pos, ref_doc = extract_candidate_pool_from_mask(
                                p_blks_ref, blk_pos, blk_seg_ids
                            )
                            new_cand_pos, new_cand_doc = _merge_candidate_rows(
                                new_cand_pos, new_cand_doc, ref_pos, ref_doc, need_refresh
                            )
                            new_is_full = False
                            if new_leader_q is not None:
                                new_leader_q = torch.where(
                                    need_refresh.unsqueeze(-1), q_norm_cur, new_leader_q
                                )
                            else:
                                new_leader_q = q_norm_cur

                    if bool(reidx_q.any().item()):
                        c_sub = _score_candidates_subset(
                            layer_indexer, h_chunk, q_pos_chunk, blk_keys, c_slot, reidx_q
                        )
                        _, reidx_blks, _ = select_topk_blocks_from_candidates(
                            c_sub,
                            c_slot,
                            entry.block_positions,
                            c_elig,
                            blk_elig_chunk,
                            q_pos_chunk,
                            inputs.key_positions,
                            mask_chunk,
                            token_to_block,
                            self.config.token_budget,
                            r,
                            is_contiguous_blocks=is_contig,
                            return_positions=False,
                        )
                        raw_scored = torch.where(reidx_q, pool_cnt.to(torch.float32), raw_scored)
                        cand_scores_kl = c_sub
                        cand_slot_kl = c_slot
                        cand_elig_kl = c_elig
                        reidx_active_kl = reidx_q

                    merged_blks = torch.where(need_refresh.unsqueeze(-1), ref_blks, reidx_blks)
                    sel_mask, sel_blocks_chunk, sel_pos = _expand_selected_blocks_to_mask(
                        merged_blks,
                        blk_elig_chunk,
                        q_pos_chunk,
                        inputs.key_positions,
                        mask_chunk,
                        token_to_block,
                        token_budget=self.config.token_budget,
                        block_size=r,
                        is_contiguous_blocks=is_contig,
                        return_positions=self.return_selected_positions,
                    )
                    exec_code = torch.where(need_refresh, 3, 1)

                else:  # cand_score_margin_refresh
                    c_slot, c_elig, pool_blks = map_candidate_pool_to_block_slots(
                        entry.block_positions,
                        entry.block_doc_ids,
                        blk_pos,
                        blk_seg_ids,
                        blk_elig_chunk,
                        block_size=r,
                        is_contiguous_blocks=is_contig,
                    )
                    c_scores = layer_indexer.score_candidates(
                        h_chunk, q_pos_chunk, blk_keys, c_slot
                    )
                    _, reidx_blks, _ = select_topk_blocks_from_candidates(
                        c_scores,
                        c_slot,
                        entry.block_positions,
                        c_elig,
                        blk_elig_chunk,
                        q_pos_chunk,
                        inputs.key_positions,
                        mask_chunk,
                        token_to_block,
                        self.config.token_budget,
                        r,
                        is_contiguous_blocks=is_contig,
                        return_positions=False,
                    )
                    pool_cnt = pool_blks.sum(dim=-1)
                    elig_blk_cnt = blk_elig_chunk.sum(dim=-1)
                    n_blocks_q = _compute_n_blocks_q(
                        q_pos_chunk,
                        inputs.key_positions,
                        mask_chunk,
                        token_budget=self.config.token_budget,
                        block_size=r,
                    )
                    valid_cand_cnt = c_elig.sum(dim=-1)
                    pool_complete = (
                        entry.is_full_pool
                        | (pool_cnt >= elig_blk_cnt)
                        | (n_blocks_q <= 0)
                        | (valid_cand_cnt <= n_blocks_q)
                    )
                    margin = _compute_candidate_margin(c_scores, c_elig, n_blocks_q)
                    need_refresh = (
                        (~pool_complete)
                        & (margin < self.config.adaptive_threshold)
                        & mask_chunk.any(dim=-1)
                    )
                    dec_scalar_ops = torch.where(
                        ~pool_complete, valid_cand_cnt.to(torch.float32), 0.0
                    )
                    raw_scored = pool_cnt.to(torch.float32)

                    if bool(need_refresh.any().item()):
                        f_sub = _score_chunk_subset(
                            layer_indexer, h_chunk, q_pos_chunk, blk_keys, need_refresh
                        )
                        _, ref_blks, _ = select_topk_blocks_from_scores(
                            f_sub,
                            blk_pos,
                            blk_elig_chunk,
                            q_pos_chunk,
                            inputs.key_positions,
                            mask_chunk,
                            token_to_block if token_to_block is not None else inputs.key_positions,
                            self.config.token_budget,
                            r,
                            is_contiguous_blocks=is_contig,
                            return_positions=False,
                        )
                        raw_scored = torch.where(need_refresh, raw_scored + ind_blk_cnt, raw_scored)
                        full_scores_kl = f_sub
                        full_active_kl = need_refresh
                        merged_blks = torch.where(need_refresh.unsqueeze(-1), ref_blks, reidx_blks)

                        if not plan.is_last_in_group:
                            p_scores = apply_mandatory_sink_priority(
                                f_sub,
                                blk_pos,
                                blk_elig_chunk,
                                block_size=r,
                                mandatory_sink_blocks=self.config.mandatory_sink_blocks,
                            )
                            _, p_blks_ref, _ = select_topk_blocks_from_scores(
                                p_scores,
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
                            ref_pos, ref_doc = extract_candidate_pool_from_mask(
                                p_blks_ref, blk_pos, blk_seg_ids
                            )
                            new_cand_pos, new_cand_doc = _merge_candidate_rows(
                                new_cand_pos, new_cand_doc, ref_pos, ref_doc, need_refresh
                            )
                            new_is_full = False
                    else:
                        merged_blks = reidx_blks

                    sel_mask, sel_blocks_chunk, sel_pos = _expand_selected_blocks_to_mask(
                        merged_blks,
                        blk_elig_chunk,
                        q_pos_chunk,
                        inputs.key_positions,
                        mask_chunk,
                        token_to_block,
                        token_budget=self.config.token_budget,
                        block_size=r,
                        is_contiguous_blocks=is_contig,
                        return_positions=self.return_selected_positions,
                    )
                    reidx_active_kl = (~need_refresh) & mask_chunk.any(dim=-1)
                    cand_scores_kl = c_scores
                    cand_slot_kl = c_slot
                    cand_elig_kl = c_elig
                    exec_code = torch.where(need_refresh, 3, 1)

                if not plan.is_last_in_group:
                    psel_pos_c, psel_seg_c = extract_candidate_pool_from_mask(
                        sel_blocks_chunk, blk_pos, blk_seg_ids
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
                            is_full_pool=new_is_full,
                            block_positions=new_cand_pos,
                            block_doc_ids=new_cand_doc,
                            query_positions=q_pos_chunk,
                            query_doc_ids=q_doc_chunk,
                            prev_sel_block_positions=psel_pos_c,
                            prev_sel_block_doc_ids=psel_seg_c,
                            prev_q_repr=q_norm_cur,
                            leader_q_repr=new_leader_q,
                        )
                    )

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
            )

            if self.diagnostics is not None:
                assert teacher_a is not None
                kl_sum_val, active_kl_cnt = self._compute_mixed_kl(
                    teacher_probs=teacher_a,
                    mask_chunk=mask_chunk,
                    q_pos_chunk=q_pos_chunk,
                    key_positions=inputs.key_positions,
                    blk_elig_chunk=blk_elig_chunk,
                    token_to_block=token_to_block,
                    is_contiguous_blocks=is_contig,
                    full_scores=full_scores_kl,
                    full_active=full_active_kl,
                    cand_scores=cand_scores_kl,
                    cand_slot_idx=cand_slot_kl,
                    cand_elig=cand_elig_kl,
                    reidx_active=reidx_active_kl,
                )
                self.diagnostics.observe_cache_stats(cand_cache)
                self.diagnostics.record_chunk(
                    layer_idx=layer_idx,
                    plan=plan,
                    exec_code=exec_code,
                    raw_scored_candidates=raw_scored,
                    decision_scalar_ops=dec_scalar_ops,
                    indexer_block_dim=idx_block_dim,
                    kl_sum_val=kl_sum_val,
                    active_kl_count=active_kl_cnt,
                    teacher_probs=teacher_a,
                    effective_mask=mask_chunk,
                    sel_mask=sel_mask,
                    block_eligible_mask=(None if r == 1 else blk_elig_chunk),
                    selected_blocks_mask=sel_blocks_chunk,
                    token_to_block=token_to_block,
                    is_contiguous_blocks=is_contig,
                    query_positions=q_pos_chunk,
                    key_positions=inputs.key_positions,
                )

            if exec_chunks is not None:
                exec_chunks.append(exec_code.detach().cpu())
            if pos_chunks is not None and sel_pos is not None:
                pos_chunks.append(sel_pos)

            out_full[:, :, start:end, :] = chunk_out
            if attn_chunks is not None and probs_out is not None:
                attn_chunks.append(probs_out)

        if exec_chunks is not None:
            self.last_exec_codes[layer_idx] = torch.cat(exec_chunks, dim=1)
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
