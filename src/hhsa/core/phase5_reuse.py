"""Phase 5 Final Top-K direct reuse and teacher-free adaptive hierarchical sharing."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from hhsa.cache.candidate_cache import CandidateCache, CandidatePoolEntry
from hhsa.cache.hf_kivi_cache import sparse_attention_from_kivi_slots
from hhsa.core.adaptive_budget import (
    TemporalDecodePoolCache,
    compute_adaptive_pool_blocks,
    compute_adaptive_topk_blocks,
    select_blocks_with_budget,
)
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
from hhsa.core.indexer import IndexerBank, IndexerKVCache, TokenIndexer, compute_indexer_kl_loss
from hhsa.core.observer import AttentionObserver
from hhsa.core.selector import (
    _cap_tail_mask,
    _extract_selected_positions,
    select_topk_blocks_from_scores,
)
from hhsa.core.sparse_attention import (
    expand_block_slots_to_token_slots,
    expand_unique_block_slots_decode,
    prepare_indexer_block_state,
    run_sparse_core_chunk,
)
from hhsa.kernels.torch_reference import dense_attention_reference, repeat_kv
from hhsa.kernels.triton_sparse import triton_available

VALID_LAYER_MODES = ("full", "reindex", "reuse")
VALID_ADAPTIVE_MODES = (
    "fixed",
    "query_drift_reuse",
    "query_drift_refresh",
    "cand_score_margin_refresh",
)
# Wave 1 Step 1c (K-1) opt-in hybrid prefill modes. `sparse` is the accepted default and is
# never altered; `dense_sdpa` runs a single-contiguous-chunk Prefill with an exact causal
# `F.scaled_dot_product_attention` while still populating `IndexerKVCache` for Decode.
VALID_PREFILL_MODES = ("sparse", "dense_sdpa")


def _logical_key_len(inputs: AttentionInputs) -> int:
    """Logical cached Key length for a (possibly KIVI-backed) attention call.

    Phase 6 Step 3b: with `HFKiviDynamicCache` the adapter passes only the current incoming
    Key/Value slice, so `key.shape[2]` is `Tq`, not the history length. `total_kv_len` carries
    the full logical length used for selection, positions and masks.
    """
    if inputs.total_kv_len is not None:
        return int(inputs.total_kv_len)
    return int(inputs.key.shape[2])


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
    follower_to_leader: dict[int, int] | None = None
    # Opt-in Wave 1 B1/A2 fast runtime. Defaults keep the legacy general path byte-for-byte:
    # every fast branch is gated on `fast_runtime=True` plus a full set of numerical-safety
    # preconditions, and falls back to the untouched general path otherwise.
    fast_runtime: bool = False
    strict_validation: bool = True
    # Opt-in Wave 1 Step 1c (K-1) hybrid Prefill runtime. `sparse` keeps the accepted Phase 5
    # Prefill path byte-for-byte. `dense_sdpa` runs the initial contiguous all-valid causal
    # Prefill through exact causal `F.scaled_dot_product_attention` (Flash/math SDPA) while
    # still projecting and caching Indexer keys for the layers that own them, so the following
    # Decode steps keep using the unchanged sparse Top-K reuse path. It is only reachable from
    # the Wave 1 fast runtime, so it takes effect together with `fast_runtime=True`; any
    # precondition failure (batch > 1, padded/packed inputs, non-contiguous positions,
    # diagnostics/observer/probability capture, training, chunked Prefill with `Tq < Tk`) falls
    # back to the untouched sparse path. Supported continuation after a Dense Prefill is Decode
    # (`Tq == 1`) or a fresh full Prefill; a later multi-token Prefill chunk that falls back to
    # the general path keeps that path's own Indexer bookkeeping rules, and fixed-reuse layers
    # are intentionally left without Indexer state here.
    prefill_mode: str = "sparse"
    # ---------------------------------------------------------------------------------
    # Phase 8 / 8C opt-in mechanisms (Candidates F, G, I). All defaults are inert and
    # preserve the accepted Phase 5 / Wave 1 behaviour exactly. Mechanisms are strictly
    # teacher-free: only causal Indexer block scores, causal masks and the query hidden
    # state are inspected. Only one mechanism may be enabled at a time unless
    # `allow_combined_phase8=True` is set explicitly.
    # ---------------------------------------------------------------------------------
    # Candidate F: per-query Adaptive Top-K token budget `K_q`.
    adaptive_topk_enabled: bool = False
    min_token_budget: int | None = None
    max_token_budget: int | None = None
    adaptive_topk_high_thresh: float = 0.65
    adaptive_topk_low_thresh: float = 0.30
    adaptive_topk_base_blocks: int | None = None
    # Candidate G: per-query Adaptive leader candidate pool `C_q`.
    adaptive_pool_enabled: bool = False
    min_candidate_budget: int | None = None
    max_candidate_budget: int | None = None
    adaptive_pool_high_thresh: float = 0.65
    adaptive_pool_low_thresh: float = 0.30
    adaptive_pool_base_blocks: int | None = None
    # Candidate I: Decode temporal candidate reuse. `1` disables the mechanism entirely.
    temporal_decode_reuse_interval: int = 1
    temporal_drift_threshold: float = 0.05
    # Explicit escape hatch for a later, separate combined-mechanism experiment. The 8C
    # acceptance contract evaluates one mechanism at a time, so combinations are rejected
    # unless the caller deliberately opts in.
    allow_combined_phase8: bool = False

    def phase8_enabled_mechanisms(self) -> tuple[str, ...]:
        """Names of the currently active 8C mechanisms (F, G and/or I)."""
        active: list[str] = []
        if self.adaptive_topk_enabled:
            active.append("F")
        if self.adaptive_pool_enabled:
            active.append("G")
        if int(self.temporal_decode_reuse_interval) > 1:
            active.append("I")
        return tuple(active)

    @property
    def adaptive_topk_min_budget(self) -> int | None:
        """Alias for the Candidate F lower bound."""
        return self.min_token_budget

    @property
    def adaptive_topk_max_budget(self) -> int | None:
        """Alias for the Candidate F upper bound."""
        return self.max_token_budget

    @property
    def adaptive_pool_min_budget(self) -> int | None:
        """Alias for the Candidate G lower bound."""
        return self.min_candidate_budget

    @property
    def adaptive_pool_max_budget(self) -> int | None:
        """Alias for the Candidate G upper bound."""
        return self.max_candidate_budget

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
        if self.prefill_mode not in VALID_PREFILL_MODES:
            raise ValueError(
                f"prefill_mode must be one of {VALID_PREFILL_MODES}, got {self.prefill_mode!r}"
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
        self._validate_phase8()

    def _validate_phase8(self) -> None:
        active = self.phase8_enabled_mechanisms()
        if len(active) > 1 and not self.allow_combined_phase8:
            raise ValueError(
                "Phase 8 / 8C mechanisms must be evaluated one at a time: "
                f"got {active}; set allow_combined_phase8=True only for a deliberate "
                "combined-mechanism experiment."
            )
        if self.adaptive_topk_enabled:
            lo = self.min_token_budget
            hi = self.max_token_budget
            if lo is not None and lo < 1:
                raise ValueError(f"min_token_budget must be >= 1, got {lo}")
            if lo is not None and lo > self.token_budget:
                raise ValueError(
                    f"min_token_budget ({lo}) must be <= token_budget ({self.token_budget})"
                )
            if hi is not None and hi < self.token_budget:
                raise ValueError(
                    f"max_token_budget ({hi}) must be >= token_budget ({self.token_budget})"
                )
            if lo is not None and hi is not None and hi < lo:
                raise ValueError(
                    f"max_token_budget ({hi}) must be >= min_token_budget ({lo})"
                )
            self._validate_thresholds(
                "adaptive_topk", self.adaptive_topk_high_thresh, self.adaptive_topk_low_thresh
            )
            if self.adaptive_topk_base_blocks is not None and self.adaptive_topk_base_blocks < 1:
                raise ValueError(
                    "adaptive_topk_base_blocks must be >= 1, got "
                    f"{self.adaptive_topk_base_blocks}"
                )
        if self.adaptive_pool_enabled:
            lo_c = self.min_candidate_budget
            hi_c = self.max_candidate_budget
            if lo_c is not None and lo_c < self.token_budget:
                raise ValueError(
                    f"min_candidate_budget ({lo_c}) must be >= token_budget ({self.token_budget})"
                )
            if lo_c is not None and lo_c > self.candidate_budget:
                raise ValueError(
                    f"min_candidate_budget ({lo_c}) must be <= candidate_budget ({self.candidate_budget})"
                )
            if hi_c is not None and hi_c < self.candidate_budget:
                raise ValueError(
                    f"max_candidate_budget ({hi_c}) must be >= candidate_budget ({self.candidate_budget})"
                )
            if lo_c is not None and hi_c is not None and hi_c < lo_c:
                raise ValueError(
                    f"max_candidate_budget ({hi_c}) must be >= min_candidate_budget ({lo_c})"
                )
            self._validate_thresholds(
                "adaptive_pool", self.adaptive_pool_high_thresh, self.adaptive_pool_low_thresh
            )
            if self.adaptive_pool_base_blocks is not None and self.adaptive_pool_base_blocks < 1:
                raise ValueError(
                    "adaptive_pool_base_blocks must be >= 1, got "
                    f"{self.adaptive_pool_base_blocks}"
                )
        if int(self.temporal_decode_reuse_interval) < 1:
            raise ValueError(
                "temporal_decode_reuse_interval must be >= 1, got "
                f"{self.temporal_decode_reuse_interval}"
            )
        if float(self.temporal_drift_threshold) < 0.0:
            raise ValueError(
                "temporal_drift_threshold must be >= 0, got "
                f"{self.temporal_drift_threshold}"
            )

    @staticmethod
    def _validate_thresholds(name: str, high: float, low: float) -> None:
        if not (0.0 <= float(low) < float(high) <= 1.0):
            raise ValueError(
                f"{name} requires 0 <= low_thresh < high_thresh <= 1, got "
                f"low={low}, high={high}"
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
        follower_to_leader=config.follower_to_leader,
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
def _fast_tail_and_budget(
    query_positions: torch.LongTensor,
    *,
    token_budget: int,
    block_size: int,
) -> tuple[torch.LongTensor, torch.LongTensor, torch.BoolTensor]:
    """Return `(q_blk, tail_count, dense_override)` for contiguous all-valid queries.

    `tail_count` is the mandatory causal-tail length `q_pos - q_blk*r + 1` capped at the token
    budget, exactly matching `_cap_tail_mask`. `dense_override` mirrors the legacy
    `num_valid <= token_budget` Dense-limit rule; all keys are valid and causal here, so
    `num_valid == q_pos + 1` (the completed blocks plus the observed tail), never just the tail.
    """
    r = max(1, int(block_size))
    q_blk = torch.div(query_positions, r, rounding_mode="floor")
    tail_len = query_positions - q_blk * r + 1
    budget = int(token_budget)
    dense_override = (query_positions + 1) <= budget
    tail_count = tail_len.clamp(max=max(0, budget))
    return q_blk, tail_count, dense_override


@torch.no_grad()
def _fast_n_blocks_q(
    tail_count: torch.LongTensor, *, token_budget: int, block_size: int
) -> torch.LongTensor:
    """`n_blocks_q = (K - tail_count) // r` with the same clamping as the legacy selector."""
    return (int(token_budget) - tail_count).clamp_min(0) // max(1, int(block_size))


@torch.no_grad()
def _fast_sink_priority_scores(
    scores: torch.Tensor,
    block_positions: torch.LongTensor,
    block_eligible_mask: torch.BoolTensor,
    *,
    block_size: int,
    mandatory_sink_blocks: int,
) -> torch.Tensor:
    """Device-side `apply_mandatory_sink_priority` with no `.any().item()` synchronization.

    Dropping the legacy early-out is numerically identical: it only skips the boost when every
    row's `sink_mask` is empty, in which case `torch.where(sink_mask, boost, scores_fp32)` keeps
    `scores_fp32` unchanged.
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
        block_eligible_mask & (bpos_exp >= min_bpos) & (bpos_exp < (min_bpos + sink_span))
    )
    scores_fp32 = scores.detach().to(torch.float32)
    row_max = (
        scores_fp32.masked_fill(~block_eligible_mask, 0.0).amax(dim=-1, keepdim=True).clamp_min(0.0)
    )
    offset = (bpos_exp - min_bpos).clamp(min=0, max=sink_span)
    boost = row_max + 1e4 + (sink_span - offset).to(torch.float32)
    return torch.where(sink_mask, boost, scores_fp32)


@torch.no_grad()
def _fast_select_block_mask(
    block_scores: torch.Tensor,
    block_eligible_mask: torch.BoolTensor,
    block_positions: torch.LongTensor,
    n_blocks_q: torch.LongTensor,
    dense_override: torch.BoolTensor,
    *,
    k_top: int,
) -> torch.BoolTensor:
    """Select completed micro-blocks from full-scan scores without host synchronization.

    Reproduces `select_topk_blocks_from_scores`'s block selection exactly while always using
    its cutoff-tie resolution. When a row has no cutoff tie the tie branch selects
    `strictly_above | at_kth`, which is exactly the legacy `topk` scatter result, so skipping
    the `has_cutoff_ties.item()` decision changes no element.
    """
    b, tq_c, num_blks = block_eligible_mask.shape
    device = block_eligible_mask.device
    selected = torch.zeros_like(block_eligible_mask, dtype=torch.bool)
    if num_blks == 0 or k_top <= 0:
        return torch.where(dense_override.unsqueeze(-1), block_eligible_mask, selected)

    masked_scores = (
        block_scores.detach().to(torch.float32).masked_fill(~block_eligible_mask, float("-inf"))
    )
    top_vals, _top_blks = torch.topk(masked_scores, k=k_top, dim=-1)
    row_k = n_blocks_q.clamp(min=0, max=k_top)
    kth_slot = (row_k - 1).clamp_min(0).unsqueeze(-1)
    kth_val = torch.gather(top_vals, dim=-1, index=kth_slot)
    row_active = (row_k > 0) & torch.isfinite(kth_val.squeeze(-1))

    strictly_above = block_eligible_mask & row_active.unsqueeze(-1) & (masked_scores > kth_val)
    at_kth = block_eligible_mask & row_active.unsqueeze(-1) & (masked_scores == kth_val)
    n_above = strictly_above.sum(dim=-1)
    need = (row_k - n_above).clamp_min(0)

    bpos_fp32 = (
        block_positions.to(device=device).clamp_min(0).to(torch.float32)
    )[:, None, :].expand(b, tq_c, num_blks)
    tie_scores = bpos_fp32.masked_fill(~at_kth, float("-inf"))
    _, tie_idx = torch.topk(tie_scores, k=k_top, dim=-1)
    ranks = torch.arange(k_top, device=device, dtype=torch.long).view(1, 1, k_top)
    tie_keep = (ranks < need.unsqueeze(-1)) & row_active.unsqueeze(-1)
    tie_mask = torch.zeros_like(block_eligible_mask, dtype=torch.bool)
    tie_mask.scatter_(dim=-1, index=tie_idx, src=tie_keep)
    selected = strictly_above | (tie_mask & at_kth)
    return torch.where(dense_override.unsqueeze(-1), block_eligible_mask, selected)


@torch.no_grad()
def _fast_select_candidate_slots(
    cand_scores: torch.Tensor,
    cand_slots: torch.LongTensor,
    cand_elig: torch.BoolTensor,
    n_blocks_q: torch.LongTensor,
    dense_override: torch.BoolTensor,
    *,
    k_top: int,
    slot_width: int,
    q_blk: torch.LongTensor,
) -> torch.LongTensor:
    """Select final Top-K block slots from a reranked candidate pool, device-side only.

    Mirrors `select_topk_blocks_from_candidates` (including its cutoff-tie rule keyed on
    logical block positions, which for contiguous blocks is monotone in the slot id) but never
    materializes `[B, Tq, Tk]` masks and never reads a scalar back to the host.
    """
    b, tq_c, m_cand = cand_elig.shape
    device = cand_elig.device
    selected = torch.zeros_like(cand_elig, dtype=torch.bool)
    width = max(0, int(slot_width))

    if m_cand > 0 and k_top > 0 and width > 0:
        masked_scores = (
            cand_scores.detach().to(torch.float32).masked_fill(~cand_elig, float("-inf"))
        )
        top_vals, _top_cidx = torch.topk(masked_scores, k=k_top, dim=-1)
        valid_cand_cnt = cand_elig.sum(dim=-1)
        row_k = torch.minimum(n_blocks_q, valid_cand_cnt).clamp(min=0, max=k_top)
        kth_slot = (row_k - 1).clamp_min(0).unsqueeze(-1)
        kth_val = torch.gather(top_vals, dim=-1, index=kth_slot)
        row_active = (row_k > 0) & torch.isfinite(kth_val.squeeze(-1))

        strictly_above = cand_elig & row_active.unsqueeze(-1) & (masked_scores > kth_val)
        at_kth = cand_elig & row_active.unsqueeze(-1) & (masked_scores == kth_val)
        n_above = strictly_above.sum(dim=-1)
        need = (row_k - n_above).clamp_min(0)

        cpos_fp32 = cand_slots.to(device=device).clamp_min(0).to(torch.float32)
        tie_scores = cpos_fp32.masked_fill(~at_kth, float("-inf"))
        _, tie_idx = torch.topk(tie_scores, k=k_top, dim=-1)
        ranks = torch.arange(k_top, device=device, dtype=torch.long).view(1, 1, k_top)
        tie_keep = (ranks < need.unsqueeze(-1)) & row_active.unsqueeze(-1)
        tie_mask = torch.zeros_like(cand_elig, dtype=torch.bool)
        tie_mask.scatter_(dim=-1, index=tie_idx, src=tie_keep)
        selected = strictly_above | (tie_mask & at_kth)

    slots = _fast_slots_from_mask(selected, cand_slots, width=width)
    if dense_override is not None:
        slots = torch.where(dense_override.unsqueeze(-1), _fast_dense_slots(width, q_blk), slots)
    return slots


@torch.no_grad()
def _fast_slots_to_positions(
    block_slots: torch.LongTensor, block_size: int
) -> torch.LongTensor:
    """Convert compact completed-block slot ids into logical block start positions (`-1` kept)."""
    r = max(1, int(block_size))
    return torch.where(
        block_slots >= 0,
        block_slots * r,
        torch.full_like(block_slots, -1),
    )


@torch.no_grad()
def _fast_positions_to_slots(
    block_positions: torch.LongTensor, block_size: int
) -> torch.LongTensor:
    """Inverse of `_fast_slots_to_positions` for legacy-written candidate entries."""
    r = max(1, int(block_size))
    slots = torch.div(block_positions.clamp_min(0), r, rounding_mode="floor")
    return torch.where(block_positions >= 0, slots, torch.full_like(slots, -1))


@torch.no_grad()
def _fast_slots_from_mask(
    selected: torch.BoolTensor,
    slot_ids: torch.LongTensor,
    *,
    width: int,
) -> torch.LongTensor:
    """Pack a compact boolean mask over `slot_ids` into `[B, Tq_c, width]` slots padded with -1."""
    b, tq_c, n = selected.shape
    device = selected.device
    w = int(width)
    if w <= 0 or n == 0:
        return torch.full((b, tq_c, max(0, w)), -1, dtype=torch.long, device=device)
    w = min(w, n)
    slots_3d = slot_ids.to(device=device)
    if slots_3d.ndim == 1:
        slots_3d = slots_3d.view(1, 1, -1).expand(b, tq_c, -1)
    slot_scores = torch.where(
        selected,
        slots_3d.to(torch.float32) + 1.0,
        torch.full(selected.shape, -1.0, dtype=torch.float32, device=device),
    ).detach()
    _, order = torch.topk(slot_scores, k=w, dim=-1)
    valid = torch.gather(selected, dim=-1, index=order)
    gathered = torch.gather(slots_3d, dim=-1, index=order)
    slots = torch.where(valid, gathered, torch.full_like(gathered, -1))
    if w < int(width):
        pad = torch.full((b, tq_c, int(width) - w), -1, dtype=torch.long, device=device)
        slots = torch.cat([slots, pad], dim=-1)
    return slots


@torch.no_grad()
def _fast_dense_slots(width: int, q_blk: torch.LongTensor) -> torch.LongTensor:
    """`0..q_blk-1` padded to `width` with -1 (the complete causal-eligible block set)."""
    b, tq_c = q_blk.shape
    device = q_blk.device
    w = max(0, int(width))
    cols = torch.arange(w, device=device, dtype=torch.long)[None, None, :]
    return torch.where(
        cols < q_blk[:, :, None],
        cols,
        torch.full((b, tq_c, w), -1, dtype=torch.long, device=device),
    )


@torch.no_grad()
def _fast_leader_single_topk_selection(
    idx_scores: torch.Tensor,
    *,
    n_blks_take: int,
    n_pool_take: int,
) -> tuple[torch.LongTensor, torch.LongTensor]:
    """Wave 1 Step 1e (Candidate A2): one sorted Top-K for both the final Top-K and the pool.

    Reference behaviour (kept verbatim by the caller for every other configuration):

    * `sel_slots = topk(idx_scores, k=n_blks_take)` - the raw Top-K block set.
    * `pool_slots = topk(sink_boosted(idx_scores), k=n_pool_take)` where blocks
      `0..mandatory_sink_blocks-1` have their score forced to `+inf` first, so with
      `mandatory_sink_blocks=1` the pool is exactly `{0} | top-(n_pool_take - 1)(idx_scores)`.

    For `mandatory_sink_blocks == 1` and `0 < n_blks_take <= n_pool_take` both results are
    derivable from a single `topk(idx_scores, k=n_pool_take, sorted=True)`:

    * the final Top-K is its `n_blks_take`-long prefix (the highest raw scores);
    * the sink-boosted pool is the `n_pool_take`-long sorted Top-K itself when block 0 is
      already among the top `n_pool_take - 1` raw scores, otherwise it is the top
      `n_pool_take - 1` raw scores with block 0 substituted for the lowest-priority entry.

    Args:
        idx_scores: `[1, 1, Tk]` FP32 score row over causal-eligible completed blocks.
        n_blks_take: final Top-K block count, `1 <= n_blks_take <= n_pool_take`.
        n_pool_take: candidate pool block count, `n_pool_take >= 1`.

    Returns:
        `(sel_slots, pool_slots)`, both `[1, 1, *]` `torch.long` on `idx_scores.device`.
        Each contains the same *set* of block ids as the reference above; block order within
        the returned tensors is score-descending. That order is not numerically observable
        downstream (`expand_unique_block_slots_decode` sorts selected blocks ascending before
        expansion), and ties at the `n_th` boundary keep the same caveat the accepted
        `mandatory_sink_blocks == 0` branch already has when slicing a longer sorted Top-K.
    """
    device = idx_scores.device
    top_pool = torch.topk(idx_scores, k=int(n_pool_take), dim=-1, sorted=True).indices
    sel_slots = top_pool[..., : int(n_blks_take)]
    if int(n_pool_take) == 1:
        # Degenerate single-entry pool: the sink boost makes it block 0 unconditionally.
        pool_slots = torch.zeros((1, 1, 1), dtype=torch.long, device=device)
    else:
        has_zero = (top_pool == 0).any(dim=-1, keepdim=True)
        last_slot = torch.where(
            has_zero, top_pool[..., -1:], torch.zeros_like(top_pool[..., -1:])
        )
        pool_slots = torch.cat((top_pool[..., :-1], last_slot), dim=-1)
    return sel_slots, pool_slots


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

    Wave 1 Step 1c adds an opt-in hybrid runtime (`Phase5Config.prefill_mode='dense_sdpa'`
    together with `fast_runtime=True`): the initial contiguous causal Prefill chunk uses exact
    causal Dense SDPA while still populating `IndexerKVCache`, and every subsequent Decode step
    (and every unsupported Prefill shape) keeps the unchanged sparse path. Defaults are the
    accepted sparse Phase 5 configuration, so no existing caller changes behaviour.
    """

    def __init__(
        self,
        indexer_bank: IndexerBank,
        config: Phase5Config,
        *,
        diagnostics: Phase5EvalDiagnostics | None = None,
        return_selected_positions: bool = False,
        record_last_scores: bool = False,
        core_kernel: str = "dense_mask",
    ) -> None:
        if core_kernel not in ("dense_mask", "triton"):
            raise ValueError(f"core_kernel must be 'dense_mask' or 'triton', got {core_kernel!r}")
        config.validate()
        self.indexer_bank = indexer_bank
        self.config = config
        self.schedule = build_phase5_schedule(indexer_bank.layer_indices, config)
        self.diagnostics = diagnostics
        self.return_selected_positions = return_selected_positions
        self.record_last_scores = record_last_scores
        self.core_kernel = core_kernel
        self._ephemeral_cache: CandidateCache | None = None
        self.last_exec_codes: dict[int, torch.LongTensor] = {}
        self.last_selected_positions: dict[int, torch.LongTensor] = {}
        self._temporal_pool_cache = TemporalDecodePoolCache(
            interval=int(config.temporal_decode_reuse_interval),
            drift_threshold=float(config.temporal_drift_threshold),
            block_size=int(indexer_bank.config.block_size),
        )
        self._effective_k_sum = 0.0
        self._effective_k_count = 0
        self._effective_c_sum = 0.0
        self._effective_c_count = 0
        self.runtime_stats: dict[str, float] = {
            "fast_calls": 0,
            "fast_decode_calls": 0,
            "dense_prefill_calls": 0,
            "legacy_calls": 0,
            "effective_k_mean": 0.0,
            "effective_c_mean": 0.0,
            "temporal_reuse_hits": 0,
            "temporal_refresh_steps": 0,
        }

    def reset_runtime_stats(self) -> None:
        """Reset dispatch counters used to verify fast-path vs legacy execution."""
        for key in (
            "fast_calls",
            "fast_decode_calls",
            "dense_prefill_calls",
            "legacy_calls",
            "temporal_reuse_hits",
            "temporal_refresh_steps",
        ):
            self.runtime_stats[key] = 0
        self.runtime_stats["effective_k_mean"] = 0.0
        self.runtime_stats["effective_c_mean"] = 0.0
        self._effective_k_sum = 0.0
        self._effective_k_count = 0
        self._effective_c_sum = 0.0
        self._effective_c_count = 0

    def reset_state(self, request_id: str | None = None) -> int:
        """Clear Candidate I temporal state (and the ephemeral cache when global).

        Returns the number of removed ``(request_id, layer_idx)`` temporal entries.
        """
        removed = self._temporal_pool_cache.reset_state(request_id)
        if request_id is None:
            self._ephemeral_cache = None
        return removed

    @property
    def temporal_pool_cache(self) -> TemporalDecodePoolCache:
        """Expose Candidate I state for diagnostics/tests without mutating selection."""
        return self._temporal_pool_cache

    def _record_effective_k(self, value: float) -> None:
        self._effective_k_sum += float(value)
        self._effective_k_count += 1
        self.runtime_stats["effective_k_mean"] = self._effective_k_sum / self._effective_k_count

    def _record_effective_c(self, value: float) -> None:
        self._effective_c_sum += float(value)
        self._effective_c_count += 1
        self.runtime_stats["effective_c_mean"] = self._effective_c_sum / self._effective_c_count

    def _resolve_cache_and_req(self, inputs: AttentionInputs) -> tuple[CandidateCache, str]:
        req_id = str(inputs.request_id) if inputs.request_id else "default"
        if inputs.candidate_state is not None:
            if not isinstance(inputs.candidate_state, CandidateCache):
                raise TypeError(f"Expected CandidateCache, got {type(inputs.candidate_state)}")
            return inputs.candidate_state, req_id
        if self._ephemeral_cache is None:
            self._ephemeral_cache = CandidateCache(
                strict_validation=bool(self.config.strict_validation)
            )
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

    def _fast_runtime_eligible(
        self,
        inputs: AttentionInputs,
        plan: Phase5LayerPlan,
        observer: AttentionObserver | None,
    ) -> bool:
        """True only when every Wave 1 fast-runtime numerical precondition holds.

        Any failure here (batch > 1, padded/packed inputs, non-contiguous positions,
        `r == 1`, adaptive sharing, diagnostics, probability/selection capture, training)
        silently keeps the untouched legacy general path.
        """
        cfg = self.config
        if not cfg.fast_runtime:
            return False
        # Phase 8 / 8C mechanisms deliberately use the validated general selection path so
        # their per-query budgets and temporal state cannot diverge from the reference
        # implementation. With the default flags this check is inert.
        if cfg.phase8_enabled_mechanisms():
            return False
        if self.diagnostics is not None or observer is not None:
            return False
        if self.return_selected_positions or self.record_last_scores:
            return False
        if inputs.training or inputs.return_attn_probs:
            return False
        if inputs.doc_ids is not None or not inputs.all_valid_mask:
            return False
        if cfg.adaptive_mode != "fixed" or int(cfg.token_budget) <= 0:
            return False
        if int(self.indexer_bank.config.block_size) <= 1:
            return False
        if int(inputs.query.shape[0]) != 1:
            return False
        if inputs.query.shape[2] <= 0 or inputs.hidden_states is None:
            return False
        needs_indexer_state = bool(
            plan.is_leader or plan.base_mode in ("full", "reindex")
        )
        if needs_indexer_state and inputs.indexer_state is not None and not isinstance(
            inputs.indexer_state, IndexerKVCache
        ):
            return False
        if not cfg.strict_validation:
            return True
        device = inputs.key_positions.device
        tk = _logical_key_len(inputs)
        tq = int(inputs.query.shape[2])
        expected_k = torch.arange(tk, device=device, dtype=torch.long)
        if not bool(torch.equal(inputs.key_positions[0], expected_k)):
            return False
        expected_q = torch.arange(max(0, tk - tq), tk, device=device, dtype=torch.long)
        if not bool(torch.equal(inputs.query_positions[0], expected_q)):
            return False
        return True

    @torch.no_grad()
    def _dense_prefill_active(
        self,
        inputs: AttentionInputs,
        observer: AttentionObserver | None,
        *,
        tq: int,
        tk: int,
    ) -> bool:
        """True only for the exact Wave 1 Step 1c (K-1) hybrid Prefill regime.

        The dense Prefill branch is a pure attention-output substitution: it is valid only for
        one initial, contiguous, all-valid causal Prefill chunk (`Tq == Tk > 1`, positions
        `0..Tk-1`) with no packing/padding, no diagnostics or observer capture, no probability
        capture and no training. Everything else keeps the existing sparse fast/general path.
        """
        cfg = self.config
        if cfg.prefill_mode != "dense_sdpa":
            return False
        if tq <= 1 or tq != tk:
            return False
        if int(inputs.query.shape[0]) != 1:
            return False
        if inputs.doc_ids is not None or not inputs.all_valid_mask:
            return False
        if inputs.training or inputs.return_attn_probs:
            return False
        if self.diagnostics is not None or observer is not None:
            return False
        if self.return_selected_positions or self.record_last_scores:
            return False
        # `strict_validation=False` skips the upstream position probe, so re-prove the exact
        # contiguous causal regime here before trusting `is_causal=True`.
        device = inputs.key_positions.device
        expected = torch.arange(tk, device=device, dtype=torch.long)
        if not bool(torch.equal(inputs.key_positions[0], expected)):
            return False
        if not bool(torch.equal(inputs.query_positions[0], expected[:tq])):
            return False
        return True

    @torch.no_grad()
    def _forward_dense_prefill(
        self,
        inputs: AttentionInputs,
    ) -> AttentionOutput:
        """Exact causal Dense SDPA for the hybrid (K-1) Prefill phase.

        The initial Prefill is evaluated as one dense SDPA call, so `query_chunk_size` does not
        split it (the whole point of the hybrid path is letting optimized SDPA/Flash handle the
        full Prefill). `enable_gqa=True` lets SDPA consume the unrepeated `[B, Hkv, Tk, D]` K/V
        directly (no `repeat_kv` materialization). PyTorch builds without the `enable_gqa`
        keyword raise `TypeError`, so those fall back to the explicit GQA expansion and remain
        numerically equivalent.
        """
        self.runtime_stats["dense_prefill_calls"] += 1
        hq = int(inputs.query.shape[1])
        hkv = int(inputs.key.shape[1])
        common = dict(
            attn_mask=None,
            dropout_p=0.0,
            is_causal=True,
            scale=float(inputs.scaling),
        )
        if hq != hkv:
            try:
                out = F.scaled_dot_product_attention(
                    inputs.query,
                    inputs.key,
                    inputs.value,
                    enable_gqa=True,
                    **common,
                )
            except TypeError:
                out = F.scaled_dot_product_attention(
                    inputs.query,
                    repeat_kv(inputs.key, hq // hkv),
                    repeat_kv(inputs.value, hq // hkv),
                    **common,
                )
        else:
            out = F.scaled_dot_product_attention(
                inputs.query,
                inputs.key,
                inputs.value,
                **common,
            )
        return AttentionOutput(
            output=out,
            selected_positions=None,
            diagnostics={"attn_weights": None},
        )

    @torch.no_grad()
    def _run_fast_decode_core(
        self,
        inputs: AttentionInputs,
        *,
        q_chunk: torch.Tensor,
        q_pos_chunk: torch.LongTensor,
        k_rep_t: torch.Tensor | None,
        v_rep: torch.Tensor | None,
        token_slots: torch.IntTensor,
    ) -> torch.Tensor:
        """Run the sparse core for one pre-selected Decode token set (no selection work)."""
        if inputs.kivi_cache is not None:
            # Candidate E3: gather + dequantize only the selected physical slots. The dense
            # BF16 history is never materialized and `dequantize_full` is never called.
            # `token_slots` comes from `expand_unique_block_slots_decode`, so non-negative
            # entries are already unique and in-range.
            return sparse_attention_from_kivi_slots(
                q_chunk,
                inputs.kivi_cache,
                int(inputs.layer_idx),
                token_slots,
                float(inputs.scaling),
                unique_slots=True,
                strict_validation=bool(self.config.strict_validation),
            )
        chunk_out, _teacher, _probs = run_sparse_core_chunk(
            q_chunk=q_chunk,
            k_rep_t=k_rep_t,
            v_rep=v_rep,
            scaling=inputs.scaling,
            sel_mask=None,
            mask_chunk=None,
            q_pos_chunk=q_pos_chunk,
            key_positions=inputs.key_positions,
            layer_idx=int(inputs.layer_idx),
            out_dtype=inputs.query.dtype,
            dropout_p=inputs.dropout_p,
            training=inputs.training,
            return_attn_probs=inputs.return_attn_probs,
            observer=None,
            compute_teacher=False,
            core_kernel=self.core_kernel,
            k_raw=inputs.key,
            v_raw=inputs.value,
            max_slots=int(self.config.token_budget),
            sel_slots=token_slots,
        )
        return chunk_out

    @torch.no_grad()
    def _forward_fast_decode(
        self,
        inputs: AttentionInputs,
        *,
        layer_indexer: TokenIndexer,
        plan: Phase5LayerPlan,
        cand_cache: CandidateCache,
        request_id: str,
        blk_keys: torch.Tensor | None,
        blk_pos: torch.LongTensor | None,
        n_blk: int,
        k_rep_t: torch.Tensor | None,
        v_rep: torch.Tensor | None,
    ) -> AttentionOutput | None:
        """Wave 1 Step 1d ultra-low-launch single-token Decode fast path.

        Every selection quantity is a pure Python int derived from `Tk`, `r`, the token
        budget and the candidate budget, so a Decode step runs no host-visible reduction,
        no O(Tk) mask, no `argsort` slot expansion and (for fixed-reuse followers) no
        Indexer projection, scoring, Top-K or CandidateCache write at all. Returns `None`
        when the call is not eligible for this path so `_forward_fast` keeps its accepted
        behaviour unchanged.
        """
        cfg = self.config
        r = max(1, int(self.indexer_bank.config.block_size))
        token_budget = int(cfg.token_budget)
        candidate_budget = int(cfg.candidate_budget)
        device = inputs.query.device
        tk = _logical_key_len(inputs)
        if r <= 1 or tk <= token_budget:
            return None
        q_pos_int = tk - 1
        q_blk_int = q_pos_int // r
        tail_len_int = q_pos_int - q_blk_int * r + 1
        if tail_len_int > token_budget:
            # Degenerate `token_budget < block_size`: keep the accepted fast/general path,
            # whose `_cap_tail_mask` truncation rule this decode expansion does not cover.
            return None
        n_blks_take = min(q_blk_int, max(0, (token_budget - tail_len_int) // r))
        n_pool_take = min(q_blk_int, max(0, (candidate_budget - tail_len_int) // r))
        start, end = 0, 1
        q_chunk = inputs.query[:, :, :1, :]
        h_chunk = inputs.hidden_states[:, :1, :]
        q_pos_chunk = inputs.query_positions[:, :1]
        is_full_layer = bool(plan.is_leader or plan.base_mode == "full")
        is_last = bool(plan.is_last_in_group)
        strict = bool(cfg.strict_validation)
        slot_width = min(max(0, token_budget // r), int(n_blk))
        pool_width = min(max(0, candidate_budget // r), int(n_blk))
        release_now = bool(cfg.release_after_group and is_last)
        # Wave 1 Step 1e (Candidate A2): the non-strict leader branch can derive both the
        # final Top-K and the sink-boosted pool from ONE sorted Top-K. Every quantity here
        # is a pure Python int, so the decision costs no host-visible reduction.
        single_topk_leader = (
            not strict
            and not is_last
            and int(cfg.mandatory_sink_blocks) == 1
            and 0 < n_blks_take < q_blk_int
            and n_blks_take <= n_pool_take < q_blk_int
        )

        # ------------------------------------------------------------------
        # Fixed-reuse follower: consume the leader's expanded token slots as-is.
        # ------------------------------------------------------------------
        if plan.base_mode == "reuse" and not is_full_layer:
            entry = cand_cache.get_chunk(
                request_id=request_id,
                group_id=plan.group_id,
                chunk_start=start,
                chunk_end=end,
                query_positions=q_pos_chunk,
                query_doc_ids=None,
                release=release_now,
            )
            prev_tokens = entry.prev_token_slots
            if prev_tokens is None:
                if release_now:
                    # Restore the entry for the caller's unchanged fast/general fallback.
                    cand_cache.put_chunk(entry)
                return None
            self.runtime_stats["fast_decode_calls"] += 1
            chunk_out = self._run_fast_decode_core(
                inputs,
                q_chunk=q_chunk,
                q_pos_chunk=q_pos_chunk,
                k_rep_t=k_rep_t,
                v_rep=v_rep,
                token_slots=prev_tokens.to(device=device),
            )
            return AttentionOutput(
                output=chunk_out,
                selected_positions=None,
                diagnostics={"attn_weights": None},
            )

        if blk_keys is None:
            return None

        if is_full_layer:
            if strict:
                n_blocks_q_t = torch.full(
                    (1, 1), n_blks_take, dtype=torch.long, device=device
                )
                dense_false = q_pos_chunk < 0  # all-False `[1, 1]` bool, no scalar read
                q_blk_t = q_pos_chunk // r

                # Bit-exact reproduction of the accepted fast selection: full-key scoring,
                # explicit eligibility mask, cutoff-tie resolution keyed on block positions.
                block_ids = torch.arange(int(n_blk), device=device, dtype=torch.long)
                blk_elig = (
                    block_ids.view(1, 1, -1) < q_blk_int
                    if n_blk > 0
                    else torch.zeros((1, 1, 0), dtype=torch.bool, device=device)
                )
                idx_scores = (
                    layer_indexer.score_chunk(h_chunk, q_pos_chunk, blk_keys)
                    if n_blk > 0
                    else torch.empty((1, 1, 0), dtype=torch.float32, device=device)
                )
                sel_blocks = _fast_select_block_mask(
                    idx_scores,
                    blk_elig,
                    blk_pos,
                    n_blocks_q_t,
                    dense_false,
                    k_top=slot_width,
                )
                sel_slots = _fast_slots_from_mask(sel_blocks, block_ids, width=slot_width)
            else:
                keys_prefix = blk_keys[:, :, :q_blk_int, :]
                idx_scores = (
                    layer_indexer.score_chunk(h_chunk, q_pos_chunk, keys_prefix)
                    if q_blk_int > 0
                    else torch.empty((1, 1, 0), dtype=torch.float32, device=device)
                )
                if n_blks_take <= 0:
                    sel_slots = torch.empty((1, 1, 0), dtype=torch.long, device=device)
                elif n_blks_take >= q_blk_int:
                    sel_slots = torch.arange(
                        q_blk_int, device=device, dtype=torch.long
                    ).view(1, 1, q_blk_int)
                elif single_topk_leader:
                    sel_slots, pool_slots = _fast_leader_single_topk_selection(
                        idx_scores,
                        n_blks_take=n_blks_take,
                        n_pool_take=n_pool_take,
                    )
                else:
                    sel_slots = torch.topk(
                        idx_scores, k=n_blks_take, dim=-1, sorted=False
                    ).indices

            if not is_last and start == 0:
                cand_cache.release_group(request_id, plan.group_id)
            if not is_last and not single_topk_leader:
                if strict:
                    pool_scores = _fast_sink_priority_scores(
                        idx_scores,
                        blk_pos,
                        blk_elig,
                        block_size=r,
                        mandatory_sink_blocks=int(cfg.mandatory_sink_blocks),
                    )
                    pool_blocks = _fast_select_block_mask(
                        pool_scores,
                        blk_elig,
                        blk_pos,
                        torch.full(
                            (1, 1), n_pool_take, dtype=torch.long, device=device
                        ),
                        (q_pos_chunk + 1) <= candidate_budget,
                        k_top=pool_width,
                    )
                    pool_slots = _fast_slots_from_mask(
                        pool_blocks, block_ids, width=pool_width
                    )
                    pool_slots = torch.where(
                        ((q_pos_chunk + 1) <= candidate_budget).unsqueeze(-1),
                        _fast_dense_slots(pool_width, q_blk_t),
                        pool_slots,
                    )
                elif n_pool_take <= 0:
                    pool_slots = torch.empty((1, 1, 0), dtype=torch.long, device=device)
                elif n_pool_take >= q_blk_int:
                    pool_slots = torch.arange(
                        q_blk_int, device=device, dtype=torch.long
                    ).view(1, 1, q_blk_int)
                elif int(cfg.mandatory_sink_blocks) > 0:
                    sink_scores = idx_scores.clone()
                    sink_n = min(int(cfg.mandatory_sink_blocks), q_blk_int)
                    sink_scores[:, :, :sink_n] = float("inf")
                    pool_slots = torch.topk(
                        sink_scores, k=n_pool_take, dim=-1, sorted=False
                    ).indices
                else:
                    # One sorted Top-K serves both the pool and the final Top-K prefix.
                    pooled = torch.topk(
                        idx_scores, k=n_pool_take, dim=-1, sorted=True
                    ).indices
                    pool_slots = pooled
                    sel_slots = pooled[..., :n_blks_take]
        else:
            entry = cand_cache.get_chunk(
                request_id=request_id,
                group_id=plan.group_id,
                chunk_start=start,
                chunk_end=end,
                query_positions=q_pos_chunk,
                query_doc_ids=None,
                release=release_now,
            )
            carried = entry.block_slots
            if carried is None:
                carried = _fast_positions_to_slots(entry.block_positions, r)
            cand_slots = carried.to(device=device)
            cand_width = int(cand_slots.shape[-1])
            cand_elig = (
                (cand_slots >= 0) & (cand_slots < q_blk_int) if strict else None
            )
            if strict:
                keys_for_cand = blk_keys
            else:
                keys_for_cand = blk_keys[:, :, :q_blk_int, :]
            if n_blk > 0 and cand_width > 0:
                cand_scores = layer_indexer.score_candidates(
                    h_chunk, q_pos_chunk, keys_for_cand, cand_slots
                )
            else:
                cand_scores = torch.zeros(
                    (1, 1, cand_width), dtype=torch.float32, device=device
                )
            if strict:
                n_blocks_q_t = torch.full(
                    (1, 1), n_blks_take, dtype=torch.long, device=device
                )
                dense_false = q_pos_chunk < 0  # all-False `[1, 1]` bool, no scalar read
                q_blk_t = q_pos_chunk // r

                assert cand_elig is not None
                sel_slots = _fast_select_candidate_slots(
                    cand_scores,
                    cand_slots,
                    cand_elig,
                    n_blocks_q_t,
                    dense_false,
                    k_top=min(slot_width, cand_width),
                    slot_width=slot_width,
                    q_blk=q_blk_t,
                )
            elif cand_width > 0 and n_blks_take > 0:
                take = min(n_blks_take, cand_width)
                if take >= cand_width:
                    # Internally generated Decode pools contain exactly `cand_width` unique
                    # valid completed blocks, so selecting all of them needs no Top-K.
                    sel_slots = cand_slots
                else:
                    picked = torch.topk(
                        cand_scores, k=take, dim=-1, sorted=False
                    ).indices
                    sel_slots = torch.gather(cand_slots, dim=-1, index=picked)
            else:
                sel_slots = torch.empty((1, 1, 0), dtype=torch.long, device=device)
            pool_slots = None
            if not is_last:
                pool_slots = cand_slots

        valid_sel = (
            sel_slots[sel_slots >= 0].reshape(1, 1, -1).to(torch.int32)
            if strict
            else sel_slots.to(torch.int32)
        )
        token_slots = expand_unique_block_slots_decode(
            valid_sel,
            q_blk_int=q_blk_int,
            tail_len_int=tail_len_int,
            tk=tk,
            block_size=r,
        )

        if is_full_layer:
            if not is_last:
                cand_cache.put_chunk(
                    CandidatePoolEntry(
                        request_id=request_id,
                        group_id=plan.group_id,
                        leader_layer=plan.leader_layer,
                        chunk_start=start,
                        chunk_end=end,
                        block_size=r,
                        candidate_budget=candidate_budget,
                        is_full_pool=bool(candidate_budget >= tk),
                        block_positions=(
                            _fast_slots_to_positions(pool_slots, r)
                            if strict
                            else pool_slots * r
                        ),
                        block_doc_ids=None,
                        query_positions=q_pos_chunk,
                        query_doc_ids=None,
                        prev_sel_block_positions=None,
                        prev_sel_block_doc_ids=None,
                        prev_q_repr=None,
                        leader_q_repr=None,
                        block_slots=pool_slots,
                        prev_sel_block_slots=sel_slots,
                        prev_token_slots=token_slots,
                    )
                )
        elif not is_last:
            assert pool_slots is not None
            cand_cache.put_chunk(
                replace(
                    entry,
                    chunk_start=start,
                    chunk_end=end,
                    block_positions=(
                        _fast_slots_to_positions(pool_slots, r)
                        if strict
                        else pool_slots * r
                    ),
                    query_positions=q_pos_chunk,
                    prev_sel_block_positions=None,
                    prev_sel_block_slots=sel_slots,
                    prev_token_slots=token_slots,
                    block_slots=pool_slots,
                )
            )

        self.runtime_stats["fast_decode_calls"] += 1
        chunk_out = self._run_fast_decode_core(
            inputs,
            q_chunk=q_chunk,
            q_pos_chunk=q_pos_chunk,
            k_rep_t=k_rep_t,
            v_rep=v_rep,
            token_slots=token_slots,
        )
        return AttentionOutput(
            output=chunk_out,
            selected_positions=None,
            diagnostics={"attn_weights": None},
        )

    @torch.no_grad()
    def _forward_fast(
        self,
        inputs: AttentionInputs,
        *,
        layer_indexer: TokenIndexer,
        plan: Phase5LayerPlan,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        """Wave 1 B1/A2 fast runtime: compact block slots, no dense masks, no scalar syncs."""
        self.runtime_stats["fast_calls"] += 1
        cfg = self.config
        r = max(1, int(self.indexer_bank.config.block_size))
        token_budget = int(cfg.token_budget)
        candidate_budget = int(cfg.candidate_budget)
        b, hq, tq, _d = inputs.query.shape
        _bk, hkv, _incoming_tk, _dk = inputs.key.shape
        tk = _logical_key_len(inputs)
        dv = inputs.value.shape[-1]
        n_rep = hq // hkv
        device = inputs.query.device
        layer_idx = int(inputs.layer_idx)
        is_full_layer = bool(plan.is_leader or plan.base_mode == "full")
        needs_indexer = bool(is_full_layer or plan.base_mode == "reindex")

        n_blk = int(tk) // r
        blk_keys: torch.Tensor | None = None
        blk_pos: torch.LongTensor | None = None
        if needs_indexer:
            indexer_state = inputs.indexer_state
            if not isinstance(indexer_state, IndexerKVCache):
                # Stateless prefill (no KV cache): keep the same pooling/RoPE math through a
                # per-layer scratch cache instead of materializing a `[B, Tq, Tk]` mask.
                indexer_state = IndexerKVCache()
            raw_k = layer_indexer.project_k_raw(inputs.hidden_states)
            new_pos = inputs.key_positions if tq == tk else inputs.query_positions
            all_valid_rows = torch.ones(
                (b, int(new_pos.shape[1])), dtype=torch.bool, device=device
            )
            blk_keys, blk_pos, _blk_valid = indexer_state.update_blocks(
                layer_idx,
                raw_k,
                new_pos,
                all_valid_rows,
                block_size=r,
                k_norm=layer_indexer.k_norm,
                rope_theta=layer_indexer.config.rope_theta,
                rotary_dim=layer_indexer.config.rotary_dim,
                pre_pool_k_norm=layer_indexer.config.pre_pool_k_norm,
                rms_norm_eps=layer_indexer.config.rms_norm_eps,
                expected_tk=int(tk),
                assume_all_valid=True,
            )
            n_blk = int(blk_keys.shape[2])

        if self._dense_prefill_active(inputs, observer, tq=int(tq), tk=int(tk)):
            # (K-1) hybrid Prefill: the Indexer keys above are already cached for Decode, but
            # no Prefill Indexer scoring, Top-K, CandidateCache write, or sparse slot expansion
            # happens. The following Decode steps keep the unchanged sparse runtime.
            return self._forward_dense_prefill(inputs)

        cand_cache, request_id = self._resolve_cache_and_req(inputs)
        use_triton_fast = (
            inputs.kivi_cache is None
            and self.core_kernel == "triton"
            and triton_available()
            and inputs.query.is_cuda
            and inputs.query.dtype in (torch.float32, torch.bfloat16)
        )
        if use_triton_fast or inputs.kivi_cache is not None:
            # E3 reads selected slots straight from the KIVI store; no repeat_kv expansion of
            # a dense history is built (and for Decode the incoming slice is only 1 token).
            k_rep_t = None
            v_rep = None
        else:
            k_rep = repeat_kv(inputs.key, n_rep)
            v_rep = repeat_kv(inputs.value, n_rep)
            k_rep_t = k_rep.transpose(2, 3)

        # Wave 1 Step 1d: single-token Decode above the token budget takes the ultra-low-
        # launch path when it can reproduce the accepted selection exactly.
        if tq == 1 and b == 1 and int(tk) > token_budget and r > 1:
            fast_decode = self._forward_fast_decode(
                inputs,
                layer_indexer=layer_indexer,
                plan=plan,
                cand_cache=cand_cache,
                request_id=request_id,
                blk_keys=blk_keys,
                blk_pos=blk_pos,
                n_blk=n_blk,
                k_rep_t=k_rep_t,
                v_rep=v_rep,
            )
            if fast_decode is not None:
                return fast_decode

        if query_chunk_size is None or query_chunk_size <= 0 or tq <= query_chunk_size:
            chunk_bounds = [(0, tq)]
        else:
            chunk_bounds = [
                (start, min(start + query_chunk_size, tq))
                for start in range(0, tq, query_chunk_size)
            ]

        block_ids = torch.arange(n_blk, device=device, dtype=torch.long)
        slot_width = min(max(0, token_budget // r), n_blk)
        pool_width = min(max(0, candidate_budget // r), n_blk)
        full_pool = candidate_budget >= int(tk)
        out_full = torch.empty(
            (b, hq, tq, dv), dtype=inputs.query.dtype, device=device
        )

        for start, end in chunk_bounds:
            q_chunk = inputs.query[:, :, start:end, :]
            h_chunk = inputs.hidden_states[:, start:end, :]
            q_pos_chunk = inputs.query_positions[:, start:end]
            tqc = end - start

            q_blk, tail_count, dense_override = _fast_tail_and_budget(
                q_pos_chunk, token_budget=token_budget, block_size=r
            )
            n_blocks_q = _fast_n_blocks_q(
                tail_count, token_budget=token_budget, block_size=r
            )
            pool_tail_count = tail_count.clamp(max=max(0, candidate_budget))
            dense_pool = (q_pos_chunk + 1) <= candidate_budget
            n_blocks_q_pool = _fast_n_blocks_q(
                pool_tail_count, token_budget=candidate_budget, block_size=r
            )
            dense_slots = _fast_dense_slots(slot_width, q_blk)

            if is_full_layer:
                assert blk_keys is not None and blk_pos is not None
                blk_elig = (
                    block_ids.view(1, 1, -1) < q_blk[:, :, None]
                    if n_blk > 0
                    else torch.zeros((b, tqc, 0), dtype=torch.bool, device=device)
                )
                idx_scores = (
                    layer_indexer.score_chunk(h_chunk, q_pos_chunk, blk_keys)
                    if n_blk > 0
                    else torch.empty((b, tqc, 0), dtype=torch.float32, device=device)
                )
                sel_blocks = _fast_select_block_mask(
                    idx_scores,
                    blk_elig,
                    blk_pos,
                    n_blocks_q,
                    dense_override,
                    k_top=slot_width,
                )
                sel_slots = _fast_slots_from_mask(
                    sel_blocks, block_ids, width=slot_width
                )
                sel_slots = torch.where(dense_override.unsqueeze(-1), dense_slots, sel_slots)

                if not plan.is_last_in_group:
                    if start == 0:
                        cand_cache.release_group(request_id, plan.group_id)
                    pool_scores = _fast_sink_priority_scores(
                        idx_scores,
                        blk_pos,
                        blk_elig,
                        block_size=r,
                        mandatory_sink_blocks=int(cfg.mandatory_sink_blocks),
                    )
                    pool_blocks = _fast_select_block_mask(
                        pool_scores,
                        blk_elig,
                        blk_pos,
                        n_blocks_q_pool,
                        dense_pool,
                        k_top=pool_width,
                    )
                    pool_slots = _fast_slots_from_mask(
                        pool_blocks, block_ids, width=pool_width
                    )
                    pool_slots = torch.where(
                        dense_pool.unsqueeze(-1),
                        _fast_dense_slots(pool_width, q_blk),
                        pool_slots,
                    )
                    cand_cache.put_chunk(
                        CandidatePoolEntry(
                            request_id=request_id,
                            group_id=plan.group_id,
                            leader_layer=plan.leader_layer,
                            chunk_start=start,
                            chunk_end=end,
                            block_size=r,
                            candidate_budget=candidate_budget,
                            is_full_pool=full_pool,
                            block_positions=_fast_slots_to_positions(pool_slots, r),
                            block_doc_ids=None,
                            query_positions=q_pos_chunk,
                            query_doc_ids=None,
                            prev_sel_block_positions=_fast_slots_to_positions(sel_slots, r),
                            prev_sel_block_doc_ids=None,
                            prev_q_repr=None,
                            leader_q_repr=None,
                            block_slots=pool_slots,
                            prev_sel_block_slots=sel_slots,
                        )
                    )
                elif cfg.release_after_group and not plan.is_leader and end == tq:
                    cand_cache.release_group(request_id, plan.group_id)
            else:
                release_now = bool(cfg.release_after_group and plan.is_last_in_group)
                entry = cand_cache.get_chunk(
                    request_id=request_id,
                    group_id=plan.group_id,
                    chunk_start=start,
                    chunk_end=end,
                    query_positions=q_pos_chunk,
                    query_doc_ids=None,
                    release=release_now,
                )
                if plan.base_mode == "reuse":
                    prev_slots = entry.prev_sel_block_slots
                    if prev_slots is None:
                        sel_slots = torch.full(
                            (b, tqc, slot_width),
                            -1,
                            dtype=torch.long,
                            device=device,
                        )
                    else:
                        carried = prev_slots.to(device=device)
                        reused_ok = (carried >= 0) & (carried < q_blk[:, :, None])
                        sel_slots = _fast_slots_from_mask(
                            reused_ok, carried, width=slot_width
                        )
                    sel_slots = torch.where(
                        dense_override.unsqueeze(-1), dense_slots, sel_slots
                    )
                    if not plan.is_last_in_group:
                        cand_cache.put_chunk(
                            CandidatePoolEntry(
                                request_id=request_id,
                                group_id=plan.group_id,
                                leader_layer=entry.leader_layer,
                                chunk_start=start,
                                chunk_end=end,
                                block_size=r,
                                candidate_budget=int(entry.candidate_budget),
                                is_full_pool=bool(entry.is_full_pool),
                                block_positions=entry.block_positions,
                                block_doc_ids=None,
                                query_positions=q_pos_chunk,
                                query_doc_ids=None,
                                prev_sel_block_positions=_fast_slots_to_positions(
                                    sel_slots, r
                                ),
                                prev_sel_block_doc_ids=None,
                                prev_q_repr=None,
                                leader_q_repr=None,
                                block_slots=entry.block_slots,
                                prev_sel_block_slots=sel_slots,
                            )
                        )
                else:
                    carried = entry.block_slots
                    if carried is None:
                        carried = _fast_positions_to_slots(entry.block_positions, r)
                    cand_slots = carried.to(device=device)
                    cand_width = int(cand_slots.shape[-1])
                    cand_elig = (cand_slots >= 0) & (cand_slots < q_blk[:, :, None])
                    assert blk_keys is not None
                    if n_blk > 0 and cand_width > 0:
                        cand_scores = layer_indexer.score_candidates(
                            h_chunk, q_pos_chunk, blk_keys, cand_slots
                        )
                    else:
                        cand_scores = torch.zeros(
                            (b, tqc, cand_width), dtype=torch.float32, device=device
                        )
                    sel_slots = _fast_select_candidate_slots(
                        cand_scores,
                        cand_slots,
                        cand_elig,
                        n_blocks_q,
                        dense_override,
                        k_top=min(slot_width, cand_width),
                        slot_width=slot_width,
                        q_blk=q_blk,
                    )
                    if not plan.is_last_in_group:
                        cand_cache.put_chunk(
                            CandidatePoolEntry(
                                request_id=request_id,
                                group_id=plan.group_id,
                                leader_layer=entry.leader_layer,
                                chunk_start=start,
                                chunk_end=end,
                                block_size=r,
                                candidate_budget=int(entry.candidate_budget),
                                is_full_pool=bool(entry.is_full_pool),
                                block_positions=entry.block_positions,
                                block_doc_ids=None,
                                query_positions=q_pos_chunk,
                                query_doc_ids=None,
                                prev_sel_block_positions=_fast_slots_to_positions(
                                    sel_slots, r
                                ),
                                prev_sel_block_doc_ids=None,
                                prev_q_repr=None,
                                leader_q_repr=None,
                                block_slots=entry.block_slots,
                                prev_sel_block_slots=sel_slots,
                            )
                        )

            token_slots = expand_block_slots_to_token_slots(
                sel_slots,
                q_pos_chunk,
                int(tk),
                r,
                token_budget,
            )
            if inputs.kivi_cache is not None:
                # Candidate E3: exact attention over on-demand dequantized selected slots.
                chunk_out = sparse_attention_from_kivi_slots(
                    q_chunk,
                    inputs.kivi_cache,
                    layer_idx,
                    token_slots,
                    float(inputs.scaling),
                )
            else:
                chunk_out, _teacher, _probs = run_sparse_core_chunk(
                    q_chunk=q_chunk,
                    k_rep_t=k_rep_t,
                    v_rep=v_rep,
                    scaling=inputs.scaling,
                    sel_mask=None,
                    mask_chunk=None,
                    q_pos_chunk=q_pos_chunk,
                    key_positions=inputs.key_positions,
                    layer_idx=layer_idx,
                    out_dtype=inputs.query.dtype,
                    dropout_p=inputs.dropout_p,
                    training=inputs.training,
                    return_attn_probs=inputs.return_attn_probs,
                    observer=None,
                    compute_teacher=False,
                    core_kernel=self.core_kernel,
                    k_raw=inputs.key,
                    v_raw=inputs.value,
                    max_slots=token_budget,
                    sel_slots=token_slots,
                )
            out_full[:, :, start:end, :] = chunk_out

        return AttentionOutput(
            output=out_full,
            selected_positions=None,
            diagnostics={"attn_weights": None},
        )

    def _resolved_topk_bounds(self, block_size: int) -> tuple[int, int]:
        """Candidate F bounds resolved against `token_budget` (inert when disabled)."""
        cfg = self.config
        r = max(1, int(block_size))
        base = int(cfg.token_budget)
        lo = int(cfg.min_token_budget) if cfg.min_token_budget is not None else max(r, base // 2)
        hi = int(cfg.max_token_budget) if cfg.max_token_budget is not None else max(base, base * 2)
        lo = max(r, min(lo, base))
        hi = max(base, hi)
        return lo, hi

    def _resolved_pool_bounds(self) -> tuple[int, int]:
        """Candidate G bounds resolved against `candidate_budget` (inert when disabled)."""
        cfg = self.config
        base = int(cfg.candidate_budget)
        lo = (
            int(cfg.min_candidate_budget)
            if cfg.min_candidate_budget is not None
            else max(int(cfg.token_budget), base // 2)
        )
        hi = (
            int(cfg.max_candidate_budget)
            if cfg.max_candidate_budget is not None
            else max(base, base * 2)
        )
        lo = max(int(cfg.token_budget), min(lo, base))
        hi = max(base, hi)
        return lo, hi

    @torch.no_grad()
    def _select_final_blocks(
        self,
        block_scores: torch.Tensor,
        blk_pos: torch.LongTensor,
        blk_elig_chunk: torch.BoolTensor,
        q_pos_chunk: torch.LongTensor,
        key_positions: torch.LongTensor,
        mask_chunk: torch.BoolTensor,
        token_to_block: torch.LongTensor | None,
        token_budget: int,
        block_size: int,
        *,
        is_contiguous_blocks: bool,
        return_positions: bool,
    ) -> tuple[torch.BoolTensor, torch.BoolTensor, torch.LongTensor | None]:
        """Final Top-K block selection: fixed selector or opt-in Candidate F."""
        cfg = self.config
        r = max(1, int(block_size))
        if not cfg.adaptive_topk_enabled:
            return select_topk_blocks_from_scores(
                block_scores,
                blk_pos,
                blk_elig_chunk,
                q_pos_chunk,
                key_positions,
                mask_chunk,
                token_to_block if token_to_block is not None else key_positions,
                int(token_budget),
                r,
                is_contiguous_blocks=is_contiguous_blocks,
                return_positions=return_positions,
            )
        lo_k, hi_k = self._resolved_topk_bounds(r)
        result = compute_adaptive_topk_blocks(
            block_scores,
            blk_elig_chunk,
            block_size=r,
            token_budget=int(token_budget),
            min_token_budget=lo_k,
            max_token_budget=hi_k,
            high_thresh=float(cfg.adaptive_topk_high_thresh),
            low_thresh=float(cfg.adaptive_topk_low_thresh),
            base_top_blocks=cfg.adaptive_topk_base_blocks,
            mandatory_sink_blocks=int(cfg.mandatory_sink_blocks),
            query_positions=q_pos_chunk,
            key_positions=key_positions,
            effective_mask=mask_chunk,
            block_positions=blk_pos,
            token_to_block=token_to_block,
            is_contiguous_blocks=is_contiguous_blocks,
            return_positions=return_positions,
            positions_width=max(int(token_budget), hi_k),
        )
        self._record_effective_k(float(result.effective_k.float().mean().item()))
        return result.sel_mask, result.selected_blocks, result.sel_positions


    @torch.no_grad()
    def _candidate_scores_as_block_scores(
        self,
        cand_scores: torch.Tensor,
        cand_slot_idx: torch.LongTensor,
        cand_elig: torch.BoolTensor,
        num_blocks: int,
    ) -> torch.Tensor:
        """Scatter compact candidate scores back to physical block slots.

        Ineligible/padded candidates are routed to a sentinel column. Duplicate valid slots
        keep the maximum score (the candidate mapper normally deduplicates them already);
        every block outside the candidate pool stays at ``-inf`` and is ineligible in the
        adaptive selector.
        """
        if cand_scores.ndim != 3:
            raise ValueError(f"cand_scores must be [B, Tq, M], got {tuple(cand_scores.shape)}")
        if cand_slot_idx.shape != cand_scores.shape or cand_elig.shape != cand_scores.shape:
            raise ValueError(
                "cand_slot_idx/cand_elig must match cand_scores, got "
                f"{tuple(cand_slot_idx.shape)} / {tuple(cand_elig.shape)} vs {tuple(cand_scores.shape)}"
            )
        n_blk = max(0, int(num_blocks))
        buf = torch.full(
            (*cand_scores.shape[:-1], n_blk + 1),
            float("-inf"),
            dtype=torch.float32,
            device=cand_scores.device,
        )
        if n_blk == 0 or cand_scores.shape[-1] == 0:
            return buf[..., :n_blk]
        safe_slots = cand_slot_idx.to(device=cand_scores.device, dtype=torch.long).clamp(min=0, max=n_blk - 1)
        sentinel = torch.full_like(safe_slots, n_blk)
        scatter_index = torch.where(cand_elig.to(torch.bool), safe_slots, sentinel)
        masked_scores = cand_scores.detach().to(torch.float32).masked_fill(
            ~cand_elig.to(torch.bool), float("-inf")
        )
        buf.scatter_reduce_(dim=-1, index=scatter_index, src=masked_scores, reduce="amax")
        return buf[..., :n_blk]

    @torch.no_grad()
    def _select_final_blocks_from_candidates(
        self,
        cand_scores: torch.Tensor,
        cand_slot_idx: torch.LongTensor,
        cand_block_positions: torch.LongTensor,
        cand_elig: torch.BoolTensor,
        pool_blks: torch.BoolTensor,
        blk_pos: torch.LongTensor,
        blk_elig_chunk: torch.BoolTensor,
        q_pos_chunk: torch.LongTensor,
        key_positions: torch.LongTensor,
        mask_chunk: torch.BoolTensor,
        token_to_block: torch.LongTensor | None,
        token_budget: int,
        block_size: int,
        *,
        is_contiguous_blocks: bool,
        return_positions: bool,
    ) -> tuple[torch.BoolTensor, torch.BoolTensor, torch.LongTensor | None]:
        """Final Top-K selection inside a leader pool, with optional adaptive ``K_q``.

        The fixed path is byte-for-byte the accepted Phase 5 candidate reranker. When
        Candidate F is enabled, only the already-scored candidate blocks are eligible for
        the concentration statistic and for selection; blocks outside the leader pool are
        never re-scored or selected. This lets follower layers shrink ``K_q`` (or use a
        wider part of the existing pool on diffuse rows) without breaking hierarchical
        candidate isolation.
        """
        cfg = self.config
        r = max(1, int(block_size))
        if not cfg.adaptive_topk_enabled:
            return select_topk_blocks_from_candidates(
                cand_scores,
                cand_slot_idx,
                cand_block_positions,
                cand_elig,
                blk_elig_chunk,
                q_pos_chunk,
                key_positions,
                mask_chunk,
                token_to_block,
                int(token_budget),
                r,
                is_contiguous_blocks=is_contiguous_blocks,
                return_positions=return_positions,
            )

        full_scores = self._candidate_scores_as_block_scores(
            cand_scores,
            cand_slot_idx,
            cand_elig,
            int(blk_elig_chunk.shape[-1]),
        )
        candidate_elig = pool_blks & blk_elig_chunk
        lo_k, hi_k = self._resolved_topk_bounds(r)
        result = compute_adaptive_topk_blocks(
            full_scores,
            candidate_elig,
            block_size=r,
            token_budget=int(token_budget),
            min_token_budget=lo_k,
            max_token_budget=hi_k,
            high_thresh=float(cfg.adaptive_topk_high_thresh),
            low_thresh=float(cfg.adaptive_topk_low_thresh),
            base_top_blocks=cfg.adaptive_topk_base_blocks,
            mandatory_sink_blocks=int(cfg.mandatory_sink_blocks),
            query_positions=q_pos_chunk,
            key_positions=key_positions,
            effective_mask=mask_chunk,
            block_positions=blk_pos,
            token_to_block=token_to_block,
            is_contiguous_blocks=is_contiguous_blocks,
            return_positions=return_positions,
            positions_width=max(int(token_budget), hi_k),
        )
        if result.sel_mask is None:
            raise RuntimeError("Candidate F candidate reranking did not produce a token mask")
        self._record_effective_k(float(result.effective_k.float().mean().item()))
        return result.sel_mask, result.selected_blocks, result.sel_positions

    @torch.no_grad()
    def _select_pool_blocks(
        self,
        pool_scores: torch.Tensor,
        blk_pos: torch.LongTensor,
        blk_elig_chunk: torch.BoolTensor,
        q_pos_chunk: torch.LongTensor,
        key_positions: torch.LongTensor,
        mask_chunk: torch.BoolTensor,
        token_to_block: torch.LongTensor | None,
        candidate_budget: int,
        block_size: int,
        *,
        is_contiguous_blocks: bool,
    ) -> torch.BoolTensor:
        """Leader candidate-pool selection: fixed selector or opt-in Candidate G."""
        cfg = self.config
        r = max(1, int(block_size))
        if not cfg.adaptive_pool_enabled:
            _, pool_blocks_mask, _ = select_topk_blocks_from_scores(
                pool_scores,
                blk_pos,
                blk_elig_chunk,
                q_pos_chunk,
                key_positions,
                mask_chunk,
                token_to_block if token_to_block is not None else key_positions,
                int(candidate_budget),
                r,
                is_contiguous_blocks=is_contiguous_blocks,
                return_positions=False,
            )
            return pool_blocks_mask
        lo_c, hi_c = self._resolved_pool_bounds()
        result = compute_adaptive_pool_blocks(
            pool_scores,
            blk_elig_chunk,
            block_size=r,
            token_budget=int(cfg.token_budget),
            candidate_budget=int(candidate_budget),
            min_candidate_budget=lo_c,
            max_candidate_budget=hi_c,
            high_thresh=float(cfg.adaptive_pool_high_thresh),
            low_thresh=float(cfg.adaptive_pool_low_thresh),
            base_candidate_blocks=cfg.adaptive_pool_base_blocks,
            mandatory_sink_blocks=int(cfg.mandatory_sink_blocks),
            query_positions=q_pos_chunk,
            key_positions=key_positions,
            effective_mask=mask_chunk,
            block_positions=blk_pos,
        )
        self._record_effective_c(float(result.candidate_budget.float().mean().item()))
        return result.selected_blocks

    @torch.no_grad()
    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        cfg = self.config
        layer_idx = int(inputs.layer_idx)
        has_layer = self.indexer_bank.has_layer(layer_idx)
        # Wave 1 Step 1d: the opt-in fast runtime with `strict_validation=False` is allowed to
        # skip the full `validate_attention_inputs` pass on the fast path. Every fallback to
        # the legacy general path still runs the complete validation first.
        skip_validation = bool(
            cfg.fast_runtime and not cfg.strict_validation and has_layer
        )
        if not skip_validation:
            validate_attention_inputs(inputs)
        if not has_layer:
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
        _bk, hkv, _incoming_tk, _dk = inputs.key.shape
        tk = _logical_key_len(inputs)
        dv = inputs.value.shape[-1]
        n_rep = hq // hkv

        if self._fast_runtime_eligible(inputs, plan, observer):
            return self._forward_fast(
                inputs,
                layer_indexer=layer_indexer,
                plan=plan,
                query_chunk_size=query_chunk_size,
                observer=observer,
            )

        if skip_validation:
            validate_attention_inputs(inputs)
        if inputs.kivi_cache is not None and int(inputs.key.shape[2]) != tk:
            # Legacy (non-fast) fallback with a KIVI-backed cache: reconstruct the full
            # history as the numerical reference. The fast runtime never reaches this branch;
            # it uses Candidate E3 slot gathers instead of `dequantize_full`.
            k_full, v_full = inputs.kivi_cache.dequantize_full(layer_idx)
            inputs = replace(inputs, key=k_full, value=v_full)
        self.runtime_stats["legacy_calls"] += 1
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

        need_q_repr = self.config.adaptive_mode in ("query_drift_reuse", "query_drift_refresh")
        # Candidate I state is bound to a Prefill/Decode sequence: a new multi-token Prefill
        # invalidates every cached Decode pool for this request.
        if self._temporal_pool_cache.enabled and tq > 1:
            self._temporal_pool_cache.reset_state(request_id)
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
                # Candidate I (opt-in) only ever touches single-token Decode on leader/full
                # layers, and never when teacher diagnostics or probability capture are
                # active (partial union scores are not a valid full-search teacher signal).
                temporal_active = bool(
                    self._temporal_pool_cache.enabled
                    and tq == 1
                    and b == 1
                    and not inputs.training
                    and self.diagnostics is None
                    and observer is None
                    and not inputs.return_attn_probs
                )
                temporal_decision = None
                if temporal_active:
                    temporal_decision = self._temporal_pool_cache.begin_step(
                        request_id,
                        layer_idx,
                        query_position=q_pos_chunk[0, 0],
                        query_hidden=h_chunk[0, 0],
                    )
                temporal_reuse = bool(
                    temporal_decision is not None and not temporal_decision.refresh
                )
                pool_blocks_mask: torch.BoolTensor | None = None
                if temporal_reuse:
                    q_pos_int = int(q_pos_chunk[0, 0].item())
                    q_blk_int = q_pos_int // r
                    union_ids = self._temporal_pool_cache.build_union_pool(
                        request_id,
                        layer_idx,
                        cur_q_blk=q_blk_int,
                        n_blk=n_blk,
                        mandatory_sink_blocks=self.config.mandatory_sink_blocks,
                    )
                    if int(union_ids.numel()) <= 0:
                        temporal_reuse = False
                    else:
                        union_dev = union_ids.to(device=dev)
                        union_slots = union_dev.view(1, 1, -1)
                        union_scores = (
                            layer_indexer.score_candidates(
                                h_chunk, q_pos_chunk, blk_keys, union_slots
                            )
                            if n_blk > 0
                            else torch.zeros(
                                (1, 1, union_dev.numel()), dtype=torch.float32, device=dev
                            )
                        )
                        tail_count_int = q_pos_int - q_blk_int * r + 1
                        n_blocks_q_int = max(
                            0,
                            (
                                int(self.config.token_budget)
                                - min(tail_count_int, int(self.config.token_budget))
                            )
                            // r,
                        )
                        union_pos = blk_pos[0].to(device=dev, dtype=torch.long).gather(0, union_dev)
                        union_elig = torch.ones_like(union_scores, dtype=torch.bool)
                        sel_union_mask, _ = select_blocks_with_budget(
                            union_scores,
                            union_elig,
                            n_blocks_q_int,
                            block_size=r,
                            block_positions=union_pos.view(1, -1),
                            mandatory_sink_blocks=0,
                        )
                        sel_ids = union_slots[sel_union_mask].reshape(-1)
                        sel_blocks_chunk = torch.zeros_like(blk_elig_chunk)
                        sel_blocks_chunk[0, 0, sel_ids] = True
                        sel_blocks_chunk = sel_blocks_chunk & blk_elig_chunk
                        sel_mask, sel_blocks_chunk, sel_pos = _expand_selected_blocks_to_mask(
                            sel_blocks_chunk,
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
                        # Followers receive the causal union as their candidate pool, capped
                        # to the configured candidate budget (still strictly causal).
                        max_pool_blocks = max(
                            0,
                            (
                                int(self.config.candidate_budget)
                                - min(tail_count_int, int(self.config.candidate_budget))
                            )
                            // r,
                        )
                        pool_union_mask, _ = select_blocks_with_budget(
                            union_scores,
                            union_elig,
                            max_pool_blocks,
                            block_size=r,
                            block_positions=union_pos.view(1, -1),
                            mandatory_sink_blocks=0,
                        )
                        pool_ids = union_slots[pool_union_mask].reshape(-1)
                        pool_blocks_mask = torch.zeros_like(blk_elig_chunk)
                        if int(pool_ids.numel()) > 0:
                            pool_blocks_mask[0, 0, pool_ids] = True
                        pool_blocks_mask = pool_blocks_mask & blk_elig_chunk
                        exec_code.fill_(2)
                        raw_scored.fill_(float(union_dev.numel()))
                        self.runtime_stats["temporal_reuse_hits"] += 1
                        self._temporal_pool_cache.record_reuse(
                            request_id, layer_idx, union_block_ids=pool_ids
                        )

                if not temporal_reuse:
                    idx_scores = (
                        layer_indexer.score_chunk(h_chunk, q_pos_chunk, blk_keys)
                        if n_blk > 0
                        else torch.empty((b, tqc, 0), dtype=torch.float32, device=dev)
                    )
                    sel_mask, sel_blocks_chunk, sel_pos = self._select_final_blocks(
                        idx_scores,
                        blk_pos,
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
                    exec_code.fill_(0)
                    raw_scored = ind_blk_cnt
                    full_scores_kl = idx_scores
                    full_active_kl.fill_(True)

                    if not plan.is_last_in_group:
                        if start == 0:
                            cand_cache.release_group(request_id, plan.group_id)
                        pool_scores = (
                            idx_scores
                            if self.config.adaptive_pool_enabled
                            else apply_mandatory_sink_priority(
                                idx_scores,
                                blk_pos,
                                blk_elig_chunk,
                                block_size=r,
                                mandatory_sink_blocks=self.config.mandatory_sink_blocks,
                            )
                        )
                        pool_blocks_mask = self._select_pool_blocks(
                            pool_scores,
                            blk_pos,
                            blk_elig_chunk,
                            q_pos_chunk,
                            inputs.key_positions,
                            mask_chunk,
                            token_to_block,
                            self.config.candidate_budget,
                            r,
                            is_contiguous_blocks=is_contig,
                        )

                    if temporal_active:
                        cached_mask = (
                            (pool_blocks_mask | sel_blocks_chunk)
                            if pool_blocks_mask is not None
                            else sel_blocks_chunk
                        )
                        cached_ids = torch.nonzero(
                            cached_mask[0, 0], as_tuple=False
                        ).flatten().cpu()
                        self._temporal_pool_cache.record_refresh(
                            request_id,
                            layer_idx,
                            pool_block_ids=cached_ids,
                            query_position=q_pos_chunk[0, 0],
                            query_hidden=h_chunk[0, 0],
                        )
                        self.runtime_stats["temporal_refresh_steps"] += 1

                if pool_blocks_mask is not None:
                    if not plan.is_last_in_group:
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
                        sel_mask, sel_blocks_chunk, sel_pos = self._select_final_blocks(
                            idx_scores,
                            blk_pos,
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
                        sel_mask, sel_blocks_chunk, sel_pos = self._select_final_blocks_from_candidates(
                            c_scores,
                            c_slot,
                            entry.block_positions,
                            c_elig,
                            pool_blks,
                            blk_pos,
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
                            _, reidx_blks, _ = self._select_final_blocks_from_candidates(
                                c_sub,
                                c_slot,
                                entry.block_positions,
                                c_elig,
                                pool_blks,
                                blk_pos,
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
                            p_scores = (
                                f_sub
                                if self.config.adaptive_pool_enabled
                                else apply_mandatory_sink_priority(
                                    f_sub,
                                    blk_pos,
                                    blk_elig_chunk,
                                    block_size=r,
                                    mandatory_sink_blocks=self.config.mandatory_sink_blocks,
                                )
                            )
                            p_blks_ref = self._select_pool_blocks(
                                p_scores,
                                blk_pos,
                                blk_elig_chunk,
                                q_pos_chunk,
                                inputs.key_positions,
                                mask_chunk,
                                token_to_block,
                                self.config.candidate_budget,
                                r,
                                is_contiguous_blocks=is_contig,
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
                        _, reidx_blks, _ = self._select_final_blocks_from_candidates(
                            c_sub,
                            c_slot,
                            entry.block_positions,
                            c_elig,
                            pool_blks,
                            blk_pos,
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
                    _, reidx_blks, _ = self._select_final_blocks_from_candidates(
                        c_scores,
                        c_slot,
                        entry.block_positions,
                        c_elig,
                        pool_blks,
                        blk_pos,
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
                            p_scores = (
                                f_sub
                                if self.config.adaptive_pool_enabled
                                else apply_mandatory_sink_priority(
                                    f_sub,
                                    blk_pos,
                                    blk_elig_chunk,
                                    block_size=r,
                                    mandatory_sink_blocks=self.config.mandatory_sink_blocks,
                                )
                            )
                            p_blks_ref = self._select_pool_blocks(
                                p_scores,
                                blk_pos,
                                blk_elig_chunk,
                                q_pos_chunk,
                                inputs.key_positions,
                                mask_chunk,
                                token_to_block,
                                self.config.candidate_budget,
                                r,
                                is_contiguous_blocks=is_contig,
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
                core_kernel=self.core_kernel,
                k_raw=inputs.key,
                v_raw=inputs.value,
                max_slots=self.config.token_budget,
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
        if pos_chunks is not None and pos_chunks:
            # Candidate F can widen the per-query position width on full-search chunks while
            # candidate-rerank chunks keep the fixed `token_budget` width. Pad every chunk to
            # the layer-wide maximum (always `-1`, the existing "unused" sentinel) before the
            # concatenation so positional capture stays correct for adaptive budgets.
            pos_width = max(int(chunk.shape[-1]) for chunk in pos_chunks)
            if any(int(chunk.shape[-1]) != pos_width for chunk in pos_chunks):
                pos_chunks = [
                    F.pad(
                        chunk,
                        (0, pos_width - int(chunk.shape[-1])),
                        value=-1,
                    )
                    for chunk in pos_chunks
                ]
            selected_positions = torch.cat(pos_chunks, dim=1)
        elif pos_chunks is not None:
            selected_positions = torch.empty(
                (b, tq, 0), dtype=torch.long, device=inputs.query.device
            )
        else:
            selected_positions = None
        if selected_positions is not None and self.record_last_scores:
            self.last_selected_positions[layer_idx] = selected_positions.detach().cpu()

        return AttentionOutput(
            output=out_full,
            selected_positions=selected_positions,
            diagnostics={
                "attn_weights": torch.cat(attn_chunks, dim=2) if attn_chunks is not None else None
            },
        )
