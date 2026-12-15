"""Phase 8 Subsystem 8B: Group-Aware long-context recall distillation (GAD x recall losses).

Trains both indexer roles produced by ``build_layer_search_schedule`` jointly under
hierarchical candidate sharing (``g=4`` default):

* **Leaders** (``role == "full"``) score the complete causal completed-block grid
  (``k_blk < q_blk``), optimize block-aggregated KL (full or Top-K restricted) plus
  Answer Mass and Decoy Margin on labelled synthetic recall-grid rows, and export a
  detached Top-``C`` candidate pool ``C_l`` (always containing causal mandatory sink
  blocks ``0 .. mandatory_sink_blocks - 1``) to followers in their group.
* **Followers** (``role == "reindex"``) restrict candidates to ``C_l`` intersected with
  causal completed blocks, re-normalize teacher block probabilities over ``C_l`` with a
  ``sum > 1e-12`` empty/zero-mass guard (strictly NaN-free), and optimize candidate-
  restricted KL / Restricted-KL, Answer Mass (over ``gold_blocks ∩ C_l``), and Decoy
  Margin (between ``gold_blocks ∩ C_l`` and ``(decoy_blocks \\ gold_blocks) ∩ C_l``).

The trainer supports staged sequence-length curricula, balanced multi-file synthetic +
general mixing, frozen-backbone SHA-256 verification, ``leader_gold_pool_recall``
diagnostics, weights-only ``--init-checkpoint`` warm starts, and D1 strict
``trainer_state.pt`` ``--resume``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F
import yaml

from hhsa.core.compressor import (
    aggregate_teacher_to_blocks,
    compress_keys_to_blocks,
    is_contiguous_arange,
)
from hhsa.core.indexer import apply_rope_from_positions, rms_normalize_no_weight
from hhsa.core.contracts import AttentionInputs, AttentionOutput, validate_attention_inputs
from hhsa.core.hierarchical_indexer import (
    HierarchicalConfig,
    LayerSearchPlan,
    apply_mandatory_sink_priority,
    build_layer_search_schedule,
    extract_candidate_pool_from_mask,
    map_candidate_pool_to_block_slots,
)
from hhsa.core.indexer import IndexerBank, IndexerConfig, TokenIndexer, compute_indexer_kl_loss
from hhsa.core.observer import AttentionObserver
from hhsa.core.selector import select_topk_blocks_from_scores
from hhsa.kernels.torch_reference import dense_attention_reference, repeat_kv
from hhsa.recall_grid.tokenize import HFTokenizerAdapter
from hhsa.training.distillation import (
    TRAINER_STATE_FILENAME,
    _append_jsonl,
    _cosine_warmup_lr_multiplier,
    build_train_token_windows,
    build_train_token_windows_from_docs,
    build_trainer_state,
    compute_backbone_fingerprint,
    fingerprint_token_windows,
    resolve_resume_inputs,
    restore_rng_state,
    save_trainer_state,
    tokenize_train_corpus_docs,
    validate_strict_resume_state,
    verify_checkpoint_sha256,
)
from hhsa.training.host_loading import load_host_backbone
from hhsa.training.recall_distillation import (
    SampleRecallLabels,
    _load_recall_jsonl,
    _prepare_recall_sample,
    compute_answer_mass_loss,
    compute_decoy_margin_loss,
    compute_restricted_kl_loss,
    sample_kl_query_rows,
)
from hhsa.training.selection_objectives import (
    compute_attention_output_distill_loss,
    compute_teacher_topk_ranking_loss,
)
from hhsa.utils.device import (
    empty_cache,
    get_device,
    get_environment_info,
    max_memory_allocated,
    max_memory_reserved,
    reset_peak_memory_stats,
    set_seed,
    synchronize,
)
from hhsa.utils.run_log import checkpoint_artifacts, make_run_record, save_json, save_run_manifest


# ---------------------------------------------------------------------------
# Public configuration / curriculum contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GADRecallLossConfig:
    """Loss weights for the GAD recall distillation objectives.

    ``lambda_kl`` scales the (full or Top-K restricted) block KL, ``lambda_answer`` the
    Answer Mass Loss, and ``mu_margin`` the Decoy Margin Loss. ``restrict_kl`` switches
    both leader and follower KL terms to the current Top-K block restriction.
    """

    lambda_kl: float = 1.0
    lambda_answer: float = 0.0
    mu_margin: float = 0.0
    margin: float = 2.0
    restrict_kl: bool = False
    restrict_topk_blocks: int = 128
    restrict_kl_mode: str = "student_topk"
    kl_rows: int | None = None
    teacher_pool: str = "sum"
    # Selection-Error-targeted objectives (arm7a / arm7b)
    lambda_ranking: float = 0.0
    ranking_topk_blocks: int = 512
    ranking_max_pos_fraction: float = 0.25
    ranking_hard_neg_blocks: int = 512
    ranking_margin: float = 1.0
    lambda_output: float = 0.0
    output_topk_blocks: int = 512
    output_support_topk_blocks: int = 256
    output_max_pos_fraction: float = 0.25
    output_gate_tau: float = 1.0
    output_rows: int = 128
    include_teacher_topk_outside_pool: bool = True

    def validate(self) -> None:
        if not math.isfinite(float(self.lambda_kl)) or self.lambda_kl < 0.0:
            raise ValueError(f"lambda_kl must be a finite value >= 0, got {self.lambda_kl}")
        if not math.isfinite(float(self.lambda_answer)) or self.lambda_answer < 0.0:
            raise ValueError(f"lambda_answer must be a finite value >= 0, got {self.lambda_answer}")
        if not math.isfinite(float(self.mu_margin)) or self.mu_margin < 0.0:
            raise ValueError(f"mu_margin must be a finite value >= 0, got {self.mu_margin}")
        if not math.isfinite(float(self.margin)) or self.margin < 0.0:
            raise ValueError(f"margin must be a finite value >= 0, got {self.margin}")
        if not math.isfinite(float(self.lambda_ranking)) or self.lambda_ranking < 0.0:
            raise ValueError(f"lambda_ranking must be >= 0, got {self.lambda_ranking}")
        if not math.isfinite(float(self.lambda_output)) or self.lambda_output < 0.0:
            raise ValueError(f"lambda_output must be >= 0, got {self.lambda_output}")
        if self.kl_rows is not None and int(self.kl_rows) < 1:
            raise ValueError(f"kl_rows must be >= 1 when provided, got {self.kl_rows}")
        if self.restrict_topk_blocks < 2:
            raise ValueError(
                f"restrict_topk_blocks must be >= 2, got {self.restrict_topk_blocks}"
            )
        if self.restrict_kl_mode not in ("student_topk", "union_topk"):
            raise ValueError(
                f"restrict_kl_mode must be 'student_topk' or 'union_topk', got {self.restrict_kl_mode!r}"
            )
        if self.teacher_pool not in ("sum", "max"):
            raise ValueError(f"teacher_pool must be 'sum' or 'max', got {self.teacher_pool!r}")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "lambda_kl": float(self.lambda_kl),
            "lambda_answer": float(self.lambda_answer),
            "mu_margin": float(self.mu_margin),
            "margin": float(self.margin),
            "restrict_kl": bool(self.restrict_kl),
            "restrict_topk_blocks": int(self.restrict_topk_blocks),
            "restrict_kl_mode": str(self.restrict_kl_mode),
            "kl_rows": (int(self.kl_rows) if self.kl_rows is not None else None),
            "teacher_pool": str(self.teacher_pool),
        }
        if self.lambda_ranking > 0.0 or self.lambda_output > 0.0:
            d.update(
                {
                    "lambda_ranking": float(self.lambda_ranking),
                    "ranking_topk_blocks": int(self.ranking_topk_blocks),
                    "ranking_max_pos_fraction": float(self.ranking_max_pos_fraction),
                    "ranking_hard_neg_blocks": int(self.ranking_hard_neg_blocks),
                    "ranking_margin": float(self.ranking_margin),
                    "lambda_output": float(self.lambda_output),
                    "output_topk_blocks": int(self.output_topk_blocks),
                    "output_support_topk_blocks": int(self.output_support_topk_blocks),
                    "output_max_pos_fraction": float(self.output_max_pos_fraction),
                    "output_gate_tau": float(self.output_gate_tau),
                    "output_rows": int(self.output_rows),
                    "include_teacher_topk_outside_pool": bool(self.include_teacher_topk_outside_pool),
                }
            )
        return d


GADRecallConfig = GADRecallLossConfig
GADRecallDistillationConfig = GADRecallLossConfig
GADLossConfig = GADRecallLossConfig


@dataclass(frozen=True)
class GADRecallHierarchicalConfig:
    """Optional explicit hierarchy knobs for callers that do not build ``HierarchicalConfig``."""

    group_size: int = 4
    candidate_budget: int = 2048
    token_budget: int = 512
    mandatory_sink_blocks: int = 1
    warmup_full_layers: int = 0
    release_after_group: bool = True
    follower_to_leader: Mapping[int, int] | None = None
    reuse_layers: tuple[int, ...] = ()
    skip_reuse_layers: bool = False

    def to_hierarchical_config(self) -> HierarchicalConfig:
        mapping = (
            {int(f): int(l) for f, l in self.follower_to_leader.items()}
            if self.follower_to_leader is not None
            else None
        )
        return HierarchicalConfig(
            group_size=int(self.group_size),
            candidate_budget=int(self.candidate_budget),
            token_budget=int(self.token_budget),
            release_after_group=bool(self.release_after_group),
            mandatory_sink_blocks=int(self.mandatory_sink_blocks),
            warmup_full_layers=int(self.warmup_full_layers),
            follower_to_leader=mapping,
        )


@dataclass(frozen=True)
class CurriculumStage:
    """One sequence-length stage of the staged curriculum."""

    seq_len: int
    tokens: int

    def to_dict(self) -> dict[str, int]:
        return {"seq_len": int(self.seq_len), "tokens": int(self.tokens)}


LengthStage = CurriculumStage


def build_length_curriculum(
    training_cfg: Mapping[str, Any] | None = None,
    *,
    seq_len_override: int | None = None,
    max_tokens: int | None = None,
    target_tokens: int | None = None,
) -> list[CurriculumStage]:
    """Resolve the optional multi-stage length curriculum.

    ``--seq-len`` disables the configured curriculum and forces one stage at that length;
    ``--max-tokens`` caps the summed stage token budget (and provides the budget when a
    single ad-hoc stage is requested).
    """
    cfg = dict(training_cfg or {})
    raw_stages = cfg.get("stages")

    if seq_len_override is not None:
        seq = int(seq_len_override)
        if seq < 1:
            raise ValueError(f"seq_len override must be >= 1, got {seq_len_override}")
        if max_tokens is not None:
            budget = int(max_tokens)
        elif target_tokens is not None:
            budget = int(target_tokens)
        elif raw_stages:
            budget = int(sum(int(stage.get("tokens", 0)) for stage in raw_stages))
        else:
            budget = int(cfg.get("target_tokens", seq))
        if budget < 1:
            raise ValueError(f"curriculum token budget must be >= 1, got {budget}")
        return [CurriculumStage(seq_len=seq, tokens=budget)]

    stages: list[CurriculumStage] = []
    if raw_stages:
        if not isinstance(raw_stages, Sequence) or isinstance(raw_stages, (str, bytes)):
            raise ValueError("training.stages must be a list of {seq_len, tokens} mappings")
        for index, raw in enumerate(raw_stages):
            if not isinstance(raw, Mapping):
                raise ValueError(f"training.stages[{index}] must be a mapping")
            if "seq_len" not in raw or "tokens" not in raw:
                raise ValueError(
                    f"training.stages[{index}] must define both 'seq_len' and 'tokens'"
                )
            seq, tokens = int(raw["seq_len"]), int(raw["tokens"])
            if seq < 1 or tokens < 1:
                raise ValueError(
                    f"training.stages[{index}] values must be >= 1, "
                    f"got seq_len={seq}, tokens={tokens}"
                )
            stages.append(CurriculumStage(seq_len=seq, tokens=tokens))
    else:
        seq = int(cfg.get("seq_len", 8192))
        tokens = int(target_tokens if target_tokens is not None else cfg.get("target_tokens", seq))
        if seq < 1 or tokens < 1:
            raise ValueError(f"curriculum values must be >= 1, got seq_len={seq}, tokens={tokens}")
        stages = [CurriculumStage(seq_len=seq, tokens=tokens)]

    if max_tokens is not None:
        remaining = int(max_tokens)
        if remaining < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        capped: list[CurriculumStage] = []
        for stage in stages:
            if remaining <= 0:
                break
            take = min(stage.tokens, remaining)
            if take > 0:
                capped.append(CurriculumStage(seq_len=stage.seq_len, tokens=take))
                remaining -= take
        stages = capped
        if not stages:
            raise ValueError("max_tokens leaves no curriculum stage")
    return stages


def resolve_length_curriculum(
    config: Mapping[str, Any],
    *,
    seq_len_override: int | None = None,
    max_tokens: int | None = None,
) -> list[CurriculumStage]:
    """Resolve ``config['training']`` (or a bare training mapping) into stages."""
    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    training = config.get("training") if isinstance(config.get("training"), Mapping) else config
    return build_length_curriculum(
        training,  # type: ignore[arg-type]
        seq_len_override=seq_len_override,
        max_tokens=max_tokens,
    )


build_gad_recall_curriculum = build_length_curriculum
resolve_gad_recall_curriculum = resolve_length_curriculum


def validate_length_curriculum(
    stages: Sequence[CurriculumStage], *, block_size: int = 1
) -> None:
    """Reject stages that cannot provide complete micro-blocks."""
    if not stages:
        raise ValueError("curriculum must contain at least one stage")
    r = max(1, int(block_size))
    for index, stage in enumerate(stages):
        if stage.seq_len < 1 or stage.tokens < 1:
            raise ValueError(f"stage {index} must have positive seq_len/tokens")
        if stage.seq_len % r != 0:
            raise ValueError(
                f"stage {index} seq_len={stage.seq_len} must be divisible by block_size={r}"
            )


# ---------------------------------------------------------------------------
# Hierarchical schedule / candidate-pool helpers
# ---------------------------------------------------------------------------


def build_gad_recall_schedule(
    sparse_layers: Iterable[int],
    group_size: int = 4,
    *,
    warmup_full_layers: int = 0,
    follower_to_leader: Mapping[int, int] | None = None,
    reuse_layers: Iterable[int] | None = None,
    skip_reuse_layers: bool = False,
) -> dict[int, LayerSearchPlan]:
    """Build the GAD schedule and optionally remove Phase-5 reuse followers.

    The default (``skip_reuse_layers=False``) trains every follower as ``reindex`` so the
    resulting checkpoint serves both Phase 4 ``g=4`` and selective/adaptive Phase 5 reuse.
    When ``skip_reuse_layers=True``, layers in ``reuse_layers`` are dropped from the
    distillation schedule (leaders cannot be dropped without orphaning followers) and
    ``is_last_in_group`` is recomputed per group so candidate pools still release cleanly.
    """
    mapping = (
        {int(f): int(l) for f, l in follower_to_leader.items()}
        if follower_to_leader is not None
        else None
    )
    schedule = build_layer_search_schedule(
        sparse_layers,
        int(group_size),
        warmup_full_layers=int(warmup_full_layers),
        follower_to_leader=mapping,
    )
    reuse = {int(index) for index in reuse_layers or ()}
    if not reuse:
        return schedule
    unknown = reuse.difference(schedule)
    if unknown:
        raise ValueError(f"reuse_layers={sorted(unknown)} are not in the sparse layer set")
    if not skip_reuse_layers:
        return schedule

    for index in sorted(reuse):
        if schedule[index].mode != "reindex":
            raise ValueError(
                f"reuse layer {index} is a group leader; skipping it would orphan its followers"
            )
    kept = {index: plan for index, plan in schedule.items() if index not in reuse}
    last_by_group: dict[int, int] = {}
    for index, plan in kept.items():
        last_by_group[plan.group_id] = max(last_by_group.get(plan.group_id, -1), index)
    return {
        index: LayerSearchPlan(
            layer_idx=plan.layer_idx,
            group_id=plan.group_id,
            mode=plan.mode,
            leader_layer=plan.leader_layer,
            is_last_in_group=(index == last_by_group[plan.group_id]),
        )
        for index, plan in kept.items()
    }


build_gad_schedule = build_gad_recall_schedule


def _broadcast_block_mask(block_mask: torch.Tensor, valid_mask: torch.Tensor) -> torch.BoolTensor:
    """Broadcast a `[B, N]` block mask across query rows or validate a 3-D mask."""
    if block_mask.ndim == 2:
        if block_mask.shape[0] == valid_mask.shape[0]:
            return block_mask[:, None, :].expand_as(valid_mask).to(torch.bool)
        if valid_mask.shape[0] == 1 and block_mask.shape[0] == valid_mask.shape[1]:
            return block_mask[None, :, :].expand_as(valid_mask).to(torch.bool)
        raise ValueError(
            f"2-D block mask {tuple(block_mask.shape)} cannot broadcast to "
            f"{tuple(valid_mask.shape)}"
        )
    if block_mask.ndim == 3:
        if block_mask.shape != valid_mask.shape:
            raise ValueError(
                f"block mask shape {tuple(block_mask.shape)} != valid mask {tuple(valid_mask.shape)}"
            )
        return block_mask.to(torch.bool)
    raise ValueError(f"block mask must be 2-D or 3-D, got shape {tuple(block_mask.shape)}")


@torch.no_grad()
def mandatory_sink_block_mask(
    block_eligible_mask: torch.BoolTensor,
    block_positions: torch.LongTensor,
    *,
    block_size: int,
    mandatory_sink_blocks: int,
) -> torch.BoolTensor:
    """Return the earliest ``mandatory_sink_blocks`` causal completed blocks per query row."""
    s = int(mandatory_sink_blocks)
    if s <= 0 or block_eligible_mask.shape[-1] == 0:
        return torch.zeros_like(block_eligible_mask)
    r = max(1, int(block_size))
    bpos = block_positions[:, None, :].expand_as(block_eligible_mask)
    sentinel = 1 << 60
    min_pos = torch.where(
        block_eligible_mask,
        bpos.clamp_min(0),
        torch.full_like(bpos, sentinel),
    ).amin(dim=-1, keepdim=True)
    sink_span = s * r
    return block_eligible_mask & (bpos >= min_pos) & (bpos < (min_pos + sink_span))


@torch.no_grad()
def select_leader_candidate_pool(
    block_scores: torch.Tensor,
    block_positions: torch.LongTensor,
    block_eligible_mask: torch.BoolTensor,
    query_positions: torch.LongTensor,
    key_positions: torch.LongTensor,
    effective_mask: torch.BoolTensor,
    token_to_block: torch.LongTensor | None,
    *,
    candidate_budget: int = 2048,
    block_size: int = 4,
    mandatory_sink_blocks: int = 1,
    is_contiguous_blocks: bool | None = None,
) -> torch.BoolTensor:
    """Select the leader's detached Top-``candidate_budget`` completed-block pool.

    Causal mandatory sink blocks are prioritized inside the budget and unioned afterwards
    so sinks remain present even under tiny budgets. The returned boolean mask is detached.
    """
    num_blks = block_eligible_mask.shape[-1]
    if num_blks == 0:
        return torch.zeros_like(block_eligible_mask, dtype=torch.bool)
    r = max(1, int(block_size))
    if is_contiguous_blocks is None:
        expected_blks = key_positions.shape[1] // r if r > 1 else key_positions.shape[1]
        is_contig = is_contiguous_arange(key_positions) and (num_blks == expected_blks)
    else:
        is_contig = bool(is_contiguous_blocks)

    if token_to_block is not None:
        token_to_block_ref = token_to_block
    elif r == 1:
        token_to_block_ref = key_positions
    else:
        raw_blk = torch.div(key_positions, r, rounding_mode="floor")
        token_to_block_ref = torch.where(
            (key_positions >= 0) & (raw_blk < num_blks),
            raw_blk,
            torch.full_like(raw_blk, -1),
        )

    boosted = apply_mandatory_sink_priority(
        block_scores,
        block_positions,
        block_eligible_mask,
        block_size=r,
        mandatory_sink_blocks=int(mandatory_sink_blocks),
    )
    _, pool_blocks, _ = select_topk_blocks_from_scores(
        boosted,
        block_positions,
        block_eligible_mask,
        query_positions,
        key_positions,
        effective_mask,
        token_to_block_ref,
        int(candidate_budget),
        r,
        is_contiguous_blocks=is_contig,
        return_positions=False,
    )
    sinks = mandatory_sink_block_mask(
        block_eligible_mask,
        block_positions,
        block_size=r,
        mandatory_sink_blocks=int(mandatory_sink_blocks),
    )
    return (pool_blocks | sinks) & block_eligible_mask


@torch.no_grad()
def _leader_pool_recall_stats(
    pool_blocks_mask: torch.BoolTensor,
    block_eligible_mask: torch.BoolTensor,
    gold_block_mask: torch.Tensor,
    question_row_mask: torch.BoolTensor | None = None,
) -> tuple[int, int, int]:
    """Return ``(captured_gold_blocks, causal_gold_blocks, active_query_rows)``."""
    if pool_blocks_mask.ndim == 2:
        pool_blocks_mask = pool_blocks_mask.unsqueeze(0)
    if block_eligible_mask.ndim == 2:
        block_eligible_mask = block_eligible_mask.unsqueeze(0)
    if pool_blocks_mask.shape != block_eligible_mask.shape:
        raise ValueError(
            f"pool mask {tuple(pool_blocks_mask.shape)} != eligible mask "
            f"{tuple(block_eligible_mask.shape)}"
        )
    if pool_blocks_mask.shape[-1] == 0:
        return 0, 0, 0
    gold_valid = _broadcast_block_mask(gold_block_mask, block_eligible_mask) & block_eligible_mask
    b, tq, _ = block_eligible_mask.shape
    if question_row_mask is None:
        qrows = torch.ones((b, tq), dtype=torch.bool, device=block_eligible_mask.device)
    else:
        qrows = question_row_mask.unsqueeze(0) if question_row_mask.ndim == 1 else question_row_mask
        if qrows.shape != (b, tq):
            raise ValueError(f"question_row_mask shape {tuple(qrows.shape)} != {(b, tq)}")
        qrows = qrows.to(device=block_eligible_mask.device, dtype=torch.bool)

    active = qrows & gold_valid.any(dim=-1)
    active_count = int(active.sum().item())
    if active_count == 0:
        return 0, 0, 0
    active_3d = active.unsqueeze(-1)
    captured = int((pool_blocks_mask & gold_valid & active_3d).sum().item())
    total = int((gold_valid & active_3d).sum().item())
    return captured, total, active_count


@torch.no_grad()
def compute_leader_gold_pool_recall(
    pool_blocks_mask: torch.BoolTensor,
    block_eligible_mask: torch.BoolTensor,
    gold_block_mask: torch.Tensor,
    question_row_mask: torch.BoolTensor | None = None,
) -> tuple[float, int]:
    """Fraction of causal gold blocks captured in the leader pool ``C_l``.

    Returns ``(recall, active_query_rows)``. Rows without a causal gold block are
    excluded; when no row is active returns ``(0.0, 0)`` (never NaN).
    """
    captured, total, rows = _leader_pool_recall_stats(
        pool_blocks_mask, block_eligible_mask, gold_block_mask, question_row_mask
    )
    return (float(captured) / float(total) if total > 0 else 0.0), rows


@torch.no_grad()
def leader_gold_pool_recall(
    pool_blocks_mask: torch.BoolTensor,
    block_eligible_mask: torch.BoolTensor,
    gold_block_mask: torch.Tensor,
    question_row_mask: torch.BoolTensor | None = None,
) -> float:
    """Metric-only convenience wrapper around :func:`compute_leader_gold_pool_recall`."""
    recall, _rows = compute_leader_gold_pool_recall(
        pool_blocks_mask, block_eligible_mask, gold_block_mask, question_row_mask
    )
    return float(recall)


compute_leader_pool_recall = compute_leader_gold_pool_recall
select_leader_pool = select_leader_candidate_pool


def renormalize_teacher_to_candidates(
    teacher_probs: torch.Tensor,
    cand_slot_idx: torch.LongTensor,
    candidate_mask: torch.BoolTensor,
) -> torch.Tensor:
    """Gather teacher block probabilities onto candidate slots and re-normalize.

    Rows with ``sum <= 1e-12`` inside ``candidate_mask`` (including empty pools) return
    exact FP32 zeros so no NaN/Inf can enter downstream losses.
    """
    if teacher_probs.ndim == 2:
        teacher_probs = teacher_probs.unsqueeze(0)
    if cand_slot_idx.ndim == 2:
        cand_slot_idx = cand_slot_idx.unsqueeze(0)
        candidate_mask = candidate_mask.unsqueeze(0)
    if candidate_mask.ndim != 3:
        raise ValueError("candidate_mask must be [B, Tq, M]")
    if cand_slot_idx.shape != candidate_mask.shape:
        raise ValueError(
            f"candidate slot shape {tuple(cand_slot_idx.shape)} != mask {tuple(candidate_mask.shape)}"
        )
    b, tq, m = cand_slot_idx.shape
    if m == 0 or teacher_probs.shape[-1] == 0:
        return torch.zeros((b, tq, m), dtype=torch.float32, device=teacher_probs.device)
    gathered = torch.gather(
        teacher_probs.detach().to(torch.float32),
        dim=-1,
        index=cand_slot_idx.clamp_min(0).to(teacher_probs.device),
    )
    masked = gathered.masked_fill(~candidate_mask, 0.0)
    mass = masked.sum(dim=-1, keepdim=True)
    return torch.where(mass > 1e-12, masked / mass.clamp_min(1e-12), torch.zeros_like(masked))


@torch.no_grad()
def compute_streaming_block_teacher_probs(
    q_chunk: torch.Tensor,
    key: torch.Tensor,
    q_pos_chunk: torch.LongTensor,
    *,
    scaling: float,
    block_size: int,
    num_blocks: int,
    mode: str = "sum",
    k_chunk_blocks: int = 1024,
) -> torch.Tensor:
    """Compute exact causal block teacher distributions via 2-pass Streaming LSE.

    Never materializes the full ``[B, Hq, Tq, Tk]`` attention matrix. Pass 1 computes
    exact FP32 log-sum-exp per ``(b, head, q)`` across all causal keys ``k_pos <= q_pos``
    (including any trailing incomplete block tokens), and Pass 2 accumulates exact head-mean
    probabilities into completed causal blocks ``k_blk < q_blk`` via ``sum`` or ``max``,
    followed by L1 normalization with a ``sum > 1e-12`` guard.
    """
    if mode not in ("sum", "max"):
        raise ValueError(f"teacher_pool mode must be 'sum' or 'max', got {mode!r}")
    b, hq, m, _d = q_chunk.shape
    _bk, hkv, tk, _dk = key.shape
    device = q_chunk.device
    r = max(1, int(block_size))
    n_rep = hq // hkv
    if num_blocks <= 0 or m == 0:
        return torch.zeros((b, m, max(0, num_blocks)), dtype=torch.float32, device=device)

    k_chunk_tok = max(r, int(k_chunk_blocks) * r)
    q_fp32 = q_chunk.to(torch.float32) * float(scaling)
    # Pass 1: exact online FP32 LSE over all causal tokens 0..tk-1
    running_max = torch.full((b, hq, m), float("-inf"), dtype=torch.float32, device=device)
    running_sum = torch.zeros((b, hq, m), dtype=torch.float32, device=device)

    for k0 in range(0, tk, k_chunk_tok):
        k1 = min(tk, k0 + k_chunk_tok)
        k_slice = key[:, :, k0:k1, :]
        if n_rep > 1:
            k_slice = repeat_kv(k_slice, n_rep)
        scores = torch.matmul(q_fp32, k_slice.to(torch.float32).transpose(2, 3))
        k_pos = torch.arange(k0, k1, device=device, dtype=torch.long)
        causal = k_pos[None, None, :] <= q_pos_chunk[:, :, None]  # [B, M, Kc]
        scores = scores.masked_fill(~causal[:, None, :, :], float("-inf"))
        chunk_max = scores.max(dim=-1).values
        new_max = torch.maximum(running_max, chunk_max)
        # Guard -inf - (-inf) -> 0
        scale_old = torch.where(
            torch.isfinite(new_max),
            torch.exp(running_max - new_max),
            torch.zeros_like(running_max),
        )
        exp_scores = torch.where(
            torch.isfinite(scores),
            torch.exp(scores - new_max.unsqueeze(-1)),
            torch.zeros_like(scores),
        )
        running_sum = running_sum * scale_old + exp_scores.sum(dim=-1)
        running_max = new_max

    lse = torch.where(
        running_sum > 0.0,
        running_max + torch.log(running_sum.clamp_min(1e-30)),
        torch.zeros_like(running_max),
    )

    # Pass 2: exact completed-block probabilities [B, M, num_blocks]
    out_blk = torch.zeros((b, m, num_blocks), dtype=torch.float32, device=device)
    q_blk = torch.div(q_pos_chunk, r, rounding_mode="floor")  # [B, M]
    used_tok = num_blocks * r
    for b0 in range(0, num_blocks, max(1, int(k_chunk_blocks))):
        b1 = min(num_blocks, b0 + max(1, int(k_chunk_blocks)))
        k0 = b0 * r
        k1 = min(used_tok, b1 * r)
        k_slice = key[:, :, k0:k1, :]
        if n_rep > 1:
            k_slice = repeat_kv(k_slice, n_rep)
        scores = torch.matmul(q_fp32, k_slice.to(torch.float32).transpose(2, 3))
        k_pos = torch.arange(k0, k1, device=device, dtype=torch.long)
        k_blk = torch.div(k_pos, r, rounding_mode="floor")
        comp_causal = (k_pos[None, None, :] <= q_pos_chunk[:, :, None]) & (
            k_blk[None, None, :] < q_blk[:, :, None]
        )
        probs = torch.where(
            comp_causal[:, None, :, :],
            torch.exp(scores - lse.unsqueeze(-1)),
            torch.zeros_like(scores),
        )
        head_mean = probs.mean(dim=1)  # [B, M, (b1-b0)*r]
        grouped = head_mean.view(b, m, b1 - b0, r)
        if mode == "sum":
            out_blk[:, :, b0:b1] = grouped.sum(dim=-1)
        else:
            out_blk[:, :, b0:b1] = grouped.max(dim=-1).values

    blk_ids = torch.arange(num_blocks, device=device, dtype=torch.long)
    blk_elig = blk_ids[None, None, :] < q_blk[:, :, None]
    out_blk = out_blk.masked_fill(~blk_elig, 0.0)
    mass = out_blk.sum(dim=-1, keepdim=True)
    return torch.where(mass > 1e-12, out_blk / mass.clamp_min(1e-12), torch.zeros_like(out_blk))


@torch.no_grad()
def _select_leader_candidate_pool_contiguous(
    block_scores: torch.Tensor,
    block_positions: torch.LongTensor,
    block_eligible_mask: torch.BoolTensor,
    q_pos_chunk: torch.LongTensor,
    *,
    candidate_budget: int,
    block_size: int,
    mandatory_sink_blocks: int,
) -> torch.BoolTensor:
    """Select leader's Top-C completed-block pool for contiguous causal sequences without [B, M, Tk] mask."""
    b, m, num_blks = block_eligible_mask.shape
    device = block_eligible_mask.device
    if num_blks == 0 or m == 0:
        return torch.zeros_like(block_eligible_mask, dtype=torch.bool)
    r = max(1, int(block_size))
    boosted = apply_mandatory_sink_priority(
        block_scores,
        block_positions,
        block_eligible_mask,
        block_size=r,
        mandatory_sink_blocks=int(mandatory_sink_blocks),
    )
    tail_len = (q_pos_chunk % r) + 1  # [B, M] in 1..r
    rem_tokens = (int(candidate_budget) - tail_len).clamp_min(0)
    max_past_blks = torch.div(rem_tokens, r, rounding_mode="floor")  # [B, M]
    k_top = min(num_blks, max(1, int(max_past_blks.max().item())))
    masked = boosted.to(torch.float32).masked_fill(~block_eligible_mask, float("-inf"))
    # Match select_topk_blocks_from_scores tie-breaking (prefer larger block_positions on cutoff ties)
    top_vals, top_idx = torch.topk(masked, k=k_top, dim=-1, largest=True, sorted=True)
    row_k = max_past_blks.clamp(min=0, max=k_top)
    kth_slot = (row_k - 1).clamp_min(0).unsqueeze(-1)
    kth_val = torch.gather(top_vals, dim=-1, index=kth_slot)
    row_active = (row_k > 0) & torch.isfinite(kth_val.squeeze(-1))

    strictly_above = block_eligible_mask & row_active.unsqueeze(-1) & (masked > kth_val)
    at_kth = block_eligible_mask & row_active.unsqueeze(-1) & (masked == kth_val)
    n_above = strictly_above.sum(dim=-1)
    n_at = at_kth.sum(dim=-1)
    need = (row_k - n_above).clamp_min(0)
    if bool((row_active & ((n_above + n_at) > row_k)).any().item()):
        bpos_fp32 = block_positions.clamp_min(0).to(torch.float32)[:, None, :].expand(b, m, num_blks)
        tie_scores = bpos_fp32.masked_fill(~at_kth, float("-inf"))
        _, tie_idx = torch.topk(tie_scores, k=k_top, dim=-1)
        ranks = torch.arange(k_top, device=device, dtype=torch.long).view(1, 1, k_top)
        tie_keep = (ranks < need.unsqueeze(-1)) & row_active.unsqueeze(-1)
        tie_mask = torch.zeros_like(block_eligible_mask, dtype=torch.bool)
        tie_mask.scatter_(dim=-1, index=tie_idx, src=tie_keep)
        pool_blocks = strictly_above | (tie_mask & at_kth)
    else:
        pool_blocks = strictly_above | at_kth

    dense_override = ((q_pos_chunk + 1) <= int(candidate_budget)).unsqueeze(-1)
    pool_blocks = torch.where(dense_override, block_eligible_mask, pool_blocks)
    sinks = mandatory_sink_block_mask(
        block_eligible_mask,
        block_positions,
        block_size=r,
        mandatory_sink_blocks=int(mandatory_sink_blocks),
    )
    return (pool_blocks | sinks) & block_eligible_mask


# ---------------------------------------------------------------------------
# Distillation backend
# ---------------------------------------------------------------------------


@dataclass
class _LeaderPoolState:
    layer_idx: int
    group_id: int
    pool_blocks_mask: torch.BoolTensor
    num_blocks: int
    active_row_indices: torch.LongTensor | None = None


class GADRecallDistillationBackend:
    """Frozen-backbone GAD backend combining leader/follower recall distillation.

    Computes block keys once per layer and streams dense teacher aggregation, leader pool
    selection, candidate-restricted follower scoring, and loss backward chunk-by-chunk
    without buffering full ``[B, Tq, N_blk]`` teacher matrices across chunks. All loss
    denominators are precomputed over the whole sequence so gradients are invariant to
    ``query_chunk_size``.
    """

    def __init__(
        self,
        indexer_bank: IndexerBank,
        loss_config: GADRecallLossConfig | None = None,
        group_size: int = 4,
        *,
        candidate_budget: int = 2048,
        token_budget: int = 512,
        mandatory_sink_blocks: int = 1,
        follower_to_leader: Mapping[int, int] | None = None,
        warmup_full_layers: int = 0,
        release_after_group: bool | None = None,
        reuse_layers: Iterable[int] | None = None,
        skip_reuse_layers: bool = False,
        config: GADRecallLossConfig | None = None,
        hierarchical_config: HierarchicalConfig | GADRecallHierarchicalConfig | None = None,
        hcfg: HierarchicalConfig | GADRecallHierarchicalConfig | None = None,
        grad_accum_steps: int = 1,
        backward_enabled: bool = True,
        teacher_pool: str | None = None,
        use_streaming_teacher: bool = False,
        k_chunk_blocks: int = 1024,
    ) -> None:
        if loss_config is not None and config is not None:
            raise ValueError("Pass either loss_config or config, not both")
        lcfg = loss_config or config or GADRecallLossConfig()
        lcfg.validate()
        self.loss_config = lcfg
        self.indexer_bank = indexer_bank
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.backward_enabled = bool(backward_enabled)
        self.use_streaming_teacher = bool(use_streaming_teacher)
        self.k_chunk_blocks = max(1, int(k_chunk_blocks))

        resolved_hcfg = hierarchical_config or hcfg
        if isinstance(resolved_hcfg, GADRecallHierarchicalConfig):
            resolved_hcfg = resolved_hcfg.to_hierarchical_config()
        if resolved_hcfg is None:
            mapping = (
                {int(f): int(l) for f, l in follower_to_leader.items()}
                if follower_to_leader is not None
                else None
            )
            resolved_hcfg = HierarchicalConfig(
                group_size=int(group_size),
                candidate_budget=int(candidate_budget),
                token_budget=int(token_budget),
                release_after_group=True if release_after_group is None else bool(release_after_group),
                mandatory_sink_blocks=int(mandatory_sink_blocks),
                warmup_full_layers=int(warmup_full_layers),
                follower_to_leader=mapping,
            )
        resolved_hcfg.validate()
        self.hierarchical_config = resolved_hcfg
        self.group_size = int(resolved_hcfg.group_size)
        self.candidate_budget = int(resolved_hcfg.candidate_budget)
        self.token_budget = int(resolved_hcfg.token_budget)
        self.mandatory_sink_blocks = int(resolved_hcfg.mandatory_sink_blocks)
        self.release_after_group = (
            bool(resolved_hcfg.release_after_group)
            if release_after_group is None
            else bool(release_after_group)
        )
        self.reuse_layers = tuple(sorted({int(i) for i in reuse_layers or ()}))
        self.skip_reuse_layers = bool(skip_reuse_layers)
        self.schedule = build_gad_recall_schedule(
            indexer_bank.layer_indices,
            self.group_size,
            warmup_full_layers=resolved_hcfg.warmup_full_layers,
            follower_to_leader=resolved_hcfg.follower_to_leader,
            reuse_layers=self.reuse_layers,
            skip_reuse_layers=self.skip_reuse_layers,
        )
        if not self.schedule:
            raise ValueError("GAD recall schedule is empty after reuse-layer filtering")
        self.teacher_pool = str(
            teacher_pool
            or lcfg.teacher_pool
            or getattr(indexer_bank.config, "teacher_pool", "sum")
        )
        if self.teacher_pool not in ("sum", "max"):
            raise ValueError(f"teacher_pool must be 'sum' or 'max', got {self.teacher_pool!r}")
        self._first_schedule_layer = min(self.schedule)
        self._leader_states: dict[int, _LeaderPoolState] = {}
        self.last_layer_metrics: dict[int, dict[str, float]] = {}
        self.last_leader_gold_pool_recall = 0.0
        self.last_leader_gold_pool_recall_by_layer: dict[int, float] = {}
        self._pool_captured = 0
        self._pool_total = 0
        self._pool_rows = 0
        self.last_teacher_time_s = 0.0
        self._current_labels: SampleRecallLabels | None = None
        self._current_step = 0
        self._current_seed = 42

    @property
    def leader_pool_masks(self) -> dict[int, torch.BoolTensor]:
        """Detached candidate-pool masks currently held per active group id."""
        return {gid: state.pool_blocks_mask for gid, state in self._leader_states.items()}

    def reset_step_stats(self) -> None:
        self._leader_states.clear()
        self.last_layer_metrics.clear()
        self.last_leader_gold_pool_recall = 0.0
        self.last_leader_gold_pool_recall_by_layer.clear()
        self._pool_captured = 0
        self._pool_total = 0
        self._pool_rows = 0
        self.last_teacher_time_s = 0.0

    def set_step_context(
        self,
        *,
        labels: SampleRecallLabels | None,
        step: int,
        seed: int = 42,
    ) -> None:
        self._current_labels = labels
        self._current_step = int(step)
        self._current_seed = int(seed)
        self.reset_step_stats()

    def _compress_block_keys(
        self,
        layer_indexer: TokenIndexer,
        hidden_det: torch.Tensor,
        q_pos: torch.LongTensor,
        k_pos: torch.LongTensor,
        effective_mask: torch.BoolTensor,
    ) -> tuple[torch.Tensor, Any | None]:
        r = int(self.indexer_bank.config.block_size)
        if r == 1:
            return layer_indexer.project_k(hidden_det, k_pos), None
        raw_k = layer_indexer.project_k_raw(hidden_det)
        comp = compress_keys_to_blocks(
            raw_k,
            q_pos,
            k_pos,
            effective_mask,
            r,
            k_norm=layer_indexer.k_norm,
            rope_theta=layer_indexer.config.rope_theta,
            rotary_dim=layer_indexer.config.rotary_dim,
            pre_pool_k_norm=layer_indexer.config.pre_pool_k_norm,
            rms_norm_eps=layer_indexer.config.rms_norm_eps,
        )
        return comp.block_keys, comp

    @staticmethod
    def _label_block_mask(
        block_ids: Iterable[int], num_blocks: int, device: torch.device, batch: int
    ) -> torch.BoolTensor:
        mask = torch.zeros((batch, num_blocks), dtype=torch.bool, device=device)
        valid = [int(bid) for bid in block_ids if 0 <= int(bid) < num_blocks]
        if valid:
            mask[:, valid] = True
        return mask

    def _answer_and_decoy_masks(
        self, num_blocks: int, device: torch.device, batch: int
    ) -> tuple[torch.BoolTensor, torch.BoolTensor]:
        labels = self._current_labels
        if labels is None or num_blocks == 0:
            empty = torch.zeros((batch, num_blocks), dtype=torch.bool, device=device)
            return empty, empty
        return (
            self._label_block_mask(labels.answer_block_ids, num_blocks, device, batch),
            self._label_block_mask(labels.decoy_block_ids, num_blocks, device, batch),
        )

    def _question_row_mask(
        self, batch: int, seq_len: int, device: torch.device
    ) -> torch.BoolTensor:
        mask = torch.zeros((batch, seq_len), dtype=torch.bool, device=device)
        labels = self._current_labels
        if labels is not None and labels.question_end_token > labels.question_start_token:
            start = max(0, min(seq_len, int(labels.question_start_token)))
            end = max(start, min(seq_len, int(labels.question_end_token)))
            mask[:, start:end] = True
        return mask

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        validate_attention_inputs(inputs)
        layer_idx = int(inputs.layer_idx)
        plan = self.schedule.get(layer_idx)
        if plan is None or not self.indexer_bank.has_layer(layer_idx):
            return dense_attention_reference(
                inputs, query_chunk_size=query_chunk_size, observer=observer
            )
        if inputs.hidden_states is None:
            raise ValueError("GADRecallDistillationBackend requires inputs.hidden_states.")
        if inputs.hidden_states.shape[1] != inputs.key.shape[2]:
            raise ValueError(
                "GAD recall distillation requires Tq == Tk "
                f"(hidden {inputs.hidden_states.shape[1]} != Tk {inputs.key.shape[2]})"
            )
        if layer_idx == self._first_schedule_layer:
            self.reset_step_stats()

        layer_indexer = self.indexer_bank.get_layer(layer_idx)
        r = int(self.indexer_bank.config.block_size)
        b, hq, tq, _d = inputs.query.shape
        _bk, hkv, tk, _dk = inputs.key.shape
        dv = inputs.value.shape[-1]
        n_rep = hq // hkv
        device = inputs.query.device
        is_leader = plan.mode == "full"
        lcfg = self.loss_config

        if (
            self.use_streaming_teacher
            and inputs.all_valid_mask
            and observer is None
            and r > 1
            and tq == tk
            and is_contiguous_arange(inputs.key_positions)
            and bool(torch.equal(inputs.query_positions, inputs.key_positions))
        ):
            return self._forward_streaming_contiguous_causal(
                inputs=inputs,
                plan=plan,
                layer_indexer=layer_indexer,
                query_chunk_size=query_chunk_size,
            )

        logical_causal = (
            (inputs.query_positions[:, :, None] >= 0)
            & (inputs.key_positions[:, None, :] >= 0)
            & (inputs.key_positions[:, None, :] <= inputs.query_positions[:, :, None])
        )
        effective_mask = inputs.valid_mask & logical_causal

        if query_chunk_size is None or query_chunk_size <= 0 or tq <= query_chunk_size:
            chunk_bounds = [(0, tq)]
        else:
            chunk_bounds = [
                (start, min(start + query_chunk_size, tq))
                for start in range(0, tq, query_chunk_size)
            ]

        q_row_mask = self._question_row_mask(b, tq, device)
        kl_row_sel = sample_kl_query_rows(
            tq,
            q_row_mask if self._current_labels is not None else None,
            kl_rows=lcfg.kl_rows,
            seed=self._current_seed,
            step=self._current_step,
            device=device,
        )

        out_full = torch.empty((b, hq, tq, dv), dtype=inputs.query.dtype, device=device)
        hidden_det = inputs.hidden_states.detach()

        with torch.no_grad():
            k_rep = repeat_kv(inputs.key, n_rep)
            v_rep = repeat_kv(inputs.value, n_rep)
            k_rep_t = k_rep.transpose(2, 3)

        # Compress/project block keys ONCE per layer (grad-enabled only when backward runs).
        grad_ctx = torch.enable_grad() if self.backward_enabled else torch.no_grad()
        with grad_ctx:
            k_full, comp = self._compress_block_keys(
                layer_indexer, hidden_det, inputs.query_positions, inputs.key_positions, effective_mask
            )
        if r == 1:
            n_blk = tk
            blk_pos = inputs.key_positions
            blk_elig_full = effective_mask
            tok2blk: torch.LongTensor | None = None
            blk_seg: torch.LongTensor | None = None
            is_contig = True
            k_blk_all: torch.LongTensor | None = None
        else:
            assert comp is not None
            n_blk = comp.num_blocks
            blk_pos = comp.block_positions
            blk_elig_full = comp.block_eligible_mask
            tok2blk = comp.token_to_block
            blk_seg = comp.block_segment_ids
            is_contig = comp.is_contiguous_blocks
            k_blk_all = torch.div(inputs.key_positions, r, rounding_mode="floor")

        ans_blk, dec_blk = self._answer_and_decoy_masks(n_blk, device, b)

        # Resolve follower candidate mask and precompute chunk-invariant global denominators.
        leader_pool: _LeaderPoolState | None = None
        pool_eff_full: torch.BoolTensor | None = None
        if not is_leader:
            leader_pool = self._leader_states.get(plan.group_id)
            if leader_pool is None:
                raise RuntimeError(
                    f"Missing leader candidate pool for group {plan.group_id} at "
                    f"follower layer {layer_idx}"
                )
            if leader_pool.pool_blocks_mask.shape != (b, tq, n_blk):
                raise RuntimeError(
                    f"Leader pool shape {tuple(leader_pool.pool_blocks_mask.shape)} != "
                    f"follower block grid {(b, tq, n_blk)} at layer {layer_idx}"
                )
            pool_eff_full = leader_pool.pool_blocks_mask & blk_elig_full
            valid_full = pool_eff_full
        else:
            valid_full = blk_elig_full

        with torch.no_grad():
            if n_blk > 0:
                total_kl = int(
                    ((valid_full & kl_row_sel[None, :, None]).sum(dim=-1) >= 2).sum().item()
                )
                ans_valid_full = ans_blk[:, None, :] & valid_full
                total_answer = int(
                    (q_row_mask & ans_valid_full.any(dim=-1) & (valid_full.sum(dim=-1) >= 2))
                    .sum()
                    .item()
                )
                dec_clean_full = dec_blk[:, None, :] & valid_full & (~ans_valid_full)
                total_margin = int(
                    (q_row_mask & ans_valid_full.any(dim=-1) & dec_clean_full.any(dim=-1))
                    .sum()
                    .item()
                )
                if not is_leader:
                    assert pool_eff_full is not None
                    cand_blocks_total = int(pool_eff_full.sum().item())
                    cand_rows_total = int((pool_eff_full.sum(dim=-1) > 0).sum().item())
                else:
                    cand_blocks_total = 0
                    cand_rows_total = 0
            else:
                total_kl = 0
                total_answer = 0
                total_margin = 0
                cand_blocks_total = 0
                cand_rows_total = 0

        accum = max(1, self.grad_accum_steps)
        kl_scale = float(lcfg.lambda_kl) / (max(1, total_kl) * accum)
        ans_scale = float(lcfg.lambda_answer) / (max(1, total_answer) * accum)
        margin_scale = float(lcfg.mu_margin) / (max(1, total_margin) * accum)

        need_leader_pool_tensor = is_leader and (not plan.is_last_in_group)
        pool_mask: torch.BoolTensor | None = (
            torch.zeros((b, tq, n_blk), dtype=torch.bool, device=device)
            if need_leader_pool_tensor
            else None
        )
        measure_leader_recall = is_leader and (self._current_labels is not None) and (n_blk > 0)

        if n_blk > 0 and self.backward_enabled and k_full.requires_grad:
            k_leaf = k_full.detach().requires_grad_(True)
        else:
            k_leaf = k_full

        kl_sum_val = 0.0
        kl_cnt_val = 0
        ans_sum_val = 0.0
        ans_cnt_val = 0
        margin_sum_val = 0.0
        margin_cnt_val = 0
        overlap_blocks = 0
        total_decoy_blocks = 0
        leader_pool_captured = 0
        leader_pool_total = 0
        leader_pool_rows = 0
        leader_pool_blocks_sum = 0
        leader_pool_cand_rows = 0

        for start, end in chunk_bounds:
            q_pos_c = inputs.query_positions[:, start:end]
            mask_c = effective_mask[:, start:end, :]
            with torch.no_grad():
                q_chunk = inputs.query[:, :, start:end, :]
                scores = torch.matmul(q_chunk, k_rep_t) * inputs.scaling
                dense_scores_fp32 = scores.to(torch.float32).masked_fill(
                    ~mask_c[:, None, :, :], float("-inf")
                )
                has_valid = mask_c[:, None, :, :].any(dim=-1, keepdim=True)
                dense_probs_fp32 = torch.softmax(dense_scores_fp32, dim=-1)
                dense_probs_fp32 = torch.where(
                    has_valid, dense_probs_fp32, torch.zeros_like(dense_probs_fp32)
                )
                teacher_a = dense_probs_fp32.mean(dim=1)
                if observer is not None:
                    observer.on_attention_chunk(
                        layer_idx, q_pos_c, inputs.key_positions, dense_probs_fp32, mask_c
                    )
                out_full[:, :, start:end, :] = torch.matmul(
                    dense_probs_fp32.to(inputs.query.dtype), v_rep
                )

            if n_blk == 0:
                continue

            q_row_c = q_row_mask[:, start:end]
            kl_sel_c = kl_row_sel[start:end]
            blk_elig_c = blk_elig_full[:, start:end, :]
            has_q_c = bool(q_row_c.any().item())
            need_kl_c = lcfg.lambda_kl > 0.0 and bool(kl_sel_c.any().item())
            need_ans_c = lcfg.lambda_answer > 0.0 and total_answer > 0 and has_q_c
            need_mar_c = lcfg.mu_margin > 0.0 and total_margin > 0 and has_q_c
            need_loss_c = need_kl_c or need_ans_c or need_mar_c
            need_pool_c = need_leader_pool_tensor or (measure_leader_recall and has_q_c)

            if not need_loss_c and not need_pool_c:
                continue

            # Aggregate dense teacher onto blocks only when KL needs it.
            teacher_c: torch.Tensor | None = None
            if need_kl_c:
                with torch.no_grad():
                    if r == 1:
                        teacher_c = aggregate_teacher_to_blocks(
                            teacher_a,
                            mask_c,
                            inputs.key_positions,
                            n_blk,
                            blk_elig_c,
                            block_size=1,
                            is_contiguous=True,
                            mode=self.teacher_pool,
                        )
                    else:
                        assert k_blk_all is not None and tok2blk is not None
                        q_blk_c = torch.div(q_pos_c, r, rounding_mode="floor")
                        comp_valid_c = mask_c & (k_blk_all[:, None, :] < q_blk_c[:, :, None])
                        teacher_c = aggregate_teacher_to_blocks(
                            teacher_a,
                            comp_valid_c,
                            tok2blk,
                            n_blk,
                            blk_elig_c,
                            block_size=r,
                            is_contiguous=is_contig,
                            mode=self.teacher_pool,
                        )

            h_c = hidden_det[:, start:end, :]
            if is_leader:
                score_ctx = (
                    torch.enable_grad()
                    if (need_loss_c and self.backward_enabled)
                    else torch.no_grad()
                )
                with score_ctx:
                    idx_scores = layer_indexer.score_chunk(h_c, q_pos_c, k_leaf)
                if need_pool_c:
                    with torch.no_grad():
                        pool_c = select_leader_candidate_pool(
                            idx_scores.detach(),
                            blk_pos,
                            blk_elig_c,
                            q_pos_c,
                            inputs.key_positions,
                            mask_c,
                            tok2blk,
                            candidate_budget=self.candidate_budget,
                            block_size=r,
                            mandatory_sink_blocks=self.mandatory_sink_blocks,
                            is_contiguous_blocks=is_contig,
                        )
                        if pool_mask is not None:
                            pool_mask[:, start:end, :] = pool_c
                            leader_pool_blocks_sum += int(pool_c.sum().item())
                            leader_pool_cand_rows += int((pool_c.sum(dim=-1) > 0).sum().item())
                        if measure_leader_recall and has_q_c:
                            c_cap, c_tot, c_rows = _leader_pool_recall_stats(
                                pool_c, blk_elig_c, ans_blk, q_row_c
                            )
                            leader_pool_captured += c_cap
                            leader_pool_total += c_tot
                            leader_pool_rows += c_rows
                if not need_loss_c:
                    continue
                valid_c = blk_elig_c
                teacher_target = teacher_c
                ans_mask_c: torch.BoolTensor = ans_blk
                dec_mask_c: torch.BoolTensor = dec_blk
            else:
                assert pool_eff_full is not None
                with torch.no_grad():
                    pool_c = pool_eff_full[:, start:end, :]
                    cand_pos, cand_seg = extract_candidate_pool_from_mask(pool_c, blk_pos, blk_seg)
                    cand_slot_idx, cand_elig, _ = map_candidate_pool_to_block_slots(
                        cand_pos,
                        cand_seg,
                        blk_pos,
                        blk_seg,
                        blk_elig_c,
                        block_size=r,
                        is_contiguous_blocks=is_contig,
                    )
                    teacher_target = (
                        renormalize_teacher_to_candidates(teacher_c, cand_slot_idx, cand_elig)
                        if teacher_c is not None
                        else None
                    )
                    safe_slots = cand_slot_idx.clamp_min(0)
                    ans_mask_c = (
                        torch.gather(
                            ans_blk[:, None, :].expand(b, end - start, n_blk),
                            dim=-1,
                            index=safe_slots,
                        )
                        & cand_elig
                    )
                    dec_mask_c = (
                        torch.gather(
                            dec_blk[:, None, :].expand(b, end - start, n_blk),
                            dim=-1,
                            index=safe_slots,
                        )
                        & cand_elig
                    )
                    valid_c = cand_elig

                score_ctx = torch.enable_grad() if self.backward_enabled else torch.no_grad()
                with score_ctx:
                    idx_scores = layer_indexer.score_candidates(h_c, q_pos_c, k_leaf, cand_slot_idx)

            loss_ctx = torch.enable_grad() if self.backward_enabled else torch.no_grad()
            with loss_ctx:
                chunk_loss = (idx_scores.to(torch.float32) * 0.0).sum()
                has_grad_term = False

                if need_kl_c and teacher_target is not None:
                    has_t_mass = teacher_target.sum(dim=-1) > 1e-12
                    kl_mask_c = valid_c & kl_sel_c[None, :, None] & has_t_mass.unsqueeze(-1)
                    if lcfg.restrict_kl:
                        kl_s, kl_c = compute_restricted_kl_loss(
                            idx_scores,
                            teacher_target,
                            kl_mask_c,
                            lcfg.restrict_topk_blocks,
                            mode=lcfg.restrict_kl_mode,
                        )
                    else:
                        kl_s, kl_c = compute_indexer_kl_loss(idx_scores, teacher_target, kl_mask_c)
                    kl_sum_val += float(kl_s.detach().item())
                    kl_cnt_val += int(kl_c)
                    if kl_c > 0:
                        chunk_loss = chunk_loss + kl_s * kl_scale
                        has_grad_term = True

                if need_ans_c:
                    ans_s, ans_c = compute_answer_mass_loss(idx_scores, valid_c, ans_mask_c, q_row_c)
                    ans_sum_val += float(ans_s.detach().item())
                    ans_cnt_val += int(ans_c)
                    if ans_c > 0:
                        chunk_loss = chunk_loss + ans_s * ans_scale
                        has_grad_term = True

                if need_mar_c:
                    m_s, m_c, ov = compute_decoy_margin_loss(
                        idx_scores,
                        valid_c,
                        ans_mask_c,
                        dec_mask_c,
                        q_row_c,
                        margin=float(lcfg.margin),
                    )
                    margin_sum_val += float(m_s.detach().item())
                    margin_cnt_val += int(m_c)
                    if is_leader:
                        overlap_blocks = max(overlap_blocks, int(ov["overlap_blocks"]))
                        total_decoy_blocks = max(total_decoy_blocks, int(ov["total_decoy_blocks"]))
                    else:
                        overlap_blocks += int(ov["overlap_blocks"])
                        total_decoy_blocks += int(ov["total_decoy_blocks"])
                    if m_c > 0:
                        chunk_loss = chunk_loss + m_s * margin_scale
                        has_grad_term = True

                if self.backward_enabled and has_grad_term:
                    chunk_loss.backward()

        if self.backward_enabled and n_blk > 0 and k_full.requires_grad and k_leaf.grad is not None:
            k_full.backward(k_leaf.grad)

        if pool_mask is not None:
            self._leader_states[plan.group_id] = _LeaderPoolState(
                layer_idx=layer_idx,
                group_id=plan.group_id,
                pool_blocks_mask=pool_mask.detach(),
                num_blocks=n_blk,
            )
            cand_blocks_total = leader_pool_blocks_sum
            cand_rows_total = leader_pool_cand_rows
        elif not is_leader and self.release_after_group and plan.is_last_in_group:
            self._leader_states.pop(plan.group_id, None)

        if measure_leader_recall:
            self._pool_captured += leader_pool_captured
            self._pool_total += leader_pool_total
            self._pool_rows += leader_pool_rows
            layer_recall = (
                float(leader_pool_captured) / float(leader_pool_total)
                if leader_pool_total > 0
                else 0.0
            )
            self.last_leader_gold_pool_recall_by_layer[layer_idx] = layer_recall
            self.last_leader_gold_pool_recall = (
                float(self._pool_captured) / float(self._pool_total)
                if self._pool_total > 0
                else 0.0
            )
        else:
            layer_recall = 0.0

        avg_pool_blocks = float(cand_blocks_total) / float(max(1, cand_rows_total))
        self.last_layer_metrics[layer_idx] = {
            "is_leader": 1.0 if is_leader else 0.0,
            "kl": (kl_sum_val / kl_cnt_val) if kl_cnt_val > 0 else 0.0,
            "kl_active_rows": float(kl_cnt_val),
            "answer_loss": (ans_sum_val / ans_cnt_val) if ans_cnt_val > 0 else 0.0,
            "answer_active_rows": float(ans_cnt_val),
            "margin_loss": (margin_sum_val / margin_cnt_val) if margin_cnt_val > 0 else 0.0,
            "margin_active_rows": float(margin_cnt_val),
            "overlap_blocks": float(overlap_blocks),
            "total_decoy_blocks": float(total_decoy_blocks),
            "candidate_pool_blocks": avg_pool_blocks,
            "candidate_pool_tokens": float(r) * avg_pool_blocks,
            "candidate_pool_rows": float(cand_rows_total),
            "leader_gold_pool_recall": float(layer_recall),
            "leader_gold_pool_captured": float(leader_pool_captured),
            "leader_gold_pool_total": float(leader_pool_total),
            "leader_gold_pool_rows": float(leader_pool_rows),
        }
        return AttentionOutput(output=out_full, selected_positions=None, diagnostics={})

    def _forward_streaming_contiguous_causal(
        self,
        *,
        inputs: AttentionInputs,
        plan: LayerSearchPlan,
        layer_indexer: TokenIndexer,
        query_chunk_size: int | None,
    ) -> AttentionOutput:
        """O(1)-attention-matrix long-context fast path using SDPA + Streaming LSE + active-row subsetting.

        Mathematically equivalent to the legacy dense path for unpadded contiguous causal
        sequences, while avoiding ``[B, Tq, Tk]`` and ``[B, Tq, N_blk]`` materialization so
        8K->64K 9B distillation fits comfortably inside a single A100-80GB.
        """
        layer_idx = int(inputs.layer_idx)
        r = int(self.indexer_bank.config.block_size)
        b, hq, tq, _d = inputs.query.shape
        _bk, hkv, tk, _dk = inputs.key.shape
        device = inputs.query.device
        is_leader = plan.mode == "full"
        lcfg = self.loss_config

        # 1. Exact Dense BF16 backbone output via Flash/Memory-Efficient SDPA (no [B, Hq, Tq, Tk]!)
        with torch.no_grad():
            if hq == hkv:
                out_full = F.scaled_dot_product_attention(
                    inputs.query, inputs.key, inputs.value, is_causal=True, scale=inputs.scaling
                )
            else:
                try:
                    out_full = F.scaled_dot_product_attention(
                        inputs.query,
                        inputs.key,
                        inputs.value,
                        is_causal=True,
                        scale=inputs.scaling,
                        enable_gqa=True,
                    )
                except TypeError:
                    n_rep = hq // hkv
                    out_full = F.scaled_dot_product_attention(
                        inputs.query,
                        repeat_kv(inputs.key, n_rep),
                        repeat_kv(inputs.value, n_rep),
                        is_causal=True,
                        scale=inputs.scaling,
                    )

        hidden_det = inputs.hidden_states.detach()
        n_blk = tk // r

        # 2. Compress block keys ONCE per layer without constructing [B, Tq, Tk] masks
        grad_ctx = torch.enable_grad() if self.backward_enabled else torch.no_grad()
        with grad_ctx:
            if n_blk == 0:
                k_full = hidden_det.new_empty((b, layer_indexer.config.num_k_heads, 0, layer_indexer.config.head_dim))
            else:
                raw_k = layer_indexer.project_k_raw(hidden_det)
                used = n_blk * r
                raw_used = raw_k[:, :, :used, :].view(
                    b, layer_indexer.config.num_k_heads, n_blk, r, layer_indexer.config.head_dim
                ).to(torch.float32)
                if layer_indexer.config.pre_pool_k_norm:
                    raw_used = rms_normalize_no_weight(raw_used, eps=layer_indexer.config.rms_norm_eps)
                pooled = raw_used.mean(dim=3).to(raw_k.dtype)
                blk_normed = layer_indexer.k_norm(pooled) if layer_indexer.k_norm is not None else pooled
                blk_pos = (
                    (torch.arange(n_blk, device=device, dtype=torch.long) * r)
                    .unsqueeze(0)
                    .expand(b, n_blk)
                    .clone()
                )
                k_full = apply_rope_from_positions(
                    blk_normed,
                    blk_pos,
                    layer_indexer.config.rope_theta,
                    rotary_dim=layer_indexer.config.rotary_dim,
                )
        if n_blk == 0:
            blk_pos = torch.empty((b, 0), dtype=torch.long, device=device)

        q_row_mask = self._question_row_mask(b, tq, device)
        kl_row_sel = sample_kl_query_rows(
            tq,
            q_row_mask if self._current_labels is not None else None,
            kl_rows=lcfg.kl_rows,
            seed=self._current_seed,
            step=self._current_step,
            device=device,
        )
        ans_blk, dec_blk = self._answer_and_decoy_masks(n_blk, device, b)

        # 3. Subset strictly to active rows (sampled KL rows U question rows)
        active_1d = kl_row_sel | q_row_mask.any(dim=0)
        active_idx = torch.nonzero(active_1d, as_tuple=False).squeeze(-1)  # [M]
        m_active = int(active_idx.shape[0])

        leader_pool: _LeaderPoolState | None = None
        pool_eff_active: torch.BoolTensor | None = None
        if not is_leader:
            leader_pool = self._leader_states.get(plan.group_id)
            if leader_pool is None:
                raise RuntimeError(
                    f"Missing leader candidate pool for group {plan.group_id} at "
                    f"follower layer {layer_idx}"
                )
            if leader_pool.active_row_indices is None or not bool(
                torch.equal(leader_pool.active_row_indices, active_idx)
            ):
                raise RuntimeError(
                    f"Leader active_row_indices mismatch for group {plan.group_id} at layer {layer_idx}"
                )
            pool_eff_active = leader_pool.pool_blocks_mask

        # 4. Precompute exact chunk-invariant global denominators over active rows
        with torch.no_grad():
            if n_blk > 0 and m_active > 0:
                q_pos_act = inputs.query_positions[:, active_idx]  # [B, M]
                q_blk_act = torch.div(q_pos_act, r, rounding_mode="floor")  # [B, M]
                q_row_act = q_row_mask[:, active_idx]  # [B, M]
                kl_sel_act = kl_row_sel[active_idx]  # [M]
                blk_ids = torch.arange(n_blk, device=device, dtype=torch.long)
                blk_elig_act = blk_ids[None, None, :] < q_blk_act[:, :, None]  # [B, M, N_blk]
                if not is_leader:
                    assert pool_eff_active is not None
                    pool_eff_active = pool_eff_active & blk_elig_act
                    valid_act = pool_eff_active
                else:
                    valid_act = blk_elig_act
                total_kl = int(
                    ((valid_act & kl_sel_act[None, :, None]).sum(dim=-1) >= 2).sum().item()
                )
                ans_valid_act = ans_blk[:, None, :] & valid_act
                total_answer = int(
                    (q_row_act & ans_valid_act.any(dim=-1) & (valid_act.sum(dim=-1) >= 2))
                    .sum()
                    .item()
                )
                dec_clean_act = dec_blk[:, None, :] & valid_act & (~ans_valid_act)
                total_margin = int(
                    (q_row_act & ans_valid_act.any(dim=-1) & dec_clean_act.any(dim=-1))
                    .sum()
                    .item()
                )
                if not is_leader:
                    assert pool_eff_active is not None
                    cand_blocks_total = int(pool_eff_active.sum().item())
                    cand_rows_total = int((pool_eff_active.sum(dim=-1) > 0).sum().item())
                else:
                    cand_blocks_total = 0
                    cand_rows_total = 0
            else:
                total_kl = 0
                total_answer = 0
                total_margin = 0
                cand_blocks_total = 0
                cand_rows_total = 0
                blk_elig_act = torch.zeros((b, m_active, n_blk), dtype=torch.bool, device=device)

        accum = max(1, self.grad_accum_steps)
        kl_scale = float(lcfg.lambda_kl) / (max(1, total_kl) * accum)
        ans_scale = float(lcfg.lambda_answer) / (max(1, total_answer) * accum)
        margin_scale = float(lcfg.mu_margin) / (max(1, total_margin) * accum)

        # Deterministic sub-sampling of rows for Attention Output Distillation (keeps VRAM/speed tight)
        if lcfg.lambda_output > 0.0 and m_active > 0 and n_blk > 0:
            kl_act_mask = kl_row_sel[active_idx] & (blk_elig_act.sum(dim=-1)[0] >= 2)
            kl_act_pos = torch.nonzero(kl_act_mask, as_tuple=False).squeeze(-1).tolist()
            n_out_target = min(int(lcfg.output_rows), len(kl_act_pos))
            out_row_act = torch.zeros((m_active,), dtype=torch.bool, device=device)
            if n_out_target > 0:
                rng_out = random.Random(int(self._current_seed) * 1_000_033 + int(self._current_step) * 7_919 + layer_idx * 97)
                chosen_out = rng_out.sample(kl_act_pos, n_out_target)
                out_row_act[chosen_out] = True
            total_out = max(1, int(out_row_act.sum().item()) * b)
        else:
            out_row_act = torch.zeros((m_active,), dtype=torch.bool, device=device)
            total_out = 1
        rank_scale = float(lcfg.lambda_ranking) / (max(1, total_kl) * accum)
        out_scale = float(lcfg.lambda_output) / (max(1, total_out) * accum)

        need_leader_pool_tensor = is_leader and (not plan.is_last_in_group)
        pool_mask_act: torch.BoolTensor | None = (
            torch.zeros((b, m_active, n_blk), dtype=torch.bool, device=device)
            if need_leader_pool_tensor
            else None
        )
        measure_leader_recall = is_leader and (self._current_labels is not None) and (n_blk > 0)

        if n_blk > 0 and self.backward_enabled and k_full.requires_grad:
            k_leaf = k_full.detach().requires_grad_(True)
        else:
            k_leaf = k_full

        kl_sum_val = 0.0
        kl_cnt_val = 0
        ans_sum_val = 0.0
        ans_cnt_val = 0
        margin_sum_val = 0.0
        margin_cnt_val = 0
        rank_sum_val = 0.0
        rank_cnt_val = 0
        out_sum_val = 0.0
        out_cnt_val = 0
        overlap_blocks = 0
        total_decoy_blocks = 0
        leader_pool_captured = 0
        leader_pool_total = 0
        leader_pool_rows = 0
        leader_pool_blocks_sum = 0
        leader_pool_cand_rows = 0

        q_step = (
            m_active
            if (query_chunk_size is None or query_chunk_size <= 0 or m_active <= query_chunk_size)
            else int(query_chunk_size)
        )
        if n_blk > 0 and m_active > 0:
            for c0 in range(0, m_active, q_step):
                c1 = min(m_active, c0 + q_step)
                row_idx_c = active_idx[c0:c1]
                q_pos_c = inputs.query_positions[:, row_idx_c]
                q_row_c = q_row_mask[:, row_idx_c]
                kl_sel_c = kl_row_sel[row_idx_c]
                out_sel_c = out_row_act[c0:c1]
                blk_elig_c = blk_elig_act[:, c0:c1, :]

                has_q_c = bool(q_row_c.any().item())
                need_kl_c = lcfg.lambda_kl > 0.0 and bool(kl_sel_c.any().item())
                need_rank_c = lcfg.lambda_ranking > 0.0 and bool(kl_sel_c.any().item())
                need_out_c = lcfg.lambda_output > 0.0 and bool(out_sel_c.any().item())
                need_ans_c = lcfg.lambda_answer > 0.0 and total_answer > 0 and has_q_c
                need_mar_c = lcfg.mu_margin > 0.0 and total_margin > 0 and has_q_c
                need_loss_c = need_kl_c or need_rank_c or need_out_c or need_ans_c or need_mar_c
                need_pool_c = need_leader_pool_tensor or (measure_leader_recall and has_q_c)
                if not need_loss_c and not need_pool_c:
                    continue

                teacher_c: torch.Tensor | None = None
                if need_kl_c or need_rank_c or need_out_c:
                    synchronize(device)
                    _t_teach_0 = time.perf_counter()
                    q_chunk = inputs.query[:, :, row_idx_c, :]
                    teacher_c = compute_streaming_block_teacher_probs(
                        q_chunk,
                        inputs.key,
                        q_pos_c,
                        scaling=float(inputs.scaling),
                        block_size=r,
                        num_blocks=n_blk,
                        mode=self.teacher_pool,
                        k_chunk_blocks=self.k_chunk_blocks,
                    )
                    synchronize(device)
                    self.last_teacher_time_s += time.perf_counter() - _t_teach_0

                h_c = hidden_det[:, row_idx_c, :]
                slot_ids_for_out: torch.LongTensor | None = None
                if is_leader:
                    score_ctx = (
                        torch.enable_grad()
                        if (need_loss_c and self.backward_enabled)
                        else torch.no_grad()
                    )
                    with score_ctx:
                        idx_scores = layer_indexer.score_chunk(h_c, q_pos_c, k_leaf)
                    if need_pool_c:
                        with torch.no_grad():
                            pool_c = _select_leader_candidate_pool_contiguous(
                                idx_scores.detach(),
                                blk_pos,
                                blk_elig_c,
                                q_pos_c,
                                candidate_budget=self.candidate_budget,
                                block_size=r,
                                mandatory_sink_blocks=self.mandatory_sink_blocks,
                            )
                            if pool_mask_act is not None:
                                pool_mask_act[:, c0:c1, :] = pool_c
                                leader_pool_blocks_sum += int(pool_c.sum().item())
                                leader_pool_cand_rows += int((pool_c.sum(dim=-1) > 0).sum().item())
                            if measure_leader_recall and has_q_c:
                                c_cap, c_tot, c_rows = _leader_pool_recall_stats(
                                    pool_c, blk_elig_c, ans_blk, q_row_c
                                )
                                leader_pool_captured += c_cap
                                leader_pool_total += c_tot
                                leader_pool_rows += c_rows
                    if not need_loss_c:
                        continue
                    valid_c = blk_elig_c
                    kl_valid_c = blk_elig_c
                    teacher_target = teacher_c
                    sel_teacher_target = teacher_c
                    ans_mask_c: torch.BoolTensor = ans_blk
                    dec_mask_c: torch.BoolTensor = dec_blk
                else:
                    assert pool_eff_active is not None
                    with torch.no_grad():
                        pool_c = pool_eff_active[:, c0:c1, :]
                        scoring_pool_c = pool_c
                        if (
                            (need_rank_c or need_out_c)
                            and lcfg.include_teacher_topk_outside_pool
                            and teacher_c is not None
                        ):
                            k_ext = min(
                                max(
                                    int(lcfg.ranking_topk_blocks) if lcfg.lambda_ranking > 0.0 else 0,
                                    int(lcfg.output_support_topk_blocks) if lcfg.lambda_output > 0.0 else 0,
                                ),
                                n_blk,
                            )
                            if k_ext >= 1:
                                t_masked_all = teacher_c.masked_fill(~blk_elig_c, float("-inf"))
                                _, t_ext_idx = torch.topk(
                                    t_masked_all, k=k_ext, dim=-1, largest=True, sorted=False
                                )
                                t_ext_mask = torch.zeros_like(blk_elig_c, dtype=torch.bool)
                                t_ext_mask.scatter_(dim=-1, index=t_ext_idx, value=True)
                                scoring_pool_c = (pool_c | t_ext_mask) & blk_elig_c

                        cand_pos, cand_seg = extract_candidate_pool_from_mask(scoring_pool_c, blk_pos, None)
                        cand_slot_idx, cand_elig, _ = map_candidate_pool_to_block_slots(
                            cand_pos,
                            cand_seg,
                            blk_pos,
                            None,
                            blk_elig_c,
                            block_size=r,
                            is_contiguous_blocks=True,
                        )
                        safe_slots = cand_slot_idx.clamp_min(0)
                        in_leader_pool_c = torch.gather(pool_c, dim=-1, index=safe_slots) & cand_elig
                        teacher_target = (
                            renormalize_teacher_to_candidates(teacher_c, cand_slot_idx, in_leader_pool_c)
                            if teacher_c is not None
                            else None
                        )
                        sel_teacher_target = (
                            renormalize_teacher_to_candidates(teacher_c, cand_slot_idx, cand_elig)
                            if teacher_c is not None
                            else None
                        )
                        ans_mask_c = (
                            torch.gather(
                                ans_blk[:, None, :].expand(b, c1 - c0, n_blk),
                                dim=-1,
                                index=safe_slots,
                            )
                            & in_leader_pool_c
                        )
                        dec_mask_c = (
                            torch.gather(
                                dec_blk[:, None, :].expand(b, c1 - c0, n_blk),
                                dim=-1,
                                index=safe_slots,
                            )
                            & in_leader_pool_c
                        )
                        valid_c = cand_elig
                        kl_valid_c = in_leader_pool_c
                        slot_ids_for_out = cand_slot_idx

                    score_ctx = torch.enable_grad() if self.backward_enabled else torch.no_grad()
                    with score_ctx:
                        idx_scores = layer_indexer.score_candidates(h_c, q_pos_c, k_leaf, cand_slot_idx)

                loss_ctx = torch.enable_grad() if self.backward_enabled else torch.no_grad()
                with loss_ctx:
                    chunk_loss = (idx_scores.to(torch.float32) * 0.0).sum()
                    has_grad_term = False

                    if need_kl_c and teacher_target is not None:
                        has_t_mass = teacher_target.sum(dim=-1) > 1e-12
                        kl_mask_c = kl_valid_c & kl_sel_c[None, :, None] & has_t_mass.unsqueeze(-1)
                        if lcfg.restrict_kl:
                            kl_s, kl_c = compute_restricted_kl_loss(
                                idx_scores,
                                teacher_target,
                                kl_mask_c,
                                lcfg.restrict_topk_blocks,
                                mode=lcfg.restrict_kl_mode,
                            )
                        else:
                            kl_s, kl_c = compute_indexer_kl_loss(idx_scores, teacher_target, kl_mask_c)
                        kl_sum_val += float(kl_s.detach().item())
                        kl_cnt_val += int(kl_c)
                        if kl_c > 0:
                            chunk_loss = chunk_loss + kl_s * kl_scale
                            has_grad_term = True

                    if need_rank_c and sel_teacher_target is not None:
                        rank_mask_c = valid_c & kl_sel_c[None, :, None]
                        rk_s, rk_c, _rk_diag = compute_teacher_topk_ranking_loss(
                            idx_scores,
                            sel_teacher_target,
                            rank_mask_c,
                            topk_blocks=int(lcfg.ranking_topk_blocks),
                            max_pos_fraction=float(lcfg.ranking_max_pos_fraction),
                            hard_neg_blocks=int(lcfg.ranking_hard_neg_blocks),
                            margin=float(lcfg.ranking_margin),
                            weight_by_teacher_mass=True,
                        )
                        rank_sum_val += float(rk_s.detach().item())
                        rank_cnt_val += int(rk_c)
                        if rk_c > 0:
                            chunk_loss = chunk_loss + rk_s * rank_scale
                            has_grad_term = True

                    if need_out_c and sel_teacher_target is not None:
                        out_local_idx = torch.nonzero(out_sel_c, as_tuple=False).squeeze(-1)
                        out_row_ids_c = row_idx_c.index_select(0, out_local_idx)
                        o_s, o_c, _o_diag = compute_attention_output_distill_loss(
                            idx_scores.index_select(1, out_local_idx),
                            sel_teacher_target.index_select(1, out_local_idx),
                            valid_c.index_select(1, out_local_idx),
                            inputs.query.index_select(2, out_row_ids_c),
                            inputs.key,
                            inputs.value,
                            out_full.index_select(2, out_row_ids_c),
                            q_pos_c.index_select(1, out_local_idx),
                            scaling=float(inputs.scaling),
                            block_size=r,
                            topk_blocks=int(lcfg.output_topk_blocks),
                            support_topk_blocks=int(lcfg.output_support_topk_blocks),
                            max_pos_fraction=float(lcfg.output_max_pos_fraction),
                            gate_tau=float(lcfg.output_gate_tau),
                            mandatory_sink_blocks=int(self.mandatory_sink_blocks),
                            block_slot_ids=(
                                slot_ids_for_out.index_select(1, out_local_idx)
                                if slot_ids_for_out is not None
                                else None
                            ),
                        )
                        out_sum_val += float(o_s.detach().item())
                        out_cnt_val += int(o_c)
                        if o_c > 0:
                            chunk_loss = chunk_loss + o_s * out_scale
                            has_grad_term = True

                    if need_ans_c:
                        ans_s, ans_c = compute_answer_mass_loss(idx_scores, valid_c, ans_mask_c, q_row_c)
                        ans_sum_val += float(ans_s.detach().item())
                        ans_cnt_val += int(ans_c)
                        if ans_c > 0:
                            chunk_loss = chunk_loss + ans_s * ans_scale
                            has_grad_term = True

                    if need_mar_c:
                        m_s, m_c, ov = compute_decoy_margin_loss(
                            idx_scores,
                            valid_c,
                            ans_mask_c,
                            dec_mask_c,
                            q_row_c,
                            margin=float(lcfg.margin),
                        )
                        margin_sum_val += float(m_s.detach().item())
                        margin_cnt_val += int(m_c)
                        if is_leader:
                            overlap_blocks = max(overlap_blocks, int(ov["overlap_blocks"]))
                            total_decoy_blocks = max(total_decoy_blocks, int(ov["total_decoy_blocks"]))
                        else:
                            overlap_blocks += int(ov["overlap_blocks"])
                            total_decoy_blocks += int(ov["total_decoy_blocks"])
                        if m_c > 0:
                            chunk_loss = chunk_loss + m_s * margin_scale
                            has_grad_term = True

                    if self.backward_enabled and has_grad_term:
                        chunk_loss.backward()

        if self.backward_enabled and n_blk > 0 and k_full.requires_grad and k_leaf.grad is not None:
            k_full.backward(k_leaf.grad)

        if pool_mask_act is not None:
            self._leader_states[plan.group_id] = _LeaderPoolState(
                layer_idx=layer_idx,
                group_id=plan.group_id,
                pool_blocks_mask=pool_mask_act.detach(),
                num_blocks=n_blk,
                active_row_indices=active_idx.detach(),
            )
            cand_blocks_total = leader_pool_blocks_sum
            cand_rows_total = leader_pool_cand_rows
        elif not is_leader and self.release_after_group and plan.is_last_in_group:
            self._leader_states.pop(plan.group_id, None)

        if measure_leader_recall:
            self._pool_captured += leader_pool_captured
            self._pool_total += leader_pool_total
            self._pool_rows += leader_pool_rows
            layer_recall = (
                float(leader_pool_captured) / float(leader_pool_total)
                if leader_pool_total > 0
                else 0.0
            )
            self.last_leader_gold_pool_recall_by_layer[layer_idx] = layer_recall
            self.last_leader_gold_pool_recall = (
                float(self._pool_captured) / float(self._pool_total)
                if self._pool_total > 0
                else 0.0
            )
        else:
            layer_recall = 0.0

        avg_pool_blocks = float(cand_blocks_total) / float(max(1, cand_rows_total))
        self.last_layer_metrics[layer_idx] = {
            "is_leader": 1.0 if is_leader else 0.0,
            "kl": (kl_sum_val / kl_cnt_val) if kl_cnt_val > 0 else 0.0,
            "kl_active_rows": float(kl_cnt_val),
            "ranking_loss": (rank_sum_val / rank_cnt_val) if rank_cnt_val > 0 else 0.0,
            "ranking_active_rows": float(rank_cnt_val),
            "output_loss": (out_sum_val / out_cnt_val) if out_cnt_val > 0 else 0.0,
            "output_active_rows": float(out_cnt_val),
            "answer_loss": (ans_sum_val / ans_cnt_val) if ans_cnt_val > 0 else 0.0,
            "answer_active_rows": float(ans_cnt_val),
            "margin_loss": (margin_sum_val / margin_cnt_val) if margin_cnt_val > 0 else 0.0,
            "margin_active_rows": float(margin_cnt_val),
            "overlap_blocks": float(overlap_blocks),
            "total_decoy_blocks": float(total_decoy_blocks),
            "candidate_pool_blocks": avg_pool_blocks,
            "candidate_pool_tokens": float(r) * avg_pool_blocks,
            "candidate_pool_rows": float(cand_rows_total),
            "leader_gold_pool_recall": float(layer_recall),
            "leader_gold_pool_captured": float(leader_pool_captured),
            "leader_gold_pool_total": float(leader_pool_total),
            "leader_gold_pool_rows": float(leader_pool_rows),
        }
        return AttentionOutput(output=out_full, selected_positions=None, diagnostics={})


GADRecallBackend = GADRecallDistillationBackend
GroupAwareRecallDistillationBackend = GADRecallDistillationBackend
GADRecallTrainer = GADRecallDistillationBackend


# ---------------------------------------------------------------------------
# Config / loss resolution helpers
# ---------------------------------------------------------------------------


def load_gad_recall_config(path: Path | str) -> dict[str, Any]:
    """Load and minimally validate a GAD recall YAML config."""
    config_path = Path(path)
    if not config_path.is_file():
        raise ValueError(f"GAD recall config not found: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"GAD recall config {config_path} must contain a mapping")
    if not isinstance(payload.get("arms"), Mapping) or not payload["arms"]:
        raise ValueError(f"GAD recall config {config_path} must define at least one arm")
    return payload


def resolve_arm(config: Mapping[str, Any], arm: str) -> dict[str, Any]:
    """Return the requested pre-registered arm mapping."""
    arms = config.get("arms")
    if not isinstance(arms, Mapping):
        raise ValueError("config has no 'arms' mapping")
    if arm not in arms:
        raise ValueError(f"Unknown arm {arm!r}; available: {sorted(str(k) for k in arms)}")
    value = arms[arm]
    if not isinstance(value, Mapping):
        raise ValueError(f"arm {arm!r} must be a mapping")
    return dict(value)


def build_loss_config(
    arm_cfg: Mapping[str, Any],
    *,
    block_size: int = 4,
    token_budget: int = 512,
    default_teacher_pool: str = "sum",
) -> GADRecallLossConfig:
    """Materialize the arm's loss hyperparameters with GAD defaults.

    ``restrict_topk_blocks`` may be an explicit integer, ``None``, or ``"auto"``.
    When ``restrict_k_tokens`` is specified, it derives ``restrict_topk_blocks = max(2, restrict_k_tokens // block_size)``.
    When ``restrict_topk_blocks`` is ``None`` or ``"auto"`` without ``restrict_k_tokens``,
    it links automatically to the effective training ``token_budget // block_size``.
    """
    r = max(1, int(block_size))
    eff_k_tokens = int(arm_cfg.get("token_budget", token_budget))
    raw_k_tokens = arm_cfg.get("restrict_k_tokens")
    raw_topk = arm_cfg.get("restrict_topk_blocks")
    if raw_k_tokens is not None:
        resolved_topk_blocks = max(2, int(raw_k_tokens) // r)
    elif raw_topk is None or (isinstance(raw_topk, str) and raw_topk.strip().lower() == "auto"):
        resolved_topk_blocks = max(2, eff_k_tokens // r)
    else:
        resolved_topk_blocks = int(raw_topk)
    config = GADRecallLossConfig(
        lambda_kl=float(arm_cfg.get("lambda_kl", 1.0)),
        lambda_answer=float(arm_cfg.get("lambda_answer", 0.0)),
        mu_margin=float(arm_cfg.get("mu_margin", 0.0)),
        margin=float(arm_cfg.get("margin", 2.0)),
        restrict_kl=bool(arm_cfg.get("restrict_kl", False)),
        restrict_topk_blocks=int(resolved_topk_blocks),
        restrict_kl_mode=str(arm_cfg.get("restrict_kl_mode", "student_topk")),
        kl_rows=(int(arm_cfg["kl_rows"]) if arm_cfg.get("kl_rows") is not None else None),
        teacher_pool=str(arm_cfg.get("teacher_pool", default_teacher_pool)),
        lambda_ranking=float(arm_cfg.get("lambda_ranking", 0.0)),
        ranking_topk_blocks=int(arm_cfg.get("ranking_topk_blocks", 512)),
        ranking_max_pos_fraction=float(arm_cfg.get("ranking_max_pos_fraction", 0.25)),
        ranking_hard_neg_blocks=int(arm_cfg.get("ranking_hard_neg_blocks", 512)),
        ranking_margin=float(arm_cfg.get("ranking_margin", 1.0)),
        lambda_output=float(arm_cfg.get("lambda_output", 0.0)),
        output_topk_blocks=int(arm_cfg.get("output_topk_blocks", 512)),
        output_support_topk_blocks=int(arm_cfg.get("output_support_topk_blocks", 256)),
        output_max_pos_fraction=float(arm_cfg.get("output_max_pos_fraction", 0.25)),
        output_gate_tau=float(arm_cfg.get("output_gate_tau", 1.0)),
        output_rows=int(arm_cfg.get("output_rows", 128)),
        include_teacher_topk_outside_pool=bool(arm_cfg.get("include_teacher_topk_outside_pool", True)),
    )
    config.validate()
    return config


def resolve_stage_lr_multipliers(
    arm_cfg: Mapping[str, Any],
    training_cfg: Mapping[str, Any] | None = None,
) -> list[float] | None:
    """Resolve optional per-stage LR multipliers (e.g. ``[1.0, 0.2, 0.2, 0.2]``)."""
    raw = arm_cfg.get("stage_lr_multipliers")
    if raw is None and training_cfg is not None:
        raw = training_cfg.get("stage_lr_multipliers")
    if raw is None:
        return None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) == 0:
        raise ValueError(f"stage_lr_multipliers must be a non-empty list of floats, got {raw!r}")
    out: list[float] = []
    for i, val in enumerate(raw):
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(f"stage_lr_multipliers[{i}] must be finite > 0, got {val!r}")
        out.append(fval)
    return out


def stage_lr_multiplier_for(multipliers: Sequence[float] | None, stage_index: int) -> float:
    """Return the LR multiplier for ``stage_index`` (clamping to the last entry)."""
    if not multipliers:
        return 1.0
    idx = max(0, min(int(stage_index), len(multipliers) - 1))
    return float(multipliers[idx])


def verify_frozen_backbone(model: torch.nn.Module, expected_sha256: str) -> str:
    """Recompute the backbone fingerprint and raise when it differs."""
    actual = compute_backbone_fingerprint(model)
    if str(actual) != str(expected_sha256):
        raise RuntimeError(
            "Frozen backbone weights changed during GAD recall distillation: "
            f"before={expected_sha256}, after={actual}"
        )
    return actual


# ---------------------------------------------------------------------------
# Data plan (multi-file synthetic interleaving + multi-stage curriculum)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _TrainSample:
    ids: list[int]
    labels: SampleRecallLabels | None
    source: str
    source_index: int
    source_file: str = ""


@dataclass
class _StagePlan:
    index: int
    seq_len: int
    tokens: int
    steps: int
    schedule: list[_TrainSample]
    fingerprint: str
    general_available: int
    synthetic_available: int


@dataclass(frozen=True)
class _PreparedSyntheticBucket:
    source_file: str
    samples: list[tuple[list[int], SampleRecallLabels]]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _tokenizer_cache_identity(
    tokenizer: Any,
    *,
    model_repo: str | None = None,
    model_revision: str | None = None,
) -> dict[str, Any]:
    """Portable tokenizer identity (independent of OS/mount path) for cache keys."""
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if vocab_size is None:
        try:
            vocab_size = len(tokenizer)
        except Exception:
            vocab_size = None
    return {
        "model_repo": str(model_repo) if model_repo is not None else None,
        "model_revision": str(model_revision) if model_revision is not None else None,
        "tokenizer_class": type(tokenizer).__name__,
        "vocab_size": int(vocab_size) if vocab_size is not None else None,
        "eos_token_id": (
            int(tokenizer.eos_token_id)
            if getattr(tokenizer, "eos_token_id", None) is not None
            else None
        ),
    }


def _hash_cache_payload(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_general_prep_cache_key(
    train_jsonl: Path,
    tokenizer: Any,
    *,
    model_repo: str | None = None,
    model_revision: str | None = None,
    train_dataset_sha: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build deterministic cache key covering tokenizer revision, corpus SHA, and prep settings."""
    payload: dict[str, Any] = {
        "schema_version": "gad_general_prep_v1",
        "tokenizer": _tokenizer_cache_identity(
            tokenizer, model_repo=model_repo, model_revision=model_revision
        ),
        "train_jsonl_sha256": _file_sha256(train_jsonl),
        "train_dataset_sha": str(train_dataset_sha) if train_dataset_sha is not None else None,
        "add_special_tokens": False,
    }
    return _hash_cache_payload(payload), payload


def build_recall_prep_cache_key(
    paths: Sequence[Path],
    tokenizer: Any,
    *,
    block_size: int,
    max_seq_len: int,
    model_repo: str | None = None,
    model_revision: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build deterministic cache key covering tokenizer revision, recall file SHAs, and prep settings."""
    file_entries = [
        {"name": Path(p).name, "sha256": _file_sha256(Path(p))}
        for p in paths
    ]
    payload: dict[str, Any] = {
        "schema_version": "gad_recall_prep_v1",
        "tokenizer": _tokenizer_cache_identity(
            tokenizer, model_repo=model_repo, model_revision=model_revision
        ),
        "files": file_entries,
        "block_size": int(block_size),
        "max_seq_len": int(max_seq_len),
        "prompt_template": "{doc_text}\\n\\nQuestion: {question}\\nAnswer:",
        "add_special_tokens": False,
    }
    return _hash_cache_payload(payload), payload


def _atomic_torch_save(obj: Any, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(f"{target_path.suffix}.tmp.{os.getpid()}")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, target_path)


def load_or_build_general_tokenized_docs(
    train_jsonl: Path,
    tokenizer: Any,
    *,
    prep_cache_dir: Path | None = None,
    model_repo: str | None = None,
    model_revision: str | None = None,
    train_dataset_sha: str | None = None,
) -> tuple[list[tuple[str, list[int]]], dict[str, Any]]:
    """Tokenize `train_jsonl` once per document, loading/saving a keyed CPU cache when enabled."""
    t0 = time.perf_counter()
    cache_key, key_payload = build_general_prep_cache_key(
        train_jsonl,
        tokenizer,
        model_repo=model_repo,
        model_revision=model_revision,
        train_dataset_sha=train_dataset_sha,
    )
    cache_path = (
        Path(prep_cache_dir) / f"general_docs_{cache_key[:24]}.pt"
        if prep_cache_dir is not None
        else None
    )
    if cache_path is not None and cache_path.is_file():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        if isinstance(blob, Mapping) and blob.get("cache_key") == cache_key:
            domains = list(blob["domains"])
            lengths = [int(x) for x in blob["lengths"]]
            flat_ids = blob["token_ids"].tolist()
            docs: list[tuple[str, list[int]]] = []
            offset = 0
            for dom, length in zip(domains, lengths):
                docs.append((str(dom), flat_ids[offset : offset + length]))
                offset += length
            return docs, {
                "enabled": True,
                "hit": True,
                "cache_key": cache_key,
                "cache_file": cache_path.name,
                "docs": len(docs),
                "tokens": offset,
                "elapsed_s": round(time.perf_counter() - t0, 4),
            }

    docs = tokenize_train_corpus_docs(train_jsonl, tokenizer)
    total_tokens = sum(len(ids) for _dom, ids in docs)
    if cache_path is not None:
        flat_tensor = torch.tensor(
            [tok for _dom, ids in docs for tok in ids], dtype=torch.int32
        )
        _atomic_torch_save(
            {
                "cache_key": cache_key,
                "key_payload": key_payload,
                "domains": [dom for dom, _ids in docs],
                "lengths": [len(ids) for _dom, ids in docs],
                "token_ids": flat_tensor,
            },
            cache_path,
        )
    return docs, {
        "enabled": cache_path is not None,
        "hit": False,
        "cache_key": cache_key,
        "cache_file": cache_path.name if cache_path is not None else None,
        "docs": len(docs),
        "tokens": total_tokens,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def _read_and_prepare_synthetic_buckets(
    paths: Sequence[Path],
    tokenizer: Any,
    tokenizer_adapter: HFTokenizerAdapter,
    *,
    block_size: int,
    max_seq_len: int,
) -> list[_PreparedSyntheticBucket]:
    """Load multiple recall_grid train files once and tokenize up to ``max_seq_len``."""
    buckets: list[_PreparedSyntheticBucket] = []
    for path in paths:
        p = Path(path)
        raw = _load_recall_jsonl(p)
        prepared: list[tuple[list[int], SampleRecallLabels]] = []
        for item in raw:
            split = item.get("split")
            if split != "train":
                raise ValueError(
                    f"Refusing to train on non-train split item {item.get('id')} "
                    f"(split={split!r}) from {p}; expected split=='train'"
                )
            sample = _prepare_recall_sample(
                item,
                tokenizer,
                tokenizer_adapter,
                block_size=int(block_size),
                max_seq_len=int(max_seq_len),
            )
            if sample is not None:
                prepared.append(sample)
        buckets.append(_PreparedSyntheticBucket(source_file=p.name, samples=prepared))
    return buckets


def load_or_build_synthetic_buckets(
    paths: Sequence[Path],
    tokenizer: Any,
    tokenizer_adapter: HFTokenizerAdapter,
    *,
    block_size: int,
    max_seq_len: int,
    prep_cache_dir: Path | None = None,
    model_repo: str | None = None,
    model_revision: str | None = None,
) -> tuple[list[_PreparedSyntheticBucket], dict[str, Any]]:
    """Load or build tokenized + offset-mapped Recall Grid buckets with keyed CPU cache."""
    t0 = time.perf_counter()
    if not paths:
        return [], {
            "enabled": prep_cache_dir is not None,
            "hit": False,
            "cache_key": None,
            "cache_file": None,
            "samples": 0,
            "elapsed_s": 0.0,
        }
    cache_key, key_payload = build_recall_prep_cache_key(
        paths,
        tokenizer,
        block_size=int(block_size),
        max_seq_len=int(max_seq_len),
        model_repo=model_repo,
        model_revision=model_revision,
    )
    cache_path = (
        Path(prep_cache_dir) / f"recall_buckets_{cache_key[:24]}.pt"
        if prep_cache_dir is not None
        else None
    )
    if cache_path is not None and cache_path.is_file():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        if isinstance(blob, Mapping) and blob.get("cache_key") == cache_key:
            flat_ids = blob["token_ids"].tolist()
            buckets: list[_PreparedSyntheticBucket] = []
            offset = 0
            total_samples = 0
            for b_meta in blob["buckets"]:
                samples: list[tuple[list[int], SampleRecallLabels]] = []
                for s_meta in b_meta["samples"]:
                    length = int(s_meta["length"])
                    ids = flat_ids[offset : offset + length]
                    offset += length
                    labels = SampleRecallLabels(
                        answer_block_ids=list(s_meta["answer_block_ids"]),
                        decoy_block_ids=list(s_meta["decoy_block_ids"]),
                        question_start_token=int(s_meta["question_start_token"]),
                        question_end_token=int(s_meta["question_end_token"]),
                        overlap_blocks=list(s_meta["overlap_blocks"]),
                    )
                    samples.append((ids, labels))
                total_samples += len(samples)
                buckets.append(
                    _PreparedSyntheticBucket(
                        source_file=str(b_meta["source_file"]),
                        samples=samples,
                    )
                )
            return buckets, {
                "enabled": True,
                "hit": True,
                "cache_key": cache_key,
                "cache_file": cache_path.name,
                "samples": total_samples,
                "tokens": offset,
                "elapsed_s": round(time.perf_counter() - t0, 4),
            }

    buckets = _read_and_prepare_synthetic_buckets(
        paths,
        tokenizer,
        tokenizer_adapter,
        block_size=int(block_size),
        max_seq_len=int(max_seq_len),
    )
    total_samples = sum(len(b.samples) for b in buckets)
    total_tokens = sum(len(ids) for b in buckets for ids, _lbl in b.samples)
    if cache_path is not None:
        flat_list: list[int] = []
        serialized_buckets: list[dict[str, Any]] = []
        for b in buckets:
            s_list: list[dict[str, Any]] = []
            for ids, lbl in b.samples:
                flat_list.extend(int(x) for x in ids)
                s_list.append(
                    {
                        "length": len(ids),
                        "answer_block_ids": list(lbl.answer_block_ids),
                        "decoy_block_ids": list(lbl.decoy_block_ids),
                        "question_start_token": int(lbl.question_start_token),
                        "question_end_token": int(lbl.question_end_token),
                        "overlap_blocks": list(lbl.overlap_blocks),
                    }
                )
            serialized_buckets.append({"source_file": b.source_file, "samples": s_list})
        _atomic_torch_save(
            {
                "cache_key": cache_key,
                "key_payload": key_payload,
                "buckets": serialized_buckets,
                "token_ids": torch.tensor(flat_list, dtype=torch.int32),
            },
            cache_path,
        )
    return buckets, {
        "enabled": cache_path is not None,
        "hit": False,
        "cache_key": cache_key,
        "cache_file": cache_path.name if cache_path is not None else None,
        "samples": total_samples,
        "tokens": total_tokens,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def _stage_sample_plan(
    *,
    stage_index: int,
    stage: CurriculumStage,
    train_jsonl: Path,
    tokenizer: Any,
    synthetic_buckets: Sequence[_PreparedSyntheticBucket],
    synthetic_ratio: float,
    seed: int,
    match_synthetic_to_stage: bool = False,
    tokenized_general_docs: Sequence[tuple[str, Sequence[int]]] | None = None,
) -> _StagePlan:
    steps = max(1, int(stage.tokens) // int(stage.seq_len))
    general_windows: list[list[int]] = []
    if synthetic_ratio < 1.0:
        if tokenized_general_docs is not None:
            general_windows = build_train_token_windows_from_docs(
                tokenized_general_docs, seq_len=int(stage.seq_len), seed=seed + stage_index * 1009
            )
        else:
            general_windows = build_train_token_windows(
                train_jsonl, tokenizer, seq_len=int(stage.seq_len), seed=seed + stage_index * 1009
            )
        if not general_windows:
            raise ValueError(
                f"No general training windows of length {stage.seq_len} could be built from "
                f"{train_jsonl}; a mixed arm needs general text"
            )

    # Filter each source file to samples fitting this stage's seq_len, shuffle
    # deterministically per source, and round-robin interleave so EN/JA files stay balanced.
    active_buckets: list[tuple[str, list[tuple[list[int], SampleRecallLabels]]]] = []
    if synthetic_ratio > 0.0:
        min_syn_len = (
            (int(stage.seq_len) * 3) // 4
            if (match_synthetic_to_stage and int(stage.seq_len) >= 8192)
            else 0
        )
        for bucket_idx, bucket in enumerate(synthetic_buckets):
            fitting = [
                pair
                for pair in bucket.samples
                if min_syn_len < len(pair[0]) <= int(stage.seq_len)
            ]
            if fitting:
                shuf_rng = random.Random(
                    int(seed) + 1337 + stage_index * 65_537 + bucket_idx * 997
                )
                shuf_rng.shuffle(fitting)
                active_buckets.append((bucket.source_file, fitting))
        if not active_buckets:
            raise ValueError(
                f"No valid synthetic recall-grid samples fit seq_len={stage.seq_len}; "
                "refusing to train a synthetic arm on general text only"
            )

    rng = random.Random(int(seed) + 777 + stage_index * 104_729)
    schedule: list[_TrainSample] = []
    general_index = 0
    synthetic_index = 0
    bucket_cursors = [0] * len(active_buckets)
    for _step in range(steps):
        use_synthetic = (synthetic_ratio > 0.0) and (rng.random() < synthetic_ratio)
        if use_synthetic:
            b_idx = synthetic_index % len(active_buckets)
            src_file, samples = active_buckets[b_idx]
            ids, labels = samples[bucket_cursors[b_idx] % len(samples)]
            bucket_cursors[b_idx] += 1
            schedule.append(
                _TrainSample(
                    ids=list(ids),
                    labels=labels,
                    source="synthetic",
                    source_index=synthetic_index,
                    source_file=src_file,
                )
            )
            synthetic_index += 1
        else:
            ids = general_windows[general_index % len(general_windows)]
            schedule.append(
                _TrainSample(
                    ids=list(ids),
                    labels=None,
                    source="general",
                    source_index=general_index,
                    source_file="",
                )
            )
            general_index += 1

    token_fp = fingerprint_token_windows([sample.ids for sample in schedule])
    label_digest = hashlib.sha256(
        repr([(sample.source, sample.source_file, repr(sample.labels)) for sample in schedule]).encode(
            "utf-8"
        )
    ).hexdigest()
    fingerprint = hashlib.sha256(f"{token_fp}:{label_digest}".encode("utf-8")).hexdigest()
    return _StagePlan(
        index=int(stage_index),
        seq_len=int(stage.seq_len),
        tokens=int(stage.tokens),
        steps=steps,
        schedule=schedule,
        fingerprint=fingerprint,
        general_available=len(general_windows),
        synthetic_available=sum(len(samples) for _name, samples in active_buckets),
    )


@dataclass
class _FlatStep:
    stage_index: int
    stage_step: int
    sample: _TrainSample


def _flatten_stages(stages: Sequence[_StagePlan]) -> list[_FlatStep]:
    return [
        _FlatStep(stage_index=stage.index, stage_step=local_step, sample=sample)
        for stage in stages
        for local_step, sample in enumerate(stage.schedule)
    ]


def _consumed_counts(flat: Sequence[_FlatStep], opt_step: int) -> dict[str, int]:
    prefix = flat[: max(0, min(int(opt_step), len(flat)))]
    return {
        "next_general_index": sum(1 for step in prefix if step.sample.source == "general"),
        "next_synthetic_index": sum(1 for step in prefix if step.sample.source == "synthetic"),
        "tokens_seen": sum(len(step.sample.ids) for step in prefix),
    }


def _cursor_for_step(
    flat: Sequence[_FlatStep], stages: Sequence[_StagePlan], opt_step: int
) -> dict[str, Any]:
    counts = _consumed_counts(flat, opt_step)
    if opt_step < len(flat):
        next_stage_index = flat[opt_step].stage_index
        next_stage_step = flat[opt_step].stage_step
    else:
        next_stage_index = len(stages)
        next_stage_step = 0
    return {
        "kind": "stage_step",
        "next_global_step": int(opt_step),
        "next_stage_index": int(next_stage_index),
        "next_stage_step": int(next_stage_step),
        **counts,
    }


def _stage_tokens_before(flat: Sequence[_FlatStep], opt_step: int, stage_index: int) -> int:
    prefix = flat[: max(0, min(int(opt_step), len(flat)))]
    return sum(
        len(step.sample.ids) for step in prefix if int(step.stage_index) == int(stage_index)
    )


def _resolve_stage_query_chunk_size(
    config: Mapping[str, Any], seq_len: int, default_qc: int
) -> int:
    gpu_safety = config.get("gpu_safety")
    if isinstance(gpu_safety, Mapping):
        chunk_map = gpu_safety.get("chunk_sizes")
        if isinstance(chunk_map, Mapping):
            for key in (int(seq_len), str(int(seq_len))):
                if key in chunk_map and chunk_map[key] is not None:
                    return max(1, int(chunk_map[key]))
    return max(1, int(default_qc))


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


def _indexer_config_from_cfg(config: Mapping[str, Any]) -> IndexerConfig:
    raw = config.get("indexer") if isinstance(config.get("indexer"), Mapping) else {}
    assert isinstance(raw, Mapping)
    return IndexerConfig(
        num_q_heads=int(raw.get("num_q_heads", 4)),
        num_k_heads=int(raw.get("num_k_heads", 1)),
        head_dim=int(raw.get("head_dim", 64)),
        use_head_weights=bool(raw.get("use_head_weights", True)),
        positive_head_weights=bool(raw.get("positive_head_weights", True)),
        use_qk_norm=bool(raw.get("use_qk_norm", True)),
        rope_theta=float(raw.get("rope_theta", 1_000_000.0)),
        rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
        block_size=int(raw.get("block_size", 4)),
        teacher_pool=str(raw.get("teacher_pool", "sum")),
        block_rope_position=str(raw.get("block_rope_position", "start")),
        partial_rotary_factor=float(raw.get("partial_rotary_factor", 1.0)),
        pre_pool_k_norm=bool(raw.get("pre_pool_k_norm", False)),
    )


def _resolve_strict_resume_inputs(
    *,
    resume: Path | None,
    resume_state: Path | None,
    resume_dir: Path | None,
    resume_indexer_checkpoint: Path | None = None,
    expect_checkpoint_sha256: str | None = None,
) -> dict[str, Any] | None:
    provided = [
        name
        for name, value in (
            ("resume", resume),
            ("resume_state", resume_state),
            ("resume_dir", resume_dir),
        )
        if value is not None
    ]
    if not provided:
        if resume_indexer_checkpoint is not None:
            raise ValueError("--resume-indexer-checkpoint requires --resume / resume_state")
        return None
    if len(provided) > 1:
        raise ValueError(f"Strict resume sources are mutually exclusive; got {', '.join(provided)}")
    if resume is not None:
        path = Path(resume)
        if path.is_dir():
            info = resolve_resume_inputs(
                resume_dir=path,
                resume_indexer_override=resume_indexer_checkpoint,
                expect_checkpoint_sha256=expect_checkpoint_sha256,
            )
        elif path.name == TRAINER_STATE_FILENAME or path.suffix == ".pt":
            info = resolve_resume_inputs(
                resume_state=path,
                resume_indexer_override=resume_indexer_checkpoint,
                expect_checkpoint_sha256=expect_checkpoint_sha256,
            )
        else:
            raise ValueError(
                f"--resume must be a {TRAINER_STATE_FILENAME} or a run directory containing one: {path}"
            )
    elif resume_state is not None:
        info = resolve_resume_inputs(
            resume_state=Path(resume_state),
            resume_indexer_override=resume_indexer_checkpoint,
            expect_checkpoint_sha256=expect_checkpoint_sha256,
        )
    else:
        assert resume_dir is not None
        info = resolve_resume_inputs(
            resume_dir=Path(resume_dir),
            resume_indexer_override=resume_indexer_checkpoint,
            expect_checkpoint_sha256=expect_checkpoint_sha256,
        )
    if not info.get("strict") or info.get("state") is None:
        raise ValueError(
            "--resume performs a D1 strict trainer_state.pt resume; weight-only warm "
            "starts must use --init-checkpoint"
        )
    return info


def _normalize_loss_config_for_resume(loss_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize legacy/new GAD loss-config fields for strict-resume comparison.

    Older trainer_state.pt files (arm2/arm3/arm4/arm6a, 2026-12-13) were saved before
    `restrict_kl_mode` was added to GADRecallLossConfig. Its default (`student_topk`) is
    semantically identical when `restrict_kl=False`, and is the historical behavior when
    `restrict_kl=True`. Normalize only this backward-compatible field; all other loss
    hyperparameters must match exactly.
    """
    out = dict(loss_cfg)
    if not bool(out.get("restrict_kl", False)):
        out.pop("restrict_kl_mode", None)
    else:
        out.setdefault("restrict_kl_mode", "student_topk")
    return out


def run_gad_recall_distillation(
    *,
    config_path: Path | str,
    arm: str,
    run_dir: Path | str | None = None,
    out_dir: Path | str | None = None,
    run_id: str | None = None,
    init_checkpoint: Path | str | None = None,
    resume_checkpoint: Path | str | None = None,
    resume: Path | str | None = None,
    resume_state: Path | str | None = None,
    resume_dir: Path | str | None = None,
    resume_indexer_checkpoint: Path | str | None = None,
    allow_loss_branch: bool = False,
    expect_checkpoint_sha256: str | None = None,
    max_opt_steps: int | None = None,
    max_tokens: int | None = None,
    seq_len: int | None = None,
    seed: int = 42,
    host: str | None = None,
    model_root: Path | str | None = None,
    device: str | None = None,
    prefer_device: str | None = None,
    recall_train_files: Sequence[Path | str] | None = None,
    recall_train_data: Path | str | None = None,
    max_steps: int | None = None,
    lr: float | None = None,
    grad_accum_steps: int = 1,
    batch_size: int | str = 1,
    save_every_steps: int | None = None,
    log_every_steps: int = 1,
    prep_cache_dir: Path | str | None = None,
    save_stage_checkpoints: bool = True,
) -> dict[str, Any]:
    """Run GAD x Answer Mass / Decoy Margin / Restricted-KL distillation.

    ``init_checkpoint`` (or legacy ``resume_checkpoint``) is a weights-only warm start
    that starts a fresh optimizer at step 0. ``resume`` / ``resume_state`` / ``resume_dir``
    perform D1 strict resume from ``trainer_state.pt`` and are mutually exclusive with a
    warm start. A fresh ``IndexerBank`` is initialized from ``ModelSpec`` if neither is given.
    """
    config = load_gad_recall_config(config_path)
    arm_cfg = resolve_arm(config, arm)
    if run_dir is None and out_dir is None:
        run_dir = Path("runs/phase8_gad_recall") / (run_id or f"{arm}_s{seed}")
    output_dir = Path(run_dir if run_dir is not None else out_dir)
    if max_opt_steps is not None and int(max_opt_steps) < 1:
        raise ValueError(f"max_opt_steps must be >= 1 when provided, got {max_opt_steps}")
    if max_steps is not None and int(max_steps) < 1:
        raise ValueError(f"max_steps must be >= 1 when provided, got {max_steps}")
    if int(grad_accum_steps) != 1:
        raise ValueError(
            "GAD recall distillation advances one sequence per optimizer step so D1 "
            "resume cursors stay exact; grad_accum_steps must be 1"
        )
    if batch_size != 1 and str(batch_size) != "1":
        raise ValueError(
            f"GAD recall distillation trains batch_size=1 sequences; got batch_size={batch_size!r}"
        )

    strict_resume = _resolve_strict_resume_inputs(
        resume=Path(resume) if resume is not None else None,
        resume_state=Path(resume_state) if resume_state is not None else None,
        resume_dir=Path(resume_dir) if resume_dir is not None else None,
        resume_indexer_checkpoint=(
            Path(resume_indexer_checkpoint) if resume_indexer_checkpoint is not None else None
        ),
        expect_checkpoint_sha256=expect_checkpoint_sha256,
    )
    if allow_loss_branch and strict_resume is None:
        raise ValueError("--allow-loss-branch requires --resume / strict trainer_state.pt")
    warm_start = init_checkpoint if init_checkpoint is not None else resume_checkpoint
    if strict_resume is not None and warm_start is not None:
        raise ValueError(
            "--init-checkpoint (weights-only) and --resume (strict trainer_state.pt) "
            "cannot be combined"
        )
    warm_start_sha: str | None = None
    if warm_start is not None:
        warm_start = Path(warm_start)
        warm_start_sha = verify_checkpoint_sha256(
            warm_start, expect_checkpoint_sha256, context="GAD init checkpoint"
        )
    elif expect_checkpoint_sha256 is not None and strict_resume is None:
        raise ValueError("--expect-checkpoint-sha256 requires --init-checkpoint or --resume")

    set_seed(seed)
    resolved_device = get_device(prefer_device or device)
    dtype = torch.bfloat16 if resolved_device.type in ("cuda", "xpu") else torch.float32
    env_info = get_environment_info(resolved_device)

    model_cfg = config.get("model") or {}
    model_repo = str(model_cfg.get("repo") or model_cfg.get("repo_id"))
    model_rev = str(model_cfg["revision"]) if model_cfg.get("revision") is not None else None
    training_cfg = config.get("training") or {}
    hierarchical_cfg = config.get("hierarchical") or {}
    indexer_cfg = config.get("indexer") or {}
    gpu_safety_cfg = config.get("gpu_safety") or {}
    cooldown_s = max(0.0, float(gpu_safety_cfg.get("inter_step_cooldown_seconds", 0.0)))

    default_qc = int(training_cfg.get("query_chunk_size", 256))
    use_streaming_teacher = bool(
        arm_cfg.get("use_streaming_teacher", training_cfg.get("use_streaming_teacher", False))
    )
    k_chunk_blocks = int(arm_cfg.get("k_chunk_blocks", training_cfg.get("k_chunk_blocks", 1024)))
    attn_implementation = str(model_cfg.get("attn_implementation", "eager"))
    group_size = int(arm_cfg.get("group_size", hierarchical_cfg.get("group_size", 4)))
    candidate_budget = int(
        arm_cfg.get("candidate_budget", hierarchical_cfg.get("candidate_budget", 2048))
    )
    token_budget = int(arm_cfg.get("token_budget", hierarchical_cfg.get("token_budget", 512)))
    mandatory_sink_blocks = int(hierarchical_cfg.get("mandatory_sink_blocks", 1))
    warmup_full_layers = int(hierarchical_cfg.get("warmup_full_layers", 0))
    release_after_group = bool(hierarchical_cfg.get("release_after_group", True))
    raw_f2l = arm_cfg.get("follower_to_leader", hierarchical_cfg.get("follower_to_leader"))
    follower_to_leader = (
        {int(f): int(l) for f, l in raw_f2l.items()} if isinstance(raw_f2l, Mapping) else None
    )
    reuse_layers = tuple(sorted({int(i) for i in (hierarchical_cfg.get("reuse_layers") or ())}))
    skip_reuse_layers = bool(hierarchical_cfg.get("skip_reuse_layers", False))

    stages = resolve_length_curriculum(
        config,
        seq_len_override=(int(seq_len) if seq_len is not None else None),
        max_tokens=(int(max_tokens) if max_tokens is not None else None),
    )
    base_lr = float(lr if lr is not None else arm_cfg.get("lr", training_cfg.get("lr", 5e-5)))
    stage_lr_multipliers = resolve_stage_lr_multipliers(arm_cfg, training_cfg)
    min_lr_ratio = float(training_cfg.get("min_lr_ratio", 0.1))
    warmup_ratio = float(training_cfg.get("warmup_ratio", 0.1))
    weight_decay = float(training_cfg.get("weight_decay", 0.01))
    grad_clip = float(training_cfg.get("grad_clip", 1.0))
    synthetic_ratio = float(arm_cfg.get("synthetic_ratio", 0.0))
    if not (0.0 <= synthetic_ratio <= 1.0):
        raise ValueError(f"synthetic_ratio must be in [0, 1], got {synthetic_ratio}")

    host_bb = load_host_backbone(
        host_key=host,
        model_repo=model_repo,
        model_rev=model_rev,
        model_root=Path(model_root) if model_root is not None else None,
        device=resolved_device,
        dtype=dtype,
        query_chunk_size=_resolve_stage_query_chunk_size(config, stages[0].seq_len, default_qc),
        attn_implementation=attn_implementation,
    )
    model, tokenizer, adapter = host_bb.model, host_bb.tokenizer, host_bb.adapter
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    backbone_sha_before = compute_backbone_fingerprint(model)
    model_sha = str(host_bb.model_sha) if host_bb.model_sha is not None else None

    parent_meta: dict[str, Any] = {}
    if strict_resume is not None:
        assert strict_resume["indexer_path"] is not None
        indexer_bank, parent_meta = IndexerBank.load_checkpoint(
            Path(strict_resume["indexer_path"]), map_location=resolved_device
        )
        indexer_bank = indexer_bank.to(device=resolved_device, dtype=torch.float32)
    elif warm_start is not None:
        indexer_bank, parent_meta = IndexerBank.load_checkpoint(
            warm_start, map_location=resolved_device
        )
        indexer_bank = indexer_bank.to(device=resolved_device, dtype=torch.float32)
    else:
        spec = adapter.get_model_spec(model)
        sparse_layers = indexer_cfg.get("sparse_layers")
        if sparse_layers is None:
            sparse_layers = adapter.full_attention_layers(model)
        indexer_bank = IndexerBank.from_model_spec(
            spec,
            _indexer_config_from_cfg(config),
            sparse_layers=[int(layer) for layer in sparse_layers],
        ).to(device=resolved_device, dtype=torch.float32)
    indexer_bank.train()
    r = int(indexer_bank.config.block_size)
    validate_length_curriculum(stages, block_size=r)

    parent_tokens_seen = int(parent_meta.get("tokens_seen", 0))
    if strict_resume is not None:
        stored_config = dict((strict_resume.get("state") or {}).get("config") or {})
        if "parent_tokens_seen" in stored_config:
            parent_tokens_seen = int(stored_config["parent_tokens_seen"])

    eff_token_budget = int(
        arm_cfg.get("token_budget", indexer_cfg.get("token_budget", token_budget))
    )
    loss_config = build_loss_config(
        arm_cfg,
        block_size=r,
        token_budget=eff_token_budget,
        default_teacher_pool=str(
            arm_cfg.get(
                "teacher_pool", indexer_cfg.get("teacher_pool", indexer_bank.config.teacher_pool)
            )
        ),
    )
    hcfg = HierarchicalConfig(
        group_size=group_size,
        candidate_budget=candidate_budget,
        token_budget=eff_token_budget,
        release_after_group=release_after_group,
        mandatory_sink_blocks=mandatory_sink_blocks,
        warmup_full_layers=warmup_full_layers,
        follower_to_leader=follower_to_leader,
    )
    hcfg.validate()

    base_run_config: dict[str, Any] = {
        "arm": str(arm),
        "model_sha": model_sha,
        "backbone_sha256": str(backbone_sha_before),
        "block_size": int(r),
        "group_size": int(group_size),
        "candidate_budget": int(candidate_budget),
        "token_budget": int(hcfg.token_budget),
        "mandatory_sink_blocks": int(mandatory_sink_blocks),
        "warmup_full_layers": int(warmup_full_layers),
        "reuse_layers": list(reuse_layers),
        "skip_reuse_layers": skip_reuse_layers,
        "follower_to_leader": (
            {str(f): int(l) for f, l in sorted(follower_to_leader.items())}
            if follower_to_leader is not None
            else None
        ),
        "loss_config": loss_config.to_dict(),
        "grad_clip": float(grad_clip),
        "synthetic_ratio": float(synthetic_ratio),
        "max_tokens": (int(max_tokens) if max_tokens is not None else None),
        "seq_len_override": (int(seq_len) if seq_len is not None else None),
        "max_steps": (int(max_steps) if max_steps is not None else None),
        "grad_accum_steps": int(grad_accum_steps),
        "stage_tokens": [stage.to_dict() for stage in stages],
    }
    if stage_lr_multipliers is not None:
        base_run_config["stage_lr_multipliers"] = list(stage_lr_multipliers)
    loss_branch_meta: dict[str, Any] | None = None
    if strict_resume is not None:
        assert strict_resume["state"] is not None
        resumed_state = strict_resume["state"]
        if resume_indexer_checkpoint is not None:
            meta_step = parent_meta.get("opt_steps")
            meta_tokens = parent_meta.get("tokens_seen")
            state_step = int(resumed_state.get("opt_step", -1))
            state_tokens = int(resumed_state.get("tokens_seen", -1))
            if meta_step is None or int(meta_step) != state_step:
                raise ValueError(
                    "Strict-resume indexer override opt_steps mismatch: "
                    f"indexer={meta_step} != trainer_state={state_step}"
                )
            if meta_tokens is None or int(meta_tokens) != state_tokens:
                raise ValueError(
                    "Strict-resume indexer override tokens_seen mismatch: "
                    f"indexer={meta_tokens} != trainer_state={state_tokens}"
                )
            meta_bb = parent_meta.get("backbone_sha")
            if meta_bb is not None and str(meta_bb) != str(backbone_sha_before):
                raise ValueError(
                    "Strict-resume indexer override backbone_sha mismatch: "
                    f"indexer={meta_bb} != current={backbone_sha_before}"
                )
        if not allow_loss_branch:
            stored_cfg = dict((resumed_state or {}).get("config") or {})
            patched_cfg = dict(stored_cfg)
            # A completed curriculum run may be continued with a larger max_tokens horizon
            # (e.g. arm3 step 160 -> Stage 3 64K). Allow monotonic extension only; all other
            # run-config fields remain under strict equality checks.
            if "max_tokens" in stored_cfg and "max_tokens" in base_run_config:
                old_mt = stored_cfg.get("max_tokens")
                cur_mt = base_run_config.get("max_tokens")
                if cur_mt is not None and (old_mt is None or int(cur_mt) >= int(old_mt)):
                    patched_cfg["max_tokens"] = cur_mt
            # Allow extending a curriculum with additional tail stages (e.g. appending 64K)
            # only when the stored stage plan is an exact prefix of the current plan.
            old_stages = stored_cfg.get("stage_tokens")
            cur_stages = base_run_config.get("stage_tokens")
            if (
                isinstance(old_stages, list)
                and isinstance(cur_stages, list)
                and len(cur_stages) >= len(old_stages)
                and cur_stages[: len(old_stages)] == old_stages
            ):
                patched_cfg["stage_tokens"] = cur_stages
            if "loss_config" in stored_cfg and "loss_config" in base_run_config:
                stored_loss = stored_cfg.get("loss_config") or {}
                current_loss = base_run_config.get("loss_config") or {}
                if _normalize_loss_config_for_resume(stored_loss) == _normalize_loss_config_for_resume(current_loss):
                    patched_cfg["loss_config"] = dict(current_loss)
            if patched_cfg != stored_cfg:
                patched_state = dict(resumed_state)
                patched_state["config"] = patched_cfg
                resumed_state = patched_state
                strict_resume = {**strict_resume, "state": resumed_state}
        validate_cfg = (
            {k: v for k, v in base_run_config.items() if k not in ("arm", "loss_config")}
            if allow_loss_branch
            else base_run_config
        )
        validate_strict_resume_state(
            resumed_state,
            trainer="gad_recall_distillation",
            seed=seed,
            run_config=validate_cfg,
        )
        if allow_loss_branch:
            prev_cfg = dict(resumed_state.get("config") or {})
            loss_branch_meta = {
                "from_arm": prev_cfg.get("arm"),
                "from_loss_config": prev_cfg.get("loss_config"),
                "from_opt_step": int(resumed_state.get("opt_step", 0)),
                "from_tokens_seen": int(resumed_state.get("tokens_seen", 0)),
                "from_trainer_state": str(Path(strict_resume["state_path"]).as_posix()),
                "from_indexer_checkpoint": str(Path(strict_resume["indexer_path"]).as_posix()),
                "from_indexer_sha256": strict_resume.get("resumed_from_sha256"),
            }
        stored_opt_step = int(resumed_state.get("opt_step", 0))
        if max_opt_steps is not None and stored_opt_step >= int(max_opt_steps):
            raise ValueError(
                f"max_opt_steps={max_opt_steps} is not greater than the resumed "
                f"opt_step={stored_opt_step}"
            )

    train_dir = Path(
        (config.get("corpus") or {}).get("train_dir")
        or (config.get("train_corpus") or {}).get("output_dir", "data/train_corpus_v1")
    )
    train_jsonl = train_dir / "train.jsonl"
    train_manifest = train_dir / "manifest.yaml"
    train_dataset_sha: str | None = None
    if train_manifest.is_file():
        manifest_payload = yaml.safe_load(train_manifest.read_text(encoding="utf-8"))
        if isinstance(manifest_payload, Mapping):
            train_dataset_sha = manifest_payload.get("train_dataset_sha")

    raw_recall_files = recall_train_files if recall_train_files is not None else recall_train_data
    if raw_recall_files is None:
        corpus_cfg = config.get("corpus") or {}
        raw_recall_files = corpus_cfg.get("recall_train_files") or corpus_cfg.get(
            "recall_train_file"
        )
    if raw_recall_files is None:
        recall_paths: list[Path] = []
    elif isinstance(raw_recall_files, (str, Path)):
        recall_paths = [Path(raw_recall_files)]
    else:
        recall_paths = [Path(p) for p in raw_recall_files]

    raw_prep_cache = (
        prep_cache_dir
        if prep_cache_dir is not None
        else (config.get("corpus") or {}).get("prep_cache_dir")
    )
    resolved_prep_cache_dir = Path(raw_prep_cache) if raw_prep_cache is not None else None

    tokenized_general_docs: list[tuple[str, list[int]]] | None = None
    general_cache_info: dict[str, Any] | None = None
    if synthetic_ratio < 1.0:
        tokenized_general_docs, general_cache_info = load_or_build_general_tokenized_docs(
            train_jsonl,
            tokenizer,
            prep_cache_dir=resolved_prep_cache_dir,
            model_repo=model_repo,
            model_revision=model_rev,
            train_dataset_sha=train_dataset_sha,
        )
        print(
            f"[GAD prep] general_docs cache hit={general_cache_info['hit']} "
            f"docs={general_cache_info['docs']} tok={general_cache_info['tokens']:,} "
            f"elapsed={general_cache_info['elapsed_s']:.2f}s key={str(general_cache_info['cache_key'])[:12]}",
            flush=True,
        )

    synthetic_buckets: list[_PreparedSyntheticBucket] = []
    recall_cache_info: dict[str, Any] | None = None
    if synthetic_ratio > 0.0:
        tokenizer_adapter = HFTokenizerAdapter(tokenizer, desc=host or model_repo)
        synthetic_buckets, recall_cache_info = load_or_build_synthetic_buckets(
            recall_paths,
            tokenizer,
            tokenizer_adapter,
            block_size=r,
            max_seq_len=max(stage.seq_len for stage in stages),
            prep_cache_dir=resolved_prep_cache_dir,
            model_repo=model_repo,
            model_revision=model_rev,
        )
        print(
            f"[GAD prep] recall_buckets cache hit={recall_cache_info['hit']} "
            f"samples={recall_cache_info['samples']} "
            f"elapsed={recall_cache_info['elapsed_s']:.2f}s key={str(recall_cache_info['cache_key'])[:12]}",
            flush=True,
        )

    match_synthetic_to_stage = bool(
        arm_cfg.get(
            "match_synthetic_to_stage", training_cfg.get("match_synthetic_to_stage", False)
        )
    )
    stage_plans = [
        _stage_sample_plan(
            stage_index=index,
            stage=stage,
            train_jsonl=train_jsonl,
            tokenizer=tokenizer,
            synthetic_buckets=synthetic_buckets,
            synthetic_ratio=synthetic_ratio,
            seed=seed,
            match_synthetic_to_stage=match_synthetic_to_stage,
            tokenized_general_docs=tokenized_general_docs,
        )
        for index, stage in enumerate(stages)
    ]
    flat = _flatten_stages(stage_plans)
    if max_steps is not None:
        flat = flat[: int(max_steps)]
    if not flat:
        raise ValueError("GAD recall training plan is empty")
    stage_fingerprints = [stage.fingerprint for stage in stage_plans]
    if strict_resume is not None:
        assert strict_resume["state"] is not None
        stored_extra = dict((strict_resume["state"] or {}).get("extra") or {})
        validate_extra: dict[str, Any] = {
            "stage_fingerprints": stage_fingerprints,
            "flat_length": len(flat),
        }
        # Continuing a completed curriculum with appended tail stages is allowed only when
        # the stored stage-fingerprint list is an exact prefix of the current plan.
        old_fp = stored_extra.get("stage_fingerprints")
        if (
            isinstance(old_fp, list)
            and len(stage_fingerprints) >= len(old_fp)
            and stage_fingerprints[: len(old_fp)] == old_fp
        ):
            validate_extra["stage_fingerprints"] = old_fp
        old_len = stored_extra.get("flat_length")
        if isinstance(old_len, int) and len(flat) >= int(old_len):
            validate_extra["flat_length"] = int(old_len)
        validate_strict_resume_state(
            strict_resume["state"],
            trainer="gad_recall_distillation",
            seed=seed,
            run_config={},
            extra=validate_extra,
        )

    backend = GADRecallDistillationBackend(
        indexer_bank,
        loss_config,
        hierarchical_config=hcfg,
        release_after_group=release_after_group,
        reuse_layers=reuse_layers,
        skip_reuse_layers=skip_reuse_layers,
        grad_accum_steps=int(grad_accum_steps),
        backward_enabled=True,
        teacher_pool=loss_config.teacher_pool,
        use_streaming_teacher=use_streaming_teacher,
        k_chunk_blocks=k_chunk_blocks,
    )
    adapter.set_attention_backend(backend)
    adapter.install(model)
    optimizer = torch.optim.AdamW(
        indexer_bank.parameters(),
        lr=base_lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )
    optimizer.zero_grad(set_to_none=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train_steps.jsonl"
    if log_path.exists() and strict_resume is None:
        log_path.unlink()
    reset_peak_memory_stats(resolved_device)
    t_start = time.perf_counter()

    total_steps = len(flat)
    warmup_steps = max(0, int(round(total_steps * warmup_ratio)))
    scheduler_state = {
        "total_steps": int(total_steps),
        "warmup_steps": int(warmup_steps),
        "min_lr_ratio": float(min_lr_ratio),
        "base_lr": float(base_lr),
    }

    pool_captured_total = 0
    pool_total_total = 0
    pool_rows_total = 0
    pool_captured_by_layer: dict[int, int] = {}
    pool_total_by_layer: dict[int, int] = {}

    if strict_resume is not None:
        state = strict_resume["state"]
        assert state is not None
        cursor = dict(state.get("data_cursor") or {})
        if cursor.get("kind") != "stage_step":
            raise ValueError(
                f"Unsupported GAD trainer_state data_cursor kind: {cursor.get('kind')!r}"
            )
        opt_step = int(state.get("opt_step", 0))
        if int(cursor.get("next_global_step", opt_step)) != opt_step:
            raise ValueError(
                "trainer_state data_cursor next_global_step is inconsistent with opt_step"
            )
        if opt_step < 0 or opt_step > len(flat):
            raise ValueError(
                f"trainer_state opt_step={opt_step} is outside the current plan [0, {len(flat)}]"
            )
        if cursor.get("next_stage_index") is not None:
            exp_stage = flat[opt_step].stage_index if opt_step < len(flat) else len(stage_plans)
            exp_local = flat[opt_step].stage_step if opt_step < len(flat) else 0
            if int(cursor["next_stage_index"]) != exp_stage or int(
                cursor.get("next_stage_step", 0)
            ) != exp_local:
                raise ValueError(
                    "trainer_state stage cursor does not match the rebuilt curriculum: "
                    f"stored=({cursor['next_stage_index']},{cursor.get('next_stage_step')}) "
                    f"expected=({exp_stage},{exp_local})"
                )
        consumed = _consumed_counts(flat, opt_step)
        if int(state.get("tokens_seen", 0)) != consumed["tokens_seen"]:
            raise ValueError(
                "trainer_state tokens_seen does not match the rebuilt plan "
                f"({state.get('tokens_seen')} != {consumed['tokens_seen']})"
            )
        cur_stage = flat[opt_step].stage_index if opt_step < len(flat) else len(stage_plans)
        exp_stage_tok = (
            _stage_tokens_before(flat, opt_step, cur_stage) if cur_stage < len(stage_plans) else 0
        )
        if int(state.get("stage_tokens_seen", exp_stage_tok)) != exp_stage_tok:
            raise ValueError(
                "trainer_state stage_tokens_seen does not match the rebuilt plan "
                f"({state.get('stage_tokens_seen')} != {exp_stage_tok})"
            )
        for key in ("next_general_index", "next_synthetic_index"):
            if key in cursor and int(cursor[key]) != consumed[key]:
                raise ValueError(
                    f"trainer_state data_cursor {key}={cursor[key]} is inconsistent with "
                    f"the rebuilt plan (expected {consumed[key]})"
                )
        stored_scheduler = dict(state.get("scheduler") or {})
        if stored_scheduler:
            stored_base_lr = float(stored_scheduler.get("base_lr", base_lr))
            if lr is not None and not math.isclose(float(lr), stored_base_lr, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(
                    f"Strict resume lr mismatch: requested lr={lr} != trainer_state base_lr={stored_base_lr}"
                )
            scheduler_state = {
                "total_steps": int(stored_scheduler.get("total_steps", total_steps)),
                "warmup_steps": int(stored_scheduler.get("warmup_steps", warmup_steps)),
                "min_lr_ratio": float(stored_scheduler.get("min_lr_ratio", min_lr_ratio)),
                "base_lr": stored_base_lr,
            }
        try:
            optimizer.load_state_dict(state["optimizer"])
        except (KeyError, ValueError) as exc:
            raise ValueError(
                "trainer_state.pt optimizer state is incompatible with the current IndexerBank"
            ) from exc
        optimizer.zero_grad(set_to_none=True)
        restore_rng_state(state["rng"])
        stored_extra = dict(state.get("extra") or {})
        pool_captured_total = int(stored_extra.get("leader_gold_pool_captured", 0))
        pool_total_total = int(stored_extra.get("leader_gold_pool_total", 0))
        pool_rows_total = int(stored_extra.get("leader_gold_pool_rows", 0))
        pool_captured_by_layer = {
            int(k): int(v)
            for k, v in (stored_extra.get("leader_gold_pool_captured_by_layer") or {}).items()
        }
        pool_total_by_layer = {
            int(k): int(v)
            for k, v in (stored_extra.get("leader_gold_pool_total_by_layer") or {}).items()
        }
        tokens_seen = int(state.get("tokens_seen", consumed["tokens_seen"]))
        start_step = opt_step
        resumed_sha = strict_resume.get("resumed_from_sha256")
        resumed_from_sha256 = str(resumed_sha) if resumed_sha is not None else None
        strict = True
    else:
        opt_step = 0
        tokens_seen = 0
        start_step = 0
        resumed_from_sha256 = warm_start_sha
        strict = False

    if max_opt_steps is not None and opt_step >= int(max_opt_steps):
        raise ValueError(
            f"max_opt_steps={max_opt_steps} is not greater than the resumed opt_step={opt_step}"
        )

    sched_total = int(scheduler_state["total_steps"])
    sched_warmup = int(scheduler_state["warmup_steps"])
    sched_min_ratio = float(scheduler_state["min_lr_ratio"])
    sched_base_lr = float(scheduler_state["base_lr"])
    current_lr = sched_base_lr
    last_step_metrics: dict[str, Any] = {}
    status = "ok"
    failure_reason: str | None = None
    save_every = max(1, int(save_every_steps or training_cfg.get("save_every_steps", 50)))
    log_every = max(1, int(log_every_steps))

    def _save_checkpoint(next_opt_step: int) -> Path:
        optimizer.zero_grad(set_to_none=True)
        next_stage = flat[next_opt_step].stage_index if next_opt_step < len(flat) else len(stage_plans)
        stage_tok = (
            _stage_tokens_before(flat, next_opt_step, next_stage)
            if next_stage < len(stage_plans)
            else 0
        )
        recall_so_far = (
            float(pool_captured_total) / float(pool_total_total) if pool_total_total > 0 else 0.0
        )
        checkpoint_meta = {
            "run_id": output_dir.name,
            "phase": 8,
            "subsystem": "8B",
            "arm": str(arm),
            "seed": int(seed),
            "host": host,
            "model_repo": model_repo,
            "model_revision": model_rev,
            "model_sha": model_sha,
            "backbone_sha": backbone_sha_before,
            "block_size": r,
            "group_size": group_size,
            "candidate_budget": candidate_budget,
            "token_budget": hcfg.token_budget,
            "mandatory_sink_blocks": mandatory_sink_blocks,
            "tokens_seen": int(tokens_seen),
            "stage_tokens_seen": int(stage_tok),
            "opt_steps": int(next_opt_step),
            "planned_steps": int(len(flat)),
            "status": status,
            "strict_resume": strict,
            "resumed_from_sha256": resumed_from_sha256,
            "leader_gold_pool_recall": recall_so_far,
            "leader_gold_pool_captured": int(pool_captured_total),
            "leader_gold_pool_total": int(pool_total_total),
            "leader_gold_pool_rows": int(pool_rows_total),
        }
        indexer_bank.save_checkpoint(output_dir / "indexer.pt", metadata=checkpoint_meta)
        trainer_state = build_trainer_state(
            trainer="gad_recall_distillation",
            run_id=output_dir.name,
            seed=seed,
            config={
                **base_run_config,
                "flat_length": int(len(flat)),
                "stage_fingerprints": stage_fingerprints,
                "parent_tokens_seen": int(parent_tokens_seen),
            },
            optimizer=optimizer,
            lr=current_lr,
            opt_step=int(next_opt_step),
            tokens_seen=int(tokens_seen),
            stage_tokens_seen=int(stage_tok),
            data_cursor=_cursor_for_step(flat, stage_plans, next_opt_step),
            indexer_checkpoint=output_dir / "indexer.pt",
            scheduler=scheduler_state,
            best_metric=(recall_so_far if pool_total_total > 0 else None),
            best_metric_name="leader_gold_pool_recall",
            extra={
                "stage_fingerprints": stage_fingerprints,
                "flat_length": int(len(flat)),
                "leader_gold_pool_captured": int(pool_captured_total),
                "leader_gold_pool_total": int(pool_total_total),
                "leader_gold_pool_rows": int(pool_rows_total),
                "leader_gold_pool_captured_by_layer": {
                    str(k): int(v) for k, v in sorted(pool_captured_by_layer.items())
                },
                "leader_gold_pool_total_by_layer": {
                    str(k): int(v) for k, v in sorted(pool_total_by_layer.items())
                },
            },
            named_parameters=indexer_bank.named_parameters(),
        )
        return save_trainer_state(output_dir / TRAINER_STATE_FILENAME, trainer_state)

    active_stage_index = -1
    backbone_module = model.model if hasattr(model, "model") else model
    overall_peak_alloc = 0
    overall_peak_reserved = 0
    saved_stage_checkpoints: list[dict[str, Any]] = []
    stage_telemetry: dict[int, dict[str, Any]] = {
        int(stage.index): {
            "executed_steps": 0,
            "executed_tokens": 0,
            "general_steps": 0,
            "synthetic_steps": 0,
            "general_tokens": 0,
            "synthetic_tokens": 0,
            "step_time_sum_s": 0.0,
            "teacher_time_sum_s": 0.0,
            "kl_sum": 0.0,
            "answer_sum": 0.0,
            "margin_sum": 0.0,
            "grad_norm_sum": 0.0,
            "peak_vram_allocated_bytes": 0,
            "peak_vram_reserved_bytes": 0,
        }
        for stage in stage_plans
    }
    try:
        for global_step in range(start_step, len(flat)):
            if max_opt_steps is not None and opt_step >= int(max_opt_steps):
                break
            planned = flat[global_step]
            stage = stage_plans[planned.stage_index]
            if planned.stage_index != active_stage_index:
                adapter.set_query_chunk_size(
                    _resolve_stage_query_chunk_size(config, stage.seq_len, default_qc)
                )
                reset_peak_memory_stats(resolved_device)
                active_stage_index = planned.stage_index

            sample = planned.sample
            stage_lr_mult = stage_lr_multiplier_for(stage_lr_multipliers, planned.stage_index)
            current_lr = (
                sched_base_lr
                * _cosine_warmup_lr_multiplier(
                    global_step, sched_total, sched_warmup, sched_min_ratio
                )
                * stage_lr_mult
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

            optimizer.zero_grad(set_to_none=True)
            backend.set_step_context(labels=sample.labels, step=global_step, seed=seed)
            input_ids = torch.tensor([sample.ids], dtype=torch.long, device=resolved_device)
            synchronize(resolved_device)
            _t_step_0 = time.perf_counter()
            with torch.no_grad():
                backbone_module(input_ids=input_ids, use_cache=False)

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(indexer_bank.parameters(), grad_clip).item()
            )
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite gradient norm {grad_norm} at step {global_step}")
            optimizer.step()
            synchronize(resolved_device)
            step_time_s = max(1e-9, time.perf_counter() - _t_step_0)
            step_tok_per_s = float(len(sample.ids)) / step_time_s
            teacher_time_s = float(backend.last_teacher_time_s)
            stage_peak_alloc = int(max_memory_allocated(resolved_device) or 0)
            stage_peak_reserved = int(max_memory_reserved(resolved_device) or 0)
            overall_peak_alloc = max(overall_peak_alloc, stage_peak_alloc)
            overall_peak_reserved = max(overall_peak_reserved, stage_peak_reserved)
            opt_step += 1
            tokens_seen += len(sample.ids)

            layer_metrics = backend.last_layer_metrics
            layer_values = list(layer_metrics.values())
            leader_values = [v for v in layer_values if v.get("is_leader", 0.0) > 0.0]
            follower_values = [v for v in layer_values if v.get("is_leader", 0.0) == 0.0]

            def _avg(vals: list[dict[str, float]], key: str) -> float:
                return sum(float(v.get(key, 0.0)) for v in vals) / max(1, len(vals))

            mean_kl = _avg(layer_values, "kl")
            mean_answer = _avg(layer_values, "answer_loss")
            mean_margin = _avg(layer_values, "margin_loss")
            st = stage_telemetry[int(planned.stage_index)]
            st["executed_steps"] += 1
            st["executed_tokens"] += len(sample.ids)
            if sample.source == "synthetic":
                st["synthetic_steps"] += 1
                st["synthetic_tokens"] += len(sample.ids)
            else:
                st["general_steps"] += 1
                st["general_tokens"] += len(sample.ids)
            st["step_time_sum_s"] += step_time_s
            st["teacher_time_sum_s"] += teacher_time_s
            st["kl_sum"] += float(mean_kl)
            st["answer_sum"] += float(mean_answer)
            st["margin_sum"] += float(mean_margin)
            st["grad_norm_sum"] += float(grad_norm)
            st["peak_vram_allocated_bytes"] = max(
                int(st["peak_vram_allocated_bytes"]), stage_peak_alloc
            )
            st["peak_vram_reserved_bytes"] = max(
                int(st["peak_vram_reserved_bytes"]), stage_peak_reserved
            )
            step_pool_captured = sum(
                int(v.get("leader_gold_pool_captured", 0.0)) for v in leader_values
            )
            step_pool_total = sum(int(v.get("leader_gold_pool_total", 0.0)) for v in leader_values)
            step_pool_rows = sum(int(v.get("leader_gold_pool_rows", 0.0)) for v in leader_values)
            pool_captured_total += step_pool_captured
            pool_total_total += step_pool_total
            pool_rows_total += step_pool_rows
            for layer_idx, value in layer_metrics.items():
                if value.get("leader_gold_pool_total", 0.0) > 0.0:
                    pool_captured_by_layer[layer_idx] = pool_captured_by_layer.get(
                        layer_idx, 0
                    ) + int(value["leader_gold_pool_captured"])
                    pool_total_by_layer[layer_idx] = pool_total_by_layer.get(layer_idx, 0) + int(
                        value["leader_gold_pool_total"]
                    )
            step_pool_recall = (
                float(step_pool_captured) / float(step_pool_total) if step_pool_total > 0 else 0.0
            )
            last_step_metrics = {
                "step": int(opt_step),
                "stage_index": int(planned.stage_index),
                "stage_step": int(planned.stage_step),
                "seq_len": int(stage.seq_len),
                "sample_tokens": int(len(sample.ids)),
                "tokens_seen": int(tokens_seen),
                "lr": float(current_lr),
                "grad_norm": float(grad_norm),
                "step_time_s": float(step_time_s),
                "tok_per_s": float(step_tok_per_s),
                "teacher_time_s": float(teacher_time_s),
                "peak_vram_allocated_bytes": int(stage_peak_alloc),
                "peak_vram_reserved_bytes": int(stage_peak_reserved),
                "mean_kl": float(mean_kl),
                "mean_answer_loss": float(mean_answer),
                "mean_margin_loss": float(mean_margin),
                "leader_mean_kl": float(_avg(leader_values, "kl")),
                "follower_mean_kl": float(_avg(follower_values, "kl")),
                "leader_mean_answer_loss": float(_avg(leader_values, "answer_loss")),
                "follower_mean_answer_loss": float(_avg(follower_values, "answer_loss")),
                "leader_mean_margin_loss": float(_avg(leader_values, "margin_loss")),
                "follower_mean_margin_loss": float(_avg(follower_values, "margin_loss")),
                "leader_gold_pool_recall": float(step_pool_recall),
                "leader_gold_pool_captured": int(step_pool_captured),
                "leader_gold_pool_total": int(step_pool_total),
                "leader_gold_pool_rows": int(step_pool_rows),
                "mean_candidate_pool_tokens": float(_avg(follower_values, "candidate_pool_tokens")),
            }
            if opt_step % log_every == 0 or opt_step == 1 or opt_step == len(flat):
                _append_jsonl(
                    log_path,
                    {
                        "type": "train",
                        **last_step_metrics,
                        "stage": int(planned.stage_index),
                        "source": sample.source,
                        "source_file": sample.source_file,
                        "layers": {
                            str(lid): {k: float(val) for k, val in metrics.items()}
                            for lid, metrics in sorted(layer_metrics.items())
                        },
                    },
                )
                print(
                    f"[GAD {arm}] step {opt_step}/{len(flat)} stage={planned.stage_index} "
                    f"L={stage.seq_len} ({sample.source[:3]},n={len(sample.ids)}) tok={tokens_seen:,} "
                    f"kl={mean_kl:.4f} ans={mean_answer:.4f} mar={mean_margin:.4f} "
                    f"poolGoldRec={step_pool_recall:.3f} gn={grad_norm:.3f} "
                    f"tok/s={step_tok_per_s:.0f} t_step={step_time_s:.2f}s t_teach={teacher_time_s:.2f}s "
                    f"vram={stage_peak_alloc / (1024**3):.2f}GiB",
                    flush=True,
                )

            is_stage_end = (
                global_step + 1 >= len(flat)
                or flat[global_step + 1].stage_index != planned.stage_index
            )
            within_limit = max_opt_steps is None or opt_step < int(max_opt_steps)
            if opt_step % save_every == 0 or is_stage_end or (not within_limit):
                _save_checkpoint(opt_step)
            if is_stage_end and save_stage_checkpoints:
                stage_ckpt_dir = output_dir / "stage_checkpoints"
                stage_ckpt_dir.mkdir(parents=True, exist_ok=True)
                stage_ckpt_path = stage_ckpt_dir / (
                    f"stage{int(planned.stage_index)}_L{int(stage.seq_len)}_indexer.pt"
                )
                stage_meta = {
                    "run_id": output_dir.name,
                    "phase": 8,
                    "subsystem": "8C",
                    "arm": str(arm),
                    "seed": int(seed),
                    "stage_index": int(planned.stage_index),
                    "stage_seq_len": int(stage.seq_len),
                    "opt_steps": int(opt_step),
                    "tokens_seen": int(tokens_seen),
                    "stage_executed_steps": int(st["executed_steps"]),
                    "stage_executed_tokens": int(st["executed_tokens"]),
                    "block_size": r,
                    "group_size": group_size,
                    "candidate_budget": candidate_budget,
                    "token_budget": hcfg.token_budget,
                    "mandatory_sink_blocks": mandatory_sink_blocks,
                    "backbone_sha": backbone_sha_before,
                }
                indexer_bank.save_checkpoint(stage_ckpt_path, metadata=stage_meta)
                stage_trainer_state_path = stage_ckpt_dir / (
                    f"stage{int(planned.stage_index)}_L{int(stage.seq_len)}_{TRAINER_STATE_FILENAME}"
                )
                src_trainer_state = output_dir / TRAINER_STATE_FILENAME
                trainer_state_sha: str | None = None
                stage_ckpt_sha = _file_sha256(stage_ckpt_path)
                if src_trainer_state.exists():
                    stage_state_payload = torch.load(
                        src_trainer_state, map_location="cpu", weights_only=False
                    )
                    if isinstance(stage_state_payload, dict):
                        stage_state_payload["indexer_checkpoint"] = stage_ckpt_path.name
                        stage_state_payload["indexer_sha256"] = stage_ckpt_sha
                        stage_state_payload["indexer_bytes"] = int(stage_ckpt_path.stat().st_size)
                        save_trainer_state(stage_trainer_state_path, stage_state_payload)
                    else:
                        shutil.copy2(src_trainer_state, stage_trainer_state_path)
                    trainer_state_sha = _file_sha256(stage_trainer_state_path)
                saved_stage_checkpoints.append(
                    {
                        "stage_index": int(planned.stage_index),
                        "seq_len": int(stage.seq_len),
                        "opt_step": int(opt_step),
                        "tokens_seen": int(tokens_seen),
                        "path": str(stage_ckpt_path.as_posix()),
                        "sha256": stage_ckpt_sha,
                        "trainer_state_path": (
                            str(stage_trainer_state_path.as_posix())
                            if trainer_state_sha is not None
                            else None
                        ),
                        "trainer_state_sha256": trainer_state_sha,
                    }
                )
            if cooldown_s > 0.0:
                time.sleep(cooldown_s)
            if not within_limit:
                break
    finally:
        backend.reset_step_stats()
        adapter.uninstall(model)

    synchronize(resolved_device)
    elapsed_s = time.perf_counter() - t_start
    backbone_sha_after = compute_backbone_fingerprint(model)
    backbone_preserved = str(backbone_sha_after) == str(backbone_sha_before)
    if not backbone_preserved:
        status = "failed"
        failure_reason = (
            "Frozen backbone weights changed during GAD recall distillation: "
            f"before={backbone_sha_before}, after={backbone_sha_after}"
        )

    final_stage_index = flat[opt_step].stage_index if opt_step < len(flat) else len(stage_plans)
    stage_tokens_seen = (
        _stage_tokens_before(flat, opt_step, final_stage_index)
        if final_stage_index < len(stage_plans)
        else 0
    )
    trainer_state_path = _save_checkpoint(opt_step)
    ckpts = checkpoint_artifacts(output_dir, ("indexer.pt", TRAINER_STATE_FILENAME))
    artifact_paths = [
        str(log_path.as_posix()),
        str((output_dir / "train_summary.json").as_posix()),
        *[entry["path"] for entry in ckpts],
    ]

    stage_summaries = []
    for stage in stage_plans:
        st = stage_telemetry[int(stage.index)]
        ex_steps = int(st["executed_steps"])
        ex_tok = int(st["executed_tokens"])
        st_gen_steps = int(st["general_steps"])
        st_syn_steps = int(st["synthetic_steps"])
        st_gen_tok = int(st["general_tokens"])
        st_syn_tok = int(st["synthetic_tokens"])
        step_t_sum = float(st["step_time_sum_s"])
        teach_t_sum = float(st["teacher_time_sum_s"])
        stage_summaries.append(
            {
                "index": int(stage.index),
                "seq_len": int(stage.seq_len),
                "tokens_budget": int(stage.tokens),
                "stage_lr_multiplier": float(
                    stage_lr_multiplier_for(stage_lr_multipliers, int(stage.index))
                ),
                "steps": sum(1 for step in flat if int(step.stage_index) == int(stage.index)),
                "tokens": sum(
                    len(step.sample.ids) for step in flat if int(step.stage_index) == int(stage.index)
                ),
                "executed_steps": ex_steps,
                "executed_tokens": ex_tok,
                "general_steps": st_gen_steps,
                "synthetic_steps": st_syn_steps,
                "actual_synthetic_step_ratio": (
                    float(st_syn_steps) / float(ex_steps) if ex_steps > 0 else 0.0
                ),
                "general_tokens": st_gen_tok,
                "synthetic_tokens": st_syn_tok,
                "actual_synthetic_token_ratio": (
                    float(st_syn_tok) / float(ex_tok) if ex_tok > 0 else 0.0
                ),
                "mean_step_time_s": (step_t_sum / ex_steps) if ex_steps > 0 else 0.0,
                "mean_tok_per_s": (float(ex_tok) / step_t_sum) if step_t_sum > 0.0 else 0.0,
                "mean_teacher_time_s": (teach_t_sum / ex_steps) if ex_steps > 0 else 0.0,
                "teacher_time_frac": (teach_t_sum / step_t_sum) if step_t_sum > 0.0 else 0.0,
                "peak_vram_allocated_bytes": int(st["peak_vram_allocated_bytes"]),
                "peak_vram_reserved_bytes": int(st["peak_vram_reserved_bytes"]),
                "mean_kl": (float(st["kl_sum"]) / ex_steps) if ex_steps > 0 else 0.0,
                "mean_answer_loss": (float(st["answer_sum"]) / ex_steps) if ex_steps > 0 else 0.0,
                "mean_margin_loss": (float(st["margin_sum"]) / ex_steps) if ex_steps > 0 else 0.0,
                "mean_grad_norm": (float(st["grad_norm_sum"]) / ex_steps) if ex_steps > 0 else 0.0,
                "fingerprint": stage.fingerprint,
                "general_available": int(stage.general_available),
                "synthetic_available": int(stage.synthetic_available),
            }
        )
    overall_data_fingerprint = hashlib.sha256(
        ":".join(stage_fingerprints).encode("utf-8")
    ).hexdigest()
    total_gen_steps = sum(1 for step in flat[:opt_step] if step.sample.source == "general")
    total_syn_steps = sum(1 for step in flat[:opt_step] if step.sample.source == "synthetic")
    total_gen_tokens = sum(len(step.sample.ids) for step in flat[:opt_step] if step.sample.source == "general")
    total_syn_tokens = sum(len(step.sample.ids) for step in flat[:opt_step] if step.sample.source == "synthetic")
    leader_gold_pool_recall_total = (
        float(pool_captured_total) / float(pool_total_total) if pool_total_total > 0 else 0.0
    )
    leader_gold_pool_recall_by_layer = {
        lid: (
            float(pool_captured_by_layer[lid]) / float(pool_total_by_layer[lid])
            if pool_total_by_layer.get(lid, 0) > 0
            else 0.0
        )
        for lid in sorted(pool_total_by_layer)
    }
    summary = {
        "run_id": output_dir.name,
        "phase": 8,
        "subsystem": "8B",
        "status": status,
        "failure_reason": failure_reason,
        "arm": str(arm),
        "seed": int(seed),
        "host": host,
        "model_repo": model_repo,
        "model_revision": model_rev,
        "model_sha": model_sha,
        "backbone_sha_before": backbone_sha_before,
        "backbone_sha_after": backbone_sha_after,
        "backbone_preserved": bool(backbone_preserved),
        "block_size": int(r),
        "group_size": int(group_size),
        "candidate_budget": int(candidate_budget),
        "token_budget": int(hcfg.token_budget),
        "mandatory_sink_blocks": int(mandatory_sink_blocks),
        "warmup_full_layers": int(warmup_full_layers),
        "release_after_group": bool(release_after_group),
        "skip_reuse_layers": bool(skip_reuse_layers),
        "reuse_layers": list(reuse_layers),
        "loss_config": loss_config.to_dict(),
        "synthetic_ratio": float(synthetic_ratio),
        "configured_synthetic_ratio": float(synthetic_ratio),
        "overall_data_fingerprint": overall_data_fingerprint,
        "prep_cache": {
            "dir": str(resolved_prep_cache_dir.as_posix()) if resolved_prep_cache_dir is not None else None,
            "general": general_cache_info,
            "recall": recall_cache_info,
        },
        "stages": stage_summaries,
        "stage_checkpoints": saved_stage_checkpoints,
        "planned_steps": int(len(flat)),
        "opt_steps": int(opt_step),
        "tokens_seen": int(tokens_seen),
        "stage_tokens_seen": int(stage_tokens_seen),
        "parent_tokens_seen": int(parent_tokens_seen),
        "init_checkpoint": str(Path(warm_start).as_posix()) if warm_start is not None else None,
        "strict_resume": bool(strict),
        "allow_loss_branch": bool(allow_loss_branch),
        "loss_branch": loss_branch_meta,
        "resumed_from_sha256": resumed_from_sha256,
        "resumed_from": (
            str(Path(strict_resume["indexer_path"]).as_posix())
            if strict_resume is not None and strict_resume.get("indexer_path")
            else None
        ),
        "general_steps": int(total_gen_steps),
        "synthetic_steps": int(total_syn_steps),
        "actual_synthetic_step_ratio": (
            float(total_syn_steps) / float(opt_step) if opt_step > 0 else 0.0
        ),
        "general_tokens": int(total_gen_tokens),
        "synthetic_tokens": int(total_syn_tokens),
        "actual_synthetic_token_ratio": (
            float(total_syn_tokens) / float(tokens_seen) if tokens_seen > 0 else 0.0
        ),
        "leader_gold_pool_recall": float(leader_gold_pool_recall_total),
        "leader_gold_pool_captured": int(pool_captured_total),
        "leader_gold_pool_total": int(pool_total_total),
        "leader_gold_pool_rows": int(pool_rows_total),
        "leader_gold_pool_recall_by_layer": leader_gold_pool_recall_by_layer,
        "final_step": last_step_metrics or None,
        "elapsed_s": float(elapsed_s),
        "peak_vram_allocated_bytes": (
            max(overall_peak_alloc, int(max_memory_allocated(resolved_device) or 0))
            if resolved_device.type in ("cuda", "xpu")
            else max_memory_allocated(resolved_device)
        ),
        "peak_vram_reserved_bytes": (
            max(overall_peak_reserved, int(max_memory_reserved(resolved_device) or 0))
            if resolved_device.type in ("cuda", "xpu")
            else max_memory_reserved(resolved_device)
        ),
        "checkpoint_files": ckpts,
        "checkpoint_artifacts": ckpts,
        "artifact_paths": artifact_paths,
        "trainer_state_path": str(trainer_state_path.as_posix()),
        "scheduler": scheduler_state,
    }
    save_json(output_dir / "train_summary.json", summary)

    record = make_run_record(
        run_id=output_dir.name,
        phase=8,
        status="passed" if status == "ok" else status,
        seed=seed,
        environment=env_info,
        model_sha=model_sha,
        tokenizer_sha=model_sha,
        dataset_sha=train_dataset_sha,
        config={
            "dtype": (
                "bf16_backbone_fp32_indexer"
                if resolved_device.type in ("cuda", "xpu")
                else "fp32"
            ),
            "sequence_length": int(stages[0].seq_len),
            "sequence_lengths": [int(stage.seq_len) for stage in stages],
            "block_size": int(r),
            "token_budget": int(hcfg.token_budget),
            "candidate_budget": int(candidate_budget),
            "group_size": int(group_size),
            "mandatory_sink_blocks": int(mandatory_sink_blocks),
            "sparse_layers": indexer_bank.layer_indices,
            "kv_mode": "independent",
            "train_tokens": int(tokens_seen),
            "arm": str(arm),
            "loss_config": loss_config.to_dict(),
            "leader_gold_pool_recall": float(leader_gold_pool_recall_total),
        },
        metrics={
            "peak_vram_bytes": max_memory_allocated(resolved_device),
            "leader_gold_pool_recall": float(leader_gold_pool_recall_total),
        },
        failure_reason=failure_reason,
        artifact_paths=artifact_paths,
        checkpoint_files=ckpts,
    )
    record["strict_resume"] = bool(strict)
    record["resumed_from_sha256"] = resumed_from_sha256
    record["init_checkpoint"] = summary["init_checkpoint"]
    record["leader_gold_pool_recall_by_layer"] = leader_gold_pool_recall_by_layer
    save_run_manifest(output_dir, record, "manifest.yaml")
    save_run_manifest(output_dir, record, "train_manifest.yaml")
    empty_cache(resolved_device)

    if not backbone_preserved:
        raise RuntimeError(failure_reason)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 8 / 8B: Group-Aware long-context recall distillation "
            "(GAD x Answer Mass / Decoy Margin / Restricted KL)."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/gad_recall_distill.yaml"),
        help="GAD recall distillation YAML config",
    )
    parser.add_argument("--arm", type=str, required=True, help="Pre-registered arm name")
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Weights-only warm start (e.g. runs/phase4_hierarchical/.../indexer.pt)",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="D1 strict resume from trainer_state.pt or a run directory containing one",
    )
    parser.add_argument(
        "--resume-indexer-checkpoint",
        type=Path,
        default=None,
        help=(
            "Override paired indexer checkpoint when resuming from an archived stage "
            "trainer_state.pt (requires --resume and --expect-checkpoint-sha256)"
        ),
    )
    parser.add_argument(
        "--allow-loss-branch",
        action="store_true",
        help=(
            "Allow branching from --resume trainer_state.pt with a different --arm / "
            "loss_config while keeping optimizer, scheduler, RNG, LR schedule, and data order strict"
        ),
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Registered pinned host key (requires --model-root); omit for legacy Qwen3",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=None,
        help="Root of local org/model/revision folders (required with --host)",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Output run directory (default: runs/phase8_gad_recall/<arm>_s<seed>)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Override/cap the total curriculum token budget",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="Force a single sequence length (disables the staged curriculum)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None, help="cpu, cuda, cuda:0, xpu, ...")
    parser.add_argument("--max-opt-steps", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--save-every-steps", type=int, default=None)
    parser.add_argument("--log-every-steps", type=int, default=1)
    parser.add_argument(
        "--expect-checkpoint-sha256",
        type=str,
        default=None,
        help="Expected SHA-256 of the strict-resume indexer.pt",
    )
    parser.add_argument(
        "--recall-train-file",
        type=Path,
        action="append",
        default=None,
        help="Override synthetic recall-grid train file(s); repeatable",
    )
    parser.add_argument(
        "--prep-cache-dir",
        type=Path,
        default=None,
        help="Directory for keyed CPU tokenization/offset preprocessing cache",
    )
    parser.add_argument(
        "--no-stage-checkpoints",
        action="store_true",
        help="Disable archival per-stage indexer checkpoints under stage_checkpoints/",
    )
    args = parser.parse_args()
    run_dir = (
        args.run_dir
        if args.run_dir is not None
        else Path("runs/phase8_gad_recall") / f"{args.arm}_s{args.seed}"
    )
    run_gad_recall_distillation(
        config_path=args.config,
        arm=args.arm,
        run_dir=run_dir,
        init_checkpoint=args.init_checkpoint,
        resume=args.resume,
        resume_indexer_checkpoint=args.resume_indexer_checkpoint,
        allow_loss_branch=args.allow_loss_branch,
        expect_checkpoint_sha256=args.expect_checkpoint_sha256,
        max_opt_steps=args.max_opt_steps,
        max_tokens=args.max_tokens,
        seq_len=args.seq_len,
        seed=args.seed,
        host=args.host,
        model_root=args.model_root,
        device=args.device,
        recall_train_files=args.recall_train_file,
        max_steps=args.max_steps,
        lr=args.lr,
        grad_accum_steps=args.grad_accum_steps,
        save_every_steps=args.save_every_steps,
        log_every_steps=args.log_every_steps,
        prep_cache_dir=args.prep_cache_dir,
        save_stage_checkpoints=not args.no_stage_checkpoints,
    )


if __name__ == "__main__":
    main()
