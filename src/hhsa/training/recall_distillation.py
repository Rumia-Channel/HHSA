"""G2 Long-context recall-specialized Indexer distillation (`docs/long_context_indexer_training.md`).

Implements opt-in retrieval-aware objectives alongside Dense KL distillation without altering
the existing Phase 2–5 trainers:
  - Answer Mass Loss:   L_answer = mean_{q in Q} (1 - sum_{b in A_q} softmax(s_q)_b)
  - Decoy Margin Loss:  L_margin = mean_{q in Q} relu(m - (max_{a in A_q} s_{q,a} - max_{d in D_q\\A_q} s_{q,d}))
  - Restricted KL Loss: KL(p_q || softmax(s_q)) re-normalized over current Top-K blocks S_q ∩ V_q
  - Deterministic KL row sampling (all question rows + random document rows up to `kl_rows`)

All loss math executes in FP32 with strict causality, conflict exclusion on overlapping
evidence/decoy blocks, NaN/Inf-free zero-loss fallbacks, and frozen-backbone verification.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from hhsa.core.compressor import aggregate_teacher_to_blocks, compress_keys_to_blocks
from hhsa.core.contracts import AttentionInputs, AttentionOutput, validate_attention_inputs
from hhsa.core.indexer import IndexerBank, compute_indexer_kl_loss
from hhsa.core.observer import AttentionObserver
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.kernels.torch_reference import dense_attention_reference, repeat_kv
from hhsa.recall_grid.tokenize import HFTokenizerAdapter, span_blocks_with_overlap
from hhsa.training.distillation import (
    CHECKPOINT_ARTIFACT_NAMES,
    TRAINER_STATE_FILENAME,
    _cosine_warmup_lr_multiplier,
    build_train_token_windows,
    build_trainer_state,
    compute_backbone_fingerprint,
    fingerprint_token_windows,
    resolve_resume_inputs,
    restore_rng_state,
    save_trainer_state,
    validate_strict_resume_state,
)
from hhsa.training.host_loading import load_host_backbone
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


def _safe_masked_softmax_fp32(
    scores: torch.Tensor, valid_mask: torch.BoolTensor
) -> tuple[torch.Tensor, torch.BoolTensor]:
    """Compute FP32 softmax over `valid_mask` without NaN on all-False rows."""
    scores_f = scores.to(torch.float32)
    has_valid = valid_mask.any(dim=-1)  # [B, Tq]
    # Replace completely invalid rows with 0 on slot 0 purely for safe softmax numerics, then zero out.
    safe_mask = valid_mask.clone()
    if valid_mask.shape[-1] > 0:
        safe_mask[..., 0] = safe_mask[..., 0] | (~has_valid)
    masked = scores_f.masked_fill(~safe_mask, float("-inf"))
    probs = torch.softmax(masked, dim=-1)
    probs = torch.where(has_valid.unsqueeze(-1), probs, torch.zeros_like(probs))
    return probs, has_valid


def compute_answer_mass_loss(
    scores: torch.Tensor,
    valid_mask: torch.BoolTensor,
    answer_block_mask: torch.BoolTensor,
    question_row_mask: torch.BoolTensor,
) -> tuple[torch.Tensor, int]:
    """Sum of `(1 - sum_{b in A_t} q_{t,b})` over active causal question rows.

    `answer_block_mask` may be `[B, Nb]` (broadcast across query rows) or `[B, Tq, Nb]`.
    Rows with empty causally valid `A_t` or `< 2` valid blocks are excluded.
    """
    if scores.shape[-1] == 0:
        return scores.new_zeros((), dtype=torch.float32), 0
    ans_mask = (
        answer_block_mask[:, None, :].expand_as(valid_mask)
        if answer_block_mask.ndim == 2
        else answer_block_mask
    )
    ans_valid = ans_mask & valid_mask
    active = question_row_mask & ans_valid.any(dim=-1) & (valid_mask.sum(dim=-1) >= 2)
    active_count = int(active.sum().item())
    if active_count == 0:
        return (scores.to(torch.float32) * 0.0).sum(), 0

    probs, _ = _safe_masked_softmax_fp32(scores, valid_mask)
    ans_mass = (probs * ans_valid.to(torch.float32)).sum(dim=-1).clamp(0.0, 1.0)
    per_row = 1.0 - ans_mass
    loss_sum = torch.where(active, per_row, torch.zeros_like(per_row)).sum()
    return loss_sum, active_count


def compute_decoy_margin_loss(
    scores: torch.Tensor,
    valid_mask: torch.BoolTensor,
    answer_block_mask: torch.BoolTensor,
    decoy_block_mask: torch.BoolTensor,
    question_row_mask: torch.BoolTensor,
    *,
    margin: float = 2.0,
) -> tuple[torch.Tensor, int, dict[str, int]]:
    """Sum of `relu(margin - (max_{a in A_t} s_{t,a} - max_{d in D_t\\A_t} s_{t,d}))`.

    Blocks belonging to both `A_t` and `D_t` are excluded from `D_t` and counted in `overlap_stats`.
    Rows without both a valid answer block and a non-overlapping valid decoy block are excluded.
    """
    if scores.shape[-1] == 0:
        return (
            scores.new_zeros((), dtype=torch.float32),
            0,
            {"overlap_blocks": 0, "total_decoy_blocks": 0},
        )
    ans_mask = (
        answer_block_mask[:, None, :].expand_as(valid_mask)
        if answer_block_mask.ndim == 2
        else answer_block_mask
    )
    dec_mask = (
        decoy_block_mask[:, None, :].expand_as(valid_mask)
        if decoy_block_mask.ndim == 2
        else decoy_block_mask
    )
    ans_valid = ans_mask & valid_mask
    dec_raw_valid = dec_mask & valid_mask
    overlap = ans_valid & dec_raw_valid
    dec_clean = dec_raw_valid & (~ans_valid)

    # Report block-level overlap stats over question rows (or sequence level if 2D).
    if decoy_block_mask.ndim == 2:
        ov_cnt = int((answer_block_mask & decoy_block_mask).sum().item())
        tot_dec = int(decoy_block_mask.sum().item())
    else:
        q3 = question_row_mask[:, :, None]
        ov_cnt = int((overlap & q3).sum().item())
        tot_dec = int((dec_raw_valid & q3).sum().item())
    stats = {"overlap_blocks": ov_cnt, "total_decoy_blocks": tot_dec}

    active = question_row_mask & ans_valid.any(dim=-1) & dec_clean.any(dim=-1)
    active_count = int(active.sum().item())
    if active_count == 0:
        return (scores.to(torch.float32) * 0.0).sum(), 0, stats

    scores_f = scores.to(torch.float32)
    neg_large = torch.full_like(scores_f, -1e9)
    # Only evaluate amax on active rows to guarantee finite gradients without -inf arithmetic.
    act_scores = scores_f[active]
    act_ans = ans_valid[active]
    act_dec = dec_clean[active]
    max_ans = torch.where(act_ans, act_scores, neg_large[active]).amax(dim=-1)
    max_dec = torch.where(act_dec, act_scores, neg_large[active]).amax(dim=-1)
    loss_rows = F.relu(float(margin) - (max_ans - max_dec))
    return loss_rows.sum(), active_count, stats


def compute_restricted_kl_loss(
    scores: torch.Tensor,
    teacher_probs: torch.Tensor,
    valid_mask: torch.BoolTensor,
    topk_blocks: int,
    *,
    mode: str = "student_topk",
) -> tuple[torch.Tensor, int]:
    """KL(p_renorm || q_renorm) restricted to a non-differentiable Top-K block set ``S_t``.

    Supported ``mode`` values:
    - ``"student_topk"``: ``S_t = TopK(scores.detach(), k) ∩ valid_mask`` (default).
    - ``"union_topk"``: ``S_t = (TopK(scores.detach(), k) ∪ TopK(teacher_probs.detach(), k)) ∩ valid_mask``,
      preventing high-mass teacher blocks outside the student's current Top-K from losing gradient.

    Rows with `< 2` selected valid blocks or zero teacher mass inside `S_t` are excluded.
    """
    if mode not in ("student_topk", "union_topk"):
        raise ValueError(
            f"restrict_kl mode must be 'student_topk' or 'union_topk', got {mode!r}"
        )
    b, tq, nb = scores.shape
    k = min(int(topk_blocks), nb)
    if nb == 0 or k < 2:
        return (scores.to(torch.float32) * 0.0).sum(), 0

    with torch.no_grad():
        det_scores = scores.detach().to(torch.float32).masked_fill(~valid_mask, float("-inf"))
        _, top_idx = torch.topk(det_scores, k=k, dim=-1, largest=True, sorted=False)
        sel_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
        sel_mask.scatter_(dim=-1, index=top_idx, value=True)
        if mode == "union_topk":
            det_teacher = teacher_probs.detach().to(torch.float32).masked_fill(
                ~valid_mask, float("-inf")
            )
            _, t_top_idx = torch.topk(det_teacher, k=k, dim=-1, largest=True, sorted=False)
            t_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
            t_mask.scatter_(dim=-1, index=t_top_idx, value=True)
            sel_mask = sel_mask | t_mask
        sel_mask = sel_mask & valid_mask

        t_sel = teacher_probs.detach().to(torch.float32).masked_fill(~sel_mask, 0.0)
        t_mass = t_sel.sum(dim=-1, keepdim=True)
        has_mass = (t_mass.squeeze(-1) > 1e-12) & (sel_mask.sum(dim=-1) >= 2)
        t_renorm = torch.where(
            has_mass.unsqueeze(-1),
            t_sel / t_mass.clamp_min(1e-12),
            torch.zeros_like(t_sel),
        )
        sel_active = sel_mask & has_mass.unsqueeze(-1)

    return compute_indexer_kl_loss(scores, t_renorm, sel_active)


def sample_kl_query_rows(
    seq_len: int,
    question_row_mask: torch.BoolTensor | None,
    *,
    kl_rows: int | None,
    seed: int,
    step: int,
    device: torch.device | None = None,
) -> torch.BoolTensor:
    """Deterministic KL row selector keeping all question rows + random context rows up to `kl_rows`."""
    if device is None:
        device = question_row_mask.device if question_row_mask is not None else torch.device("cpu")
    if kl_rows is None or kl_rows >= seq_len:
        return torch.ones((seq_len,), dtype=torch.bool, device=device)

    selected = torch.zeros((seq_len,), dtype=torch.bool, device=device)
    if question_row_mask is not None:
        q_1d = question_row_mask[0] if question_row_mask.ndim == 2 else question_row_mask
        selected = selected | q_1d.to(device=device, dtype=torch.bool)
    n_q = int(selected.sum().item())
    remaining = max(0, int(kl_rows) - n_q)
    if remaining > 0:
        non_q = torch.nonzero(~selected, as_tuple=False).squeeze(-1).tolist()
        if non_q:
            rng = random.Random(int(seed) * 1_000_003 + int(step) * 9_973)
            chosen = rng.sample(non_q, min(remaining, len(non_q)))
            selected[chosen] = True
    return selected


@torch.no_grad()
def compute_recall_diagnostics(
    scores: torch.Tensor,
    valid_mask: torch.BoolTensor,
    answer_block_mask: torch.BoolTensor,
    decoy_block_mask: torch.BoolTensor,
    question_row_mask: torch.BoolTensor,
    *,
    topk_blocks: int,
) -> dict[str, float | int]:
    """Compute per-layer answer recall@K, all-evidence recall, worst gold rank, and decoy capture."""
    if scores.shape[-1] == 0:
        return {
            "active_q_rows": 0,
            "answer_block_recall": 0.0,
            "all_evidence_recall": 0.0,
            "worst_gold_rank": 0.0,
            "decoy_capture_rate": 0.0,
        }
    ans_m = (
        answer_block_mask[:, None, :].expand_as(valid_mask)
        if answer_block_mask.ndim == 2
        else answer_block_mask
    )
    dec_m = (
        decoy_block_mask[:, None, :].expand_as(valid_mask)
        if decoy_block_mask.ndim == 2
        else decoy_block_mask
    )
    ans_v = ans_m & valid_mask
    dec_v = dec_m & valid_mask & (~ans_v)
    active = question_row_mask & ans_v.any(dim=-1)
    n_act = int(active.sum().item())
    if n_act == 0:
        return {
            "active_q_rows": 0,
            "answer_block_recall": 0.0,
            "all_evidence_recall": 0.0,
            "worst_gold_rank": 0.0,
            "decoy_capture_rate": 0.0,
        }

    s = scores.detach().to(torch.float32).masked_fill(~valid_mask, float("-inf"))[active]
    av = ans_v[active]
    dv = dec_v[active]
    k = min(int(topk_blocks), s.shape[-1])
    _, top_idx = torch.topk(s, k=k, dim=-1, largest=True, sorted=True)
    in_topk = torch.zeros_like(av)
    in_topk.scatter_(dim=-1, index=top_idx, value=True)

    ans_hits = (in_topk & av).sum(dim=-1).float()
    ans_tot = av.sum(dim=-1).float().clamp_min(1.0)
    ans_rec = float((ans_hits / ans_tot).mean().item())
    all_ev = float((ans_hits == av.sum(dim=-1).float()).float().mean().item())

    dec_has = dv.any(dim=-1)
    if bool(dec_has.any()):
        dec_cap = float(((in_topk[dec_has] & dv[dec_has]).sum(dim=-1).float() / dv[dec_has].sum(dim=-1).float()).mean().item())
    else:
        dec_cap = 0.0

    # Worst gold rank (1-indexed among valid blocks): count how many blocks score strictly higher than min gold score.
    min_gold = torch.where(av, s, torch.full_like(s, float("inf"))).amin(dim=-1, keepdim=True)
    worst_rank = float(((s > min_gold).sum(dim=-1) + 1).float().mean().item())
    return {
        "active_q_rows": n_act,
        "answer_block_recall": ans_rec,
        "all_evidence_recall": all_ev,
        "worst_gold_rank": worst_rank,
        "decoy_capture_rate": dec_cap,
    }


@dataclass(frozen=True)
class RecallLossConfig:
    """Opt-in G2 recall-specialized loss hyperparameters."""

    lambda_answer: float = 0.0
    mu_margin: float = 0.0
    margin: float = 2.0
    restrict_kl: bool = False
    restrict_topk_blocks: int = 128  # K / r (e.g., 512 / 4 = 128)
    restrict_kl_mode: str = "student_topk"
    kl_rows: int | None = None
    teacher_pool: str = "sum"

    def validate(self) -> None:
        if self.lambda_answer < 0.0:
            raise ValueError(f"lambda_answer must be >= 0, got {self.lambda_answer}")
        if self.mu_margin < 0.0:
            raise ValueError(f"mu_margin must be >= 0, got {self.mu_margin}")
        if self.margin < 0.0:
            raise ValueError(f"margin must be >= 0, got {self.margin}")
        if self.restrict_topk_blocks < 2:
            raise ValueError(f"restrict_topk_blocks must be >= 2, got {self.restrict_topk_blocks}")
        if self.restrict_kl_mode not in ("student_topk", "union_topk"):
            raise ValueError(
                f"restrict_kl_mode must be 'student_topk' or 'union_topk', got {self.restrict_kl_mode!r}"
            )
        if self.teacher_pool not in ("sum", "max"):
            raise ValueError(f"teacher_pool must be 'sum' or 'max', got {self.teacher_pool!r}")


@dataclass
class SampleRecallLabels:
    """Per-sample block masks aligned to the tokenized sequence (derived via host tokenizer)."""

    answer_block_ids: list[int] = field(default_factory=list)
    decoy_block_ids: list[int] = field(default_factory=list)
    question_start_token: int = 0
    question_end_token: int = 0  # exclusive
    overlap_blocks: list[int] = field(default_factory=list)


class RecallDistillationBackend:
    """Frozen-backbone distillation backend adding opt-in Answer Mass, Decoy Margin, and Restricted KL."""

    def __init__(
        self,
        indexer_bank: IndexerBank,
        loss_config: RecallLossConfig,
        *,
        grad_accum_steps: int = 1,
        backward_enabled: bool = True,
    ) -> None:
        loss_config.validate()
        self.indexer_bank = indexer_bank
        self.loss_config = loss_config
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.backward_enabled = backward_enabled
        self._current_labels: SampleRecallLabels | None = None
        self._current_step: int = 0
        self._current_seed: int = 42
        self.last_layer_metrics: dict[int, dict[str, float]] = {}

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
        self.last_layer_metrics.clear()

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        validate_attention_inputs(inputs)
        if not self.indexer_bank.has_layer(inputs.layer_idx):
            return dense_attention_reference(
                inputs, query_chunk_size=query_chunk_size, observer=observer
            )
        if inputs.hidden_states is None:
            raise ValueError("RecallDistillationBackend requires inputs.hidden_states.")
        if inputs.hidden_states.shape[1] != inputs.key.shape[2]:
            raise ValueError("RecallDistillationBackend requires Tq == Tk during training.")

        layer_idx = int(inputs.layer_idx)
        layer_indexer = self.indexer_bank.get_layer(layer_idx)
        r = int(self.indexer_bank.config.block_size)
        b, hq, tq, _d = inputs.query.shape
        _bk, hkv, _tk, _dk = inputs.key.shape
        dv = inputs.value.shape[-1]
        n_rep = hq // hkv
        device = inputs.query.device
        lcfg = self.loss_config

        logical_causal = (
            (inputs.query_positions[:, :, None] >= 0)
            & (inputs.key_positions[:, None, :] >= 0)
            & (inputs.key_positions[:, None, :] <= inputs.query_positions[:, :, None])
        )
        effective_mask = inputs.valid_mask & logical_causal

        with torch.no_grad():
            k_rep = repeat_kv(inputs.key, n_rep)
            v_rep = repeat_kv(inputs.value, n_rep)
            k_rep_t = k_rep.transpose(2, 3)

        if query_chunk_size is None or query_chunk_size <= 0 or tq <= query_chunk_size:
            chunk_bounds = [(0, tq)]
        else:
            chunk_bounds = [
                (s, min(s + query_chunk_size, tq)) for s in range(0, tq, query_chunk_size)
            ]

        out_full = torch.empty((b, hq, tq, dv), dtype=inputs.query.dtype, device=device)

        # Build question-row mask and evidence/decoy block masks for the current sample.
        q_row_mask = torch.zeros((b, tq), dtype=torch.bool, device=device)
        labels = self._current_labels
        if labels is not None and labels.question_end_token > labels.question_start_token:
            qs = max(0, min(tq, int(labels.question_start_token)))
            qe = max(qs, min(tq, int(labels.question_end_token)))
            q_row_mask[:, qs:qe] = True

        kl_row_sel = sample_kl_query_rows(
            tq,
            q_row_mask if labels is not None else None,
            kl_rows=lcfg.kl_rows,
            seed=self._current_seed,
            step=self._current_step,
            device=device,
        )

        with torch.enable_grad():
            hidden = inputs.hidden_states.detach()
            if r == 1:
                k_full = layer_indexer.project_k(hidden, inputs.key_positions)
                n_blk = inputs.key.shape[2]
                blk_elig_all = effective_mask
                comp = None
            else:
                raw_k = layer_indexer.project_k_raw(hidden)
                comp = compress_keys_to_blocks(
                    raw_k,
                    inputs.query_positions,
                    inputs.key_positions,
                    effective_mask,
                    r,
                    k_norm=layer_indexer.k_norm,
                    rope_theta=layer_indexer.config.rope_theta,
                    rotary_dim=layer_indexer.config.rotary_dim,
                    pre_pool_k_norm=layer_indexer.config.pre_pool_k_norm,
                    rms_norm_eps=layer_indexer.config.rms_norm_eps,
                )
                k_full = comp.block_keys
                n_blk = comp.num_blocks
                blk_elig_all = comp.block_eligible_mask
                k_blk_all = torch.div(inputs.key_positions, r, rounding_mode="floor")

            ans_blk_mask = torch.zeros((b, n_blk), dtype=torch.bool, device=device)
            dec_blk_mask = torch.zeros((b, n_blk), dtype=torch.bool, device=device)
            if labels is not None and n_blk > 0:
                valid_ans = [bid for bid in labels.answer_block_ids if 0 <= bid < n_blk]
                valid_dec = [bid for bid in labels.decoy_block_ids if 0 <= bid < n_blk]
                if valid_ans:
                    ans_blk_mask[:, valid_ans] = True
                if valid_dec:
                    dec_blk_mask[:, valid_dec] = True

            # Precompute exact denominators across ALL chunks so objective is invariant to chunk_size!
            kl_elig_all = blk_elig_all & kl_row_sel[None, :, None]
            total_kl_rows = int((kl_elig_all.sum(dim=-1) >= 2).sum().item())
            ans_valid_all = ans_blk_mask[:, None, :] & blk_elig_all
            dec_clean_all = dec_blk_mask[:, None, :] & blk_elig_all & (~ans_valid_all)
            total_ans_rows = int(
                (q_row_mask & ans_valid_all.any(dim=-1) & (blk_elig_all.sum(dim=-1) >= 2))
                .sum()
                .item()
            )
            total_margin_rows = int(
                (q_row_mask & ans_valid_all.any(dim=-1) & dec_clean_all.any(dim=-1)).sum().item()
            )

            kl_scale = 1.0 / (max(1, total_kl_rows) * self.grad_accum_steps)
            ans_scale = lcfg.lambda_answer / (max(1, total_ans_rows) * self.grad_accum_steps)
            margin_scale = lcfg.mu_margin / (max(1, total_margin_rows) * self.grad_accum_steps)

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
            ov_blocks = 0
            tot_dec_blocks = 0
            diag_accum: dict[str, float] = {
                "active_q_rows": 0.0,
                "answer_block_recall_sum": 0.0,
                "all_evidence_recall_sum": 0.0,
                "worst_gold_rank_sum": 0.0,
                "decoy_capture_sum": 0.0,
            }

            for start, end in chunk_bounds:
                with torch.no_grad():
                    q_chunk = inputs.query[:, :, start:end, :]
                    q_pos_chunk = inputs.query_positions[:, start:end]
                    mask_chunk = effective_mask[:, start:end, :]
                    scores = torch.matmul(q_chunk, k_rep_t) * inputs.scaling
                    dense_scores_fp32 = scores.to(torch.float32).masked_fill(
                        ~mask_chunk[:, None, :, :], float("-inf")
                    )
                    has_valid = mask_chunk[:, None, :, :].any(dim=-1, keepdim=True)
                    dense_probs_fp32 = torch.softmax(dense_scores_fp32, dim=-1)
                    dense_probs_fp32 = torch.where(
                        has_valid, dense_probs_fp32, torch.zeros_like(dense_probs_fp32)
                    )
                    teacher_a = dense_probs_fp32.mean(dim=1)
                    probs = dense_probs_fp32.to(inputs.query.dtype)
                    out_full[:, :, start:end, :] = torch.matmul(probs, v_rep)

                if n_blk == 0:
                    continue

                q_row_c = q_row_mask[:, start:end]
                kl_sel_c = kl_row_sel[start:end]
                need_chunk = bool(kl_sel_c.any().item()) or (
                    (lcfg.lambda_answer > 0.0 or lcfg.mu_margin > 0.0) and bool(q_row_c.any().item())
                )
                if not need_chunk:
                    continue

                if r == 1:
                    blk_elig_c = mask_chunk
                    teacher_blk = teacher_a
                else:
                    assert comp is not None
                    q_blk_c = torch.div(q_pos_chunk, r, rounding_mode="floor")
                    comp_valid_c = mask_chunk & (k_blk_all[:, None, :] < q_blk_c[:, :, None])
                    blk_elig_c = comp.block_eligible_mask[:, start:end, :]
                    teacher_blk = aggregate_teacher_to_blocks(
                        teacher_a,
                        comp_valid_c,
                        comp.token_to_block,
                        comp.num_blocks,
                        blk_elig_c,
                        block_size=r,
                        is_contiguous=comp.is_contiguous_blocks,
                        mode=lcfg.teacher_pool,
                    )

                idx_scores = layer_indexer.score_chunk(hidden[:, start:end, :], q_pos_chunk, k_leaf)
                chunk_loss = (idx_scores.to(torch.float32) * 0.0).sum()
                has_grad_term = False

                kl_mask_c = blk_elig_c & kl_sel_c[None, :, None]
                if lcfg.restrict_kl:
                    kl_s, kl_c = compute_restricted_kl_loss(
                        idx_scores,
                        teacher_blk,
                        kl_mask_c,
                        lcfg.restrict_topk_blocks,
                        mode=lcfg.restrict_kl_mode,
                    )
                else:
                    kl_s, kl_c = compute_indexer_kl_loss(idx_scores, teacher_blk, kl_mask_c)
                kl_sum_val += float(kl_s.detach().item())
                kl_cnt_val += kl_c
                if kl_c > 0:
                    chunk_loss = chunk_loss + kl_s * kl_scale
                    has_grad_term = True

                if lcfg.lambda_answer > 0.0 and total_ans_rows > 0:
                    ans_s, ans_c = compute_answer_mass_loss(
                        idx_scores, blk_elig_c, ans_blk_mask, q_row_c
                    )
                    ans_sum_val += float(ans_s.detach().item())
                    ans_cnt_val += ans_c
                    if ans_c > 0:
                        chunk_loss = chunk_loss + ans_s * ans_scale
                        has_grad_term = True

                if lcfg.mu_margin > 0.0 and total_margin_rows > 0:
                    m_s, m_c, ov = compute_decoy_margin_loss(
                        idx_scores,
                        blk_elig_c,
                        ans_blk_mask,
                        dec_blk_mask,
                        q_row_c,
                        margin=lcfg.margin,
                    )
                    margin_sum_val += float(m_s.detach().item())
                    margin_cnt_val += m_c
                    ov_blocks = max(ov_blocks, ov["overlap_blocks"])
                    tot_dec_blocks = max(tot_dec_blocks, ov["total_decoy_blocks"])
                    if m_c > 0:
                        chunk_loss = chunk_loss + m_s * margin_scale
                        has_grad_term = True

                if bool(q_row_c.any().item()) and labels is not None:
                    d_c = compute_recall_diagnostics(
                        idx_scores,
                        blk_elig_c,
                        ans_blk_mask,
                        dec_blk_mask,
                        q_row_c,
                        topk_blocks=lcfg.restrict_topk_blocks,
                    )
                    n_q_c = float(d_c["active_q_rows"])
                    if n_q_c > 0:
                        diag_accum["active_q_rows"] += n_q_c
                        diag_accum["answer_block_recall_sum"] += float(d_c["answer_block_recall"]) * n_q_c
                        diag_accum["all_evidence_recall_sum"] += float(d_c["all_evidence_recall"]) * n_q_c
                        diag_accum["worst_gold_rank_sum"] += float(d_c["worst_gold_rank"]) * n_q_c
                        diag_accum["decoy_capture_sum"] += float(d_c["decoy_capture_rate"]) * n_q_c

                if self.backward_enabled and has_grad_term:
                    chunk_loss.backward()

            if self.backward_enabled and n_blk > 0 and k_full.requires_grad and k_leaf.grad is not None:
                k_full.backward(k_leaf.grad)

        q_tot = diag_accum["active_q_rows"]
        self.last_layer_metrics[layer_idx] = {
            "kl": kl_sum_val / kl_cnt_val if kl_cnt_val > 0 else 0.0,
            "kl_active_rows": float(kl_cnt_val),
            "answer_loss": ans_sum_val / ans_cnt_val if ans_cnt_val > 0 else 0.0,
            "answer_active_rows": float(ans_cnt_val),
            "margin_loss": margin_sum_val / margin_cnt_val if margin_cnt_val > 0 else 0.0,
            "margin_active_rows": float(margin_cnt_val),
            "overlap_blocks": float(ov_blocks),
            "total_decoy_blocks": float(tot_dec_blocks),
            "answer_block_recall": diag_accum["answer_block_recall_sum"] / q_tot if q_tot > 0 else 0.0,
            "all_evidence_recall": diag_accum["all_evidence_recall_sum"] / q_tot if q_tot > 0 else 0.0,
            "worst_gold_rank": diag_accum["worst_gold_rank_sum"] / q_tot if q_tot > 0 else 0.0,
            "decoy_capture_rate": diag_accum["decoy_capture_sum"] / q_tot if q_tot > 0 else 0.0,
        }
        return AttentionOutput(output=out_full, selected_positions=None, diagnostics={})


def _load_recall_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load either hhsa-recall-grid/1 dataset files or flat per-item JSONL."""
    from hhsa.recall_grid.io import read_dataset

    try:
        meta, documents = read_dataset(path)
        split = meta.get("split")
        flat: list[dict[str, Any]] = []
        for doc in documents:
            doc_text = str(doc["doc"])
            for item in doc.get("items") or []:
                flat.append(
                    {
                        "id": item.get("id"),
                        "split": split,
                        "document": doc_text,
                        "question": str(item.get("q", item.get("question", ""))),
                        "evidence_spans": item.get("evidence_spans") or [],
                        "decoy_spans": item.get("decoy_spans") or [],
                    }
                )
        return flat
    except ValueError:
        opener = gzip.open if path.suffix == ".gz" else open
        items: list[dict[str, Any]] = []
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        return items


def _prepare_recall_sample(
    item: dict[str, Any],
    tokenizer: Any,
    tk_adapter: HFTokenizerAdapter,
    *,
    block_size: int,
    max_seq_len: int,
) -> tuple[list[int], SampleRecallLabels] | None:
    """Tokenize a recall-grid item and derive evidence/decoy block masks; reject truncated evidence."""
    doc_text = str(item["document"])
    question = str(item["question"])
    full_text = f"{doc_text}\n\nQuestion: {question}\nAnswer:"
    offsets = tk_adapter.offsets(full_text)
    ids = tokenizer.encode(full_text, add_special_tokens=False)
    if len(ids) != len(offsets) or len(ids) < block_size * 2:
        return None

    ev_spans = item.get("evidence_spans") or []
    dec_spans = item.get("decoy_spans") or []
    span_info = span_blocks_with_overlap(offsets, ev_spans, dec_spans, block_size)

    # Reject sample if truncation would cut off question or evidence blocks.
    if len(ids) > max_seq_len:
        return None

    q_char_start = len(doc_text)
    q_tok_start = len(ids)
    for idx, (a, b) in enumerate(offsets):
        if b > q_char_start:
            q_tok_start = idx
            break

    labels = SampleRecallLabels(
        answer_block_ids=span_info["evidence_blocks"],
        decoy_block_ids=span_info["decoy_blocks"],
        question_start_token=q_tok_start,
        question_end_token=len(ids),
        overlap_blocks=span_info["overlap_blocks"],
    )
    return ids, labels


def run_recall_distillation(
    *,
    config_path: Path,
    arm: str,
    resume_checkpoint: Path | None = None,
    resume_state: Path | None = None,
    resume_dir: Path | None = None,
    expect_checkpoint_sha256: str | None = None,
    max_opt_steps: int | None = None,
    run_dir: Path,
    host: str | None = None,
    model_root: Path | None = None,
    recall_train_data: Path | None = None,
    seed: int = 42,
    max_steps: int | None = None,
    seq_len_override: int | None = None,
) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if arm not in cfg["arms"]:
        raise ValueError(f"Unknown arm {arm!r}; available: {sorted(cfg['arms'])}")
    arm_cfg = cfg["arms"][arm]
    if max_opt_steps is not None and int(max_opt_steps) < 1:
        raise ValueError(f"max_opt_steps must be >= 1 when provided, got {max_opt_steps}")
    resume = resolve_resume_inputs(
        resume_checkpoint=resume_checkpoint,
        resume_state=resume_state,
        resume_dir=resume_dir,
        expect_checkpoint_sha256=expect_checkpoint_sha256,
    )
    if resume["indexer_path"] is None:
        raise ValueError(
            "Recall distillation requires a parent Indexer checkpoint: pass resume_checkpoint, "
            "resume_state, or resume_dir"
        )
    strict_state = resume["state"]

    set_seed(seed)
    device = get_device()
    dtype = torch.bfloat16 if device.type in ("cuda", "xpu") else torch.float32
    env_info = get_environment_info(device)

    model_repo = str(cfg["model"]["repo"])
    model_rev = str(cfg["model"]["revision"])
    seq_len = int(seq_len_override or cfg["training"]["seq_len"])
    qc = int(cfg["training"].get("query_chunk_size", 256))
    lr = float(arm_cfg.get("lr", cfg["training"]["lr"]))
    min_lr_ratio = float(cfg["training"].get("min_lr_ratio", 0.1))
    warmup_ratio = float(cfg["training"].get("warmup_ratio", 0.1))
    grad_clip = float(cfg["training"].get("grad_clip", 1.0))
    target_tokens = int(cfg["training"]["target_tokens"])
    synth_ratio = float(arm_cfg.get("synthetic_ratio", 0.0))

    bb = load_host_backbone(
        host_key=host,
        model_repo=model_repo,
        model_rev=model_rev,
        model_root=model_root,
        device=device,
        dtype=dtype,
        query_chunk_size=qc,
    )
    model, tokenizer, adapter = bb.model, bb.tokenizer, bb.adapter
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    backbone_sha_before = compute_backbone_fingerprint(model)

    indexer_bank, prev_meta = IndexerBank.load_checkpoint(
        resume["indexer_path"], map_location=device
    )
    indexer_bank = indexer_bank.to(device=device, dtype=torch.float32)
    indexer_bank.train()
    r = int(indexer_bank.config.block_size)

    lcfg = RecallLossConfig(
        lambda_answer=float(arm_cfg.get("lambda_answer", 0.0)),
        mu_margin=float(arm_cfg.get("mu_margin", 0.0)),
        margin=float(arm_cfg.get("margin", 2.0)),
        restrict_kl=bool(arm_cfg.get("restrict_kl", False)),
        restrict_topk_blocks=int(arm_cfg.get("restrict_topk_blocks", max(2, 512 // r))),
        kl_rows=(int(arm_cfg["kl_rows"]) if arm_cfg.get("kl_rows") is not None else None),
        teacher_pool=str(arm_cfg.get("teacher_pool", indexer_bank.config.teacher_pool)),
    )
    lcfg.validate()
    loss_config_dict = {
        "lambda_answer": lcfg.lambda_answer,
        "mu_margin": lcfg.mu_margin,
        "margin": lcfg.margin,
        "restrict_kl": lcfg.restrict_kl,
        "restrict_topk_blocks": lcfg.restrict_topk_blocks,
        "kl_rows": lcfg.kl_rows,
        "teacher_pool": lcfg.teacher_pool,
    }
    if strict_state is not None:
        validate_strict_resume_state(
            strict_state,
            trainer="recall_distillation",
            seed=seed,
            run_config={
                "seq_len": int(seq_len),
                "block_size": int(r),
                "query_chunk_size": int(qc),
                "arm": arm,
                "target_tokens": int(target_tokens),
                "max_steps": max_steps,
                "synthetic_ratio": float(synth_ratio),
                "loss_config": loss_config_dict,
                "model_sha": str(bb.model_sha),
            },
        )

    # Load general text training windows from train_corpus_v1 (strictly disjoint from dev/test).
    train_dir = Path(cfg["corpus"]["train_dir"])
    train_jsonl = train_dir / "train.jsonl"
    train_manifest = train_dir / "manifest.yaml"
    train_sha = (
        yaml.safe_load(train_manifest.read_text(encoding="utf-8")).get("train_dataset_sha")
        if train_manifest.is_file()
        else None
    )
    gen_windows = build_train_token_windows(
        train_jsonl, tokenizer, seq_len=seq_len, seed=seed
    )

    # Load optional synthetic train samples (strictly train split, never dev/test).
    synth_samples: list[tuple[list[int], SampleRecallLabels]] = []
    rejected_synth = 0
    if synth_ratio > 0.0:
        if recall_train_data is None:
            recall_train_data = Path(cfg["corpus"]["recall_train_file"])
        tk_adapter = HFTokenizerAdapter(tokenizer, desc=host or model_repo)
        raw_items = _load_recall_jsonl(recall_train_data)
        for item in raw_items:
            if item.get("split") in ("dev", "test", "E", "V", "F1", "F2"):
                raise ValueError(
                    f"Refusing to train on non-train split item {item.get('id')} (split={item.get('split')!r})"
                )
            prep = _prepare_recall_sample(
                item, tokenizer, tk_adapter, block_size=r, max_seq_len=seq_len
            )
            if prep is None:
                rejected_synth += 1
            else:
                synth_samples.append(prep)
        if not synth_samples:
            raise ValueError(
                f"No valid synthetic training samples fit within seq_len={seq_len} from {recall_train_data}"
            )

    # Build deterministic mixed schedule across all arms so C/D/E/F share identical sequence order.
    rng = random.Random(seed + 777)
    gen_idx = 0
    synth_idx = 0
    schedule: list[tuple[str, list[int], SampleRecallLabels | None]] = []
    est_steps = max_steps if max_steps is not None else max(1, target_tokens // seq_len)
    for _ in range(est_steps):
        use_synth = (synth_ratio > 0.0) and (rng.random() < synth_ratio)
        if use_synth:
            ids, lbl = synth_samples[synth_idx % len(synth_samples)]
            synth_idx += 1
            schedule.append(("synthetic", ids, lbl))
        else:
            ids = gen_windows[gen_idx % len(gen_windows)]
            gen_idx += 1
            schedule.append(("general", ids, None))

    total_steps = len(schedule)
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    schedule_fingerprint = fingerprint_token_windows([ids for _kind, ids, _lbl in schedule])
    if strict_state is not None:
        validate_strict_resume_state(
            strict_state,
            trainer="recall_distillation",
            seed=seed,
            run_config={},
            extra={"schedule_fingerprint": schedule_fingerprint},
        )
        cursor = dict(strict_state.get("data_cursor") or {})
        if cursor.get("kind", "step") != "step":
            raise ValueError(f"Unsupported recall trainer_state data_cursor kind: {cursor.get('kind')!r}")
        start_step = int(cursor.get("next_step", strict_state.get("opt_step", 0)))
        if start_step != int(strict_state.get("opt_step", start_step)):
            raise ValueError(
                f"trainer_state data_cursor next_step={start_step} != opt_step={strict_state.get('opt_step')}"
            )
        if start_step < 0 or start_step > total_steps:
            raise ValueError(
                f"trainer_state data_cursor next_step={start_step} is outside the current "
                f"schedule [0, {total_steps}]"
            )
        plan_gen = sum(1 for kind, _ids, _lbl in schedule[:start_step] if kind == "general")
        plan_synth = sum(1 for kind, _ids, _lbl in schedule[:start_step] if kind == "synthetic")
        if "next_general_index" in cursor and int(cursor["next_general_index"]) != plan_gen:
            raise ValueError(
                f"trainer_state data_cursor next_general_index={cursor['next_general_index']} is "
                f"inconsistent with the rebuilt schedule (expected {plan_gen})"
            )
        if "next_synthetic_index" in cursor and int(cursor["next_synthetic_index"]) != plan_synth:
            raise ValueError(
                f"trainer_state data_cursor next_synthetic_index={cursor['next_synthetic_index']} is "
                f"inconsistent with the rebuilt schedule (expected {plan_synth})"
            )
        scheduler_state = dict(strict_state.get("scheduler") or {})
        if scheduler_state:
            sched_total = int(scheduler_state.get("total_steps", total_steps))
            sched_warmup = int(scheduler_state.get("warmup_steps", warmup_steps))
            sched_min_ratio = float(scheduler_state.get("min_lr_ratio", min_lr_ratio))
            sched_base_lr = float(scheduler_state.get("base_lr", lr))
        else:
            sched_total, sched_warmup = total_steps, warmup_steps
            sched_min_ratio, sched_base_lr = min_lr_ratio, lr
        if max_opt_steps is not None and start_step >= int(max_opt_steps):
            raise ValueError(
                f"max_opt_steps={max_opt_steps} is not greater than the resumed opt_step={start_step}"
            )
    else:
        start_step = 0
        sched_total, sched_warmup = total_steps, warmup_steps
        sched_min_ratio, sched_base_lr = min_lr_ratio, lr
    scheduler_state = {
        "total_steps": int(sched_total),
        "warmup_steps": int(sched_warmup),
        "min_lr_ratio": float(sched_min_ratio),
        "base_lr": float(sched_base_lr),
    }

    backend = RecallDistillationBackend(indexer_bank, lcfg, grad_accum_steps=1, backward_enabled=True)
    adapter.set_attention_backend(backend)
    adapter.install(model)

    optimizer = torch.optim.AdamW(
        indexer_bank.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=float(cfg["training"].get("weight_decay", 0.01)),
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_steps.jsonl"
    reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    if strict_state is not None:
        try:
            optimizer.load_state_dict(strict_state["optimizer"])
        except (KeyError, ValueError) as exc:
            raise ValueError(
                "trainer_state.pt optimizer state is incompatible with the current IndexerBank"
            ) from exc
        optimizer.zero_grad(set_to_none=True)
        restore_rng_state(strict_state["rng"])
        tokens_seen = int(strict_state["tokens_seen"])
        n_gen_used = plan_gen
        n_synth_used = plan_synth
        opt_step = start_step
    else:
        tokens_seen = 0
        n_gen_used = 0
        n_synth_used = 0
        opt_step = 0
    step_logs: list[dict[str, Any]] = []
    current_lr = float(sched_base_lr)

    for step_idx in range(start_step, total_steps):
        src_kind, tok_ids, labels = schedule[step_idx]
        mult = _cosine_warmup_lr_multiplier(
            step_idx, sched_total, sched_warmup, sched_min_ratio
        )
        current_lr = sched_base_lr * mult
        for pg in optimizer.param_groups:
            pg["lr"] = current_lr

        optimizer.zero_grad(set_to_none=True)
        backend.set_step_context(labels=labels, step=step_idx, seed=seed)
        input_ids = torch.tensor([tok_ids], dtype=torch.long, device=device)

        with torch.no_grad():
            backbone = model.model if hasattr(model, "model") else model
            backbone(input_ids=input_ids, use_cache=False)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(indexer_bank.parameters(), grad_clip).item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite gradient norm {grad_norm} at step {step_idx}")
        optimizer.step()
        opt_step += 1

        tokens_seen += len(tok_ids)
        if src_kind == "synthetic":
            n_synth_used += 1
        else:
            n_gen_used += 1

        lm = backend.last_layer_metrics
        mean_kl = sum(v["kl"] for v in lm.values()) / max(1, len(lm))
        mean_ans = sum(v["answer_loss"] for v in lm.values()) / max(1, len(lm))
        mean_mar = sum(v["margin_loss"] for v in lm.values()) / max(1, len(lm))
        mean_rec = sum(v["answer_block_recall"] for v in lm.values()) / max(1, len(lm))
        entry = {
            "step": step_idx,
            "source": src_kind,
            "seq_len": len(tok_ids),
            "tokens_seen": tokens_seen,
            "lr": current_lr,
            "grad_norm": grad_norm,
            "mean_kl": mean_kl,
            "mean_answer_loss": mean_ans,
            "mean_margin_loss": mean_mar,
            "mean_answer_block_recall": mean_rec,
        }
        step_logs.append(entry)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        if step_idx == 0 or (step_idx + 1) % max(1, total_steps // 10) == 0 or step_idx + 1 == total_steps:
            print(
                f"[G2 {arm}] step {step_idx+1}/{total_steps} ({src_kind[:3]}) "
                f"tok={tokens_seen} kl={mean_kl:.4f} ans={mean_ans:.4f} mar={mean_mar:.4f} "
                f"ansRec={mean_rec:.3f} gnorm={grad_norm:.3f}",
                flush=True,
            )
        if max_opt_steps is not None and opt_step >= int(max_opt_steps):
            break

    synchronize(device)
    elapsed_s = time.perf_counter() - t_start
    adapter.uninstall(model)

    backbone_sha_after = compute_backbone_fingerprint(model)
    if backbone_sha_after != backbone_sha_before:
        raise RuntimeError("Frozen backbone weights changed during recall distillation!")

    ckpt_path = run_dir / "indexer.pt"
    ckpt_meta = {
        "run_id": run_dir.name,
        "phase": 7,
        "arm": arm,
        "seed": seed,
        "host": host,
        "model_repo": model_repo,
        "model_sha": bb.model_sha,
        "resume_checkpoint": (
            str(resume["indexer_path"].as_posix()) if resume["indexer_path"] is not None else None
        ),
        "resume_state": str(resume["state_path"].as_posix()) if resume["state_path"] else None,
        "resumed_from_sha256": resume["resumed_from_sha256"],
        "strict_resume": bool(resume["strict"]),
        "tokens_seen": tokens_seen,
        "opt_steps": opt_step,
        "planned_steps": total_steps,
        "backbone_sha": backbone_sha_after,
        "loss_config": {
            "lambda_answer": lcfg.lambda_answer,
            "mu_margin": lcfg.mu_margin,
            "margin": lcfg.margin,
            "restrict_kl": lcfg.restrict_kl,
            "restrict_topk_blocks": lcfg.restrict_topk_blocks,
            "kl_rows": lcfg.kl_rows,
            "teacher_pool": lcfg.teacher_pool,
        },
        "synthetic_ratio_configured": synth_ratio,
        "synthetic_steps": n_synth_used,
        "general_steps": n_gen_used,
        "rejected_synthetic_samples": rejected_synth,
        "prev_meta_run_id": prev_meta.get("run_id") if isinstance(prev_meta, dict) else None,
    }
    indexer_bank.save_checkpoint(ckpt_path, metadata=ckpt_meta)
    run_config = {
        "model_repo": model_repo,
        "model_revision": model_rev,
        "model_sha": str(bb.model_sha),
        "seq_len": int(seq_len),
        "block_size": int(r),
        "query_chunk_size": int(qc),
        "arm": arm,
        "target_tokens": int(target_tokens),
        "max_steps": max_steps,
        "synthetic_ratio": float(synth_ratio),
        "loss_config": loss_config_dict,
    }
    trainer_state = build_trainer_state(
        trainer="recall_distillation",
        run_id=run_dir.name,
        seed=seed,
        config=run_config,
        optimizer=optimizer,
        lr=current_lr,
        opt_step=opt_step,
        tokens_seen=tokens_seen,
        stage_tokens_seen=tokens_seen,
        data_cursor={
            "kind": "step",
            "next_step": int(opt_step),
            "next_general_index": int(n_gen_used),
            "next_synthetic_index": int(n_synth_used),
        },
        indexer_checkpoint=ckpt_path,
        scheduler=scheduler_state,
        best_metric=None,
        best_metric_name=None,
        extra={"schedule_fingerprint": schedule_fingerprint},
        named_parameters=indexer_bank.named_parameters(),
    )
    trainer_state_path = save_trainer_state(run_dir / TRAINER_STATE_FILENAME, trainer_state)
    ckpts = checkpoint_artifacts(run_dir, CHECKPOINT_ARTIFACT_NAMES)
    artifact_paths = [
        str((run_dir / "train_summary.json").as_posix()),
        str(log_path.as_posix()),
        *[entry["path"] for entry in ckpts],
    ]

    summary = {
        **ckpt_meta,
        "elapsed_s": elapsed_s,
        "peak_vram_alloc_bytes": max_memory_allocated(device),
        "peak_vram_reserved_bytes": max_memory_reserved(device),
        "final_step": step_logs[-1] if step_logs else None,
        "checkpoint_artifacts": ckpts,
        "checkpoint_files": ckpts,
        "artifact_paths": artifact_paths,
        "trainer_state_path": str(trainer_state_path.as_posix()),
    }
    save_json(run_dir / "train_summary.json", summary)
    record = make_run_record(
        run_id=run_dir.name,
        phase=7,
        status="passed",
        seed=seed,
        environment=env_info,
        model_sha=bb.model_sha,
        dataset_sha=train_sha,
        config={
            "dtype": str(dtype),
            "sequence_length": seq_len,
            "block_size": r,
            "train_tokens": tokens_seen,
            "arm": arm,
            "loss_config": ckpt_meta["loss_config"],
        },
        metrics={
            "peak_vram_bytes": max_memory_allocated(device),
        },
        artifact_paths=artifact_paths,
        checkpoint_files=ckpts,
    )
    record["resumed_from_sha256"] = resume["resumed_from_sha256"]
    record["strict_resume"] = bool(resume["strict"])
    # `train_manifest.yaml` is the Phase 2-5 convention; keep `manifest.yaml`
    # for existing G2 tooling that predates it.
    save_run_manifest(run_dir, record, "train_manifest.yaml")
    save_run_manifest(run_dir, record)
    empty_cache(device)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/recall_distill.yaml"))
    parser.add_argument("--arm", required=True)
    resume_group = parser.add_mutually_exclusive_group(required=True)
    resume_group.add_argument(
        "--resume", "--resume-checkpoint", dest="resume", type=Path, default=None,
        help="Weights-only warm start (legacy behaviour; optimizer/RNG/cursor are NOT restored)",
    )
    resume_group.add_argument(
        "--resume-state", type=Path, default=None,
        help="Strict training resume from a trainer_state.pt",
    )
    resume_group.add_argument(
        "--resume-dir", type=Path, default=None,
        help="Strict resume from DIR/trainer_state.pt, or weights-only if only indexer.pt exists",
    )
    parser.add_argument("--expect-checkpoint-sha256", type=str, default=None)
    parser.add_argument("--max-opt-steps", type=int, default=None)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--host", default=None)
    parser.add_argument("--model-root", type=Path, default=None)
    parser.add_argument("--recall-train-data", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    args = parser.parse_args()
    run_recall_distillation(
        config_path=args.config,
        arm=args.arm,
        resume_checkpoint=args.resume,
        resume_state=args.resume_state,
        resume_dir=args.resume_dir,
        expect_checkpoint_sha256=args.expect_checkpoint_sha256,
        max_opt_steps=args.max_opt_steps,
        run_dir=args.run_dir,
        host=args.host,
        model_root=args.model_root,
        recall_train_data=args.recall_train_data,
        seed=args.seed,
        max_steps=args.max_steps,
        seq_len_override=args.seq_len,
    )


if __name__ == "__main__":
    main()
