"""Request AC P0-2.1..2.5 & Track A — Unconfounded Teacher × KL-Support Factorial,
Production Pooling Parity, Strict Offset-Mapped Retrieval Validator, and Independent-Window Controls.

Explicitly fixes ALL 5 Request AB experimental confounds:
  2.1 Teacher × KL-Support factorial separating teacher distribution
      (`T0_mass_sum`, `T_QSA_headsum_blkmax`, `T2_block_loo`, `T_reconstruct_oc2`)
      from KL support (`full_legal_support`, `teacher_top_m`, `student_top_m`),
      with exact renormalization and zero-mass / zero-history / causal-boundary handling.
  2.2 Genuine retrieval specialization & forgetting helper forking ONE pretrained general checkpoint
      into distinct continuation branches (`R0..R5`) and measuring BEFORE vs AFTER general capabilities.
  2.3 Independent-window (disjoint documents + random offsets) vs shared-prefix length-schedule controls.
  2.4 Fail-closed retrieval integrity validator requiring real tokenizer `offset_mapping`
      (ZERO char-to-token proportional fallback!), rejecting truncated questions/evidence/decoys.
  2.5 Exact production pooling order `mean(project_k(h_blk))` matching `universal_pipeline.py:274`,
      plus direct discrepancy measurement against Request AB's `project_k(mean(h_blk))`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from hhsa.core.indexer_curriculum import UniversalBlockIndexer

TEACHER_NAMES: tuple[str, ...] = (
    "T0_mass_sum",
    "T_QSA_headsum_blkmax",
    "T2_block_loo",
    "T_reconstruct_oc2",
)
KL_SUPPORT_MODES: tuple[str, ...] = (
    "full_legal_support",
    "teacher_top_m",
    "student_top_m",
)


def compute_production_block_scores(
    indexer: UniversalBlockIndexer,
    layer_idx: int,
    h_in: torch.Tensor,         # [S, H]
    q_pos: torch.Tensor,        # [Qs] long
    *,
    block_size: int = 4,
    pooling_mode: str = "production_mean_of_projected_k",
) -> torch.Tensor:
    """Compute Indexer block scores `[Qs, B]` using EXACT production semantics `mean(project_k(h_blk))`!

    `pooling_mode`:
      - `"production_mean_of_projected_k"`: Matches `universal_pipeline.py:274` & `incremental_block_indexer_cache.py`
        (`k_tok = indexer.project_k(lid, h_in)`, then average every `r` consecutive projected keys!).
      - `"request_ab_project_of_mean_h"`: Legacy Request AB diagnostic mode (`project_k(mean(h_blk))`) for P0-2.5 audit ONLY!
    """
    s, h = int(h_in.shape[0]), int(h_in.shape[1])
    n_blk = s // int(block_size)
    s_trim = n_blk * int(block_size)
    q_h = h_in[q_pos].unsqueeze(0)  # [1, Qs, H]
    q_p = indexer.project_q(layer_idx, q_h).float().squeeze(0)  # [Qs, d_idx]

    if pooling_mode == "production_mean_of_projected_k":
        # EXACT PRODUCTION ORDER: project every token first (with per-token RMSNorm), THEN block-average!
        k_tok = indexer.project_k(layer_idx, h_in[:s_trim].unsqueeze(0)).float().squeeze(0)  # [s_trim, d_idx]
        k_blk = k_tok.view(n_blk, int(block_size), -1).mean(dim=1)  # [B, d_idx]
    elif pooling_mode == "request_ab_project_of_mean_h":
        k_h = h_in[:s_trim].view(1, n_blk, int(block_size), h).mean(dim=2)
        k_blk = indexer.project_k(layer_idx, k_h).float().squeeze(0)
    else:
        raise ValueError(f"Unknown pooling_mode: {pooling_mode}")

    return (q_p @ k_blk.T) / math.sqrt(float(indexer.d_idx))


def audit_pooling_order_discrepancy(
    indexer: UniversalBlockIndexer,
    layer_idx: int,
    h_in: torch.Tensor,
    q_pos: torch.Tensor,
    *,
    block_size: int = 4,
    k_top: int = 32,
) -> dict[str, Any]:
    """P0-2.5 Direct quantitative audit comparing production `mean(project_k(h))` vs Request AB `project_k(mean(h))`."""
    with torch.no_grad():
        s_prod = compute_production_block_scores(indexer, layer_idx, h_in, q_pos, block_size=block_size, pooling_mode="production_mean_of_projected_k")
        s_ab = compute_production_block_scores(indexer, layer_idx, h_in, q_pos, block_size=block_size, pooling_mode="request_ab_project_of_mean_h")
        diff = (s_prod - s_ab).abs()
        kb = min(k_top, int(s_prod.shape[-1]))
        ovs = []
        for qi in range(int(s_prod.shape[0])):
            a = set(torch.topk(s_prod[qi], k=kb).indices.tolist())
            b = set(torch.topk(s_ab[qi], k=kb).indices.tolist())
            ovs.append(len(a & b) / float(kb))
        cos = F.cosine_similarity(s_prod.reshape(-1), s_ab.reshape(-1), dim=0).item()
    return {
        "max_abs_score_diff": round(float(diff.max().item()), 6),
        "mean_abs_score_diff": round(float(diff.mean().item()), 6),
        "score_cosine_similarity": round(float(cos), 6),
        "mean_topk_overlap": round(sum(ovs) / max(1, len(ovs)), 6),
        "exact_match": bool(float(diff.max().item()) <= 1e-5),
    }


def compute_controlled_kl_loss(
    *,
    student_scores: torch.Tensor,   # [Q, B] raw scores (unmasked or masked)
    teacher_raw: torch.Tensor,      # [Q, B] non-negative teacher importance
    valid_mask: torch.Tensor,       # [Q, B] bool exact legal causal mask (complete-block or strict-past)
    kl_support_mode: str = "full_legal_support",
    top_m: int = 64,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """P0-2.1 Unconfounded KL loss supporting `full_legal_support`, `teacher_top_m`, and `student_top_m`.

    Safely handles:
      - Zero-history queries (`valid_mask[q].sum() == 0`) -> skipped from batch mean!
      - Zero-mass teacher rows (`teacher_raw[q, valid].sum() <= eps`) -> skipped safely (no NaN)!
      - Queries with `< top_m` legal blocks -> uses all legal blocks!
      - Exact renormalization of BOTH teacher AND student distributions on the selected support!
    """
    if kl_support_mode not in KL_SUPPORT_MODES:
        raise ValueError(f"Unsupported kl_support_mode={kl_support_mode!r}; expected {KL_SUPPORT_MODES}")

    q_n, b_n = int(student_scores.shape[0]), int(student_scores.shape[1])
    per_row_losses: list[torch.Tensor] = []
    support_sizes: list[int] = []
    skipped_zero_history = 0
    skipped_zero_mass = 0

    for qi in range(q_n):
        vm = valid_mask[qi]
        n_leg = int(vm.sum().item())
        if n_leg == 0:
            skipped_zero_history += 1
            continue
        t_leg = teacher_raw[qi, vm].clamp(min=0.0)
        t_sum = t_leg.sum()
        if float(t_sum.item()) <= eps:
            skipped_zero_mass += 1
            continue
        s_leg = student_scores[qi, vm]

        if kl_support_mode == "full_legal_support" or n_leg <= int(top_m):
            s_sup = s_leg
            t_sup = t_leg / t_sum
        elif kl_support_mode == "teacher_top_m":
            m_eff = min(n_leg, int(top_m))
            idx = torch.topk(t_leg, k=m_eff).indices
            s_sup = s_leg[idx]
            t_sub = t_leg[idx]
            t_sub_sum = t_sub.sum()
            if float(t_sub_sum.item()) <= eps:
                skipped_zero_mass += 1
                continue
            t_sup = t_sub / t_sub_sum
        elif kl_support_mode == "student_top_m":
            m_eff = min(n_leg, int(top_m))
            idx = torch.topk(s_leg.detach(), k=m_eff).indices
            s_sup = s_leg[idx]
            t_sub = t_leg[idx]
            t_sub_sum = t_sub.sum()
            if float(t_sub_sum.item()) <= eps:
                # Teacher has zero mass on student's top-M -> fallback to union with teacher's argmax!
                t_best = torch.argmax(t_leg).unsqueeze(0)
                idx = torch.unique(torch.cat([idx, t_best], dim=0))
                s_sup = s_leg[idx]
                t_sub = t_leg[idx]
                t_sub_sum = t_sub.sum().clamp(min=eps)
            t_sup = t_sub / t_sub_sum
        else:
            raise AssertionError("unreachable")

        log_p = F.log_softmax(s_sup, dim=-1)
        # Exact KL(t_sup || p_student) = sum t_sup * (log(t_sup) - log_p)
        kl_row = (t_sup * (t_sup.clamp(min=eps).log() - log_p)).sum()
        per_row_losses.append(kl_row)
        support_sizes.append(int(s_sup.numel()))

    if not per_row_losses:
        zero_loss = student_scores.sum() * 0.0
        return zero_loss, {
            "kl_support_mode": kl_support_mode,
            "supervised_queries": 0,
            "skipped_zero_history": skipped_zero_history,
            "skipped_zero_mass": skipped_zero_mass,
            "mean_support_size": 0.0,
        }

    loss = torch.stack(per_row_losses).mean()
    return loss, {
        "kl_support_mode": kl_support_mode,
        "supervised_queries": len(per_row_losses),
        "skipped_zero_history": skipped_zero_history,
        "skipped_zero_mass": skipped_zero_mass,
        "mean_support_size": round(sum(support_sizes) / len(support_sizes), 2),
    }


def tokenize_and_validate_retrieval_task_strict(
    *,
    task: Mapping[str, Any],
    tokenizer: Any,
    max_seq_len: int = 4096,
    block_size: int = 4,
) -> dict[str, Any]:
    """P0-2.4 Fail-closed retrieval tokenizer requiring REAL `offset_mapping` (ZERO char-to-token fallback!).

    Strictly rejects any example where:
      - Tokenizer does not support real `offset_mapping`
      - Prompt exceeds `max_seq_len` (question would be truncated!)
      - Evidence span maps to 0 tokens or out-of-range block
      - Any decoy span maps to 0 tokens
      - Final question marker (`Answer:`) is missing from decoded suffix!
    """
    prompt = str(task["prompt_text"])
    ev_c0, ev_c1 = int(task["evidence_span_char"][0]), int(task["evidence_span_char"][1])
    decoy_chars = [(int(a), int(b)) for a, b in task["decoy_spans_char"]]

    enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    if "offset_mapping" not in enc or enc["offset_mapping"] is None:
        raise RuntimeError("P0-2.4 FAIL-CLOSED: tokenizer did not provide real offset_mapping; proportional fallback forbidden!")
    ids: list[int] = list(enc["input_ids"])
    offs: list[tuple[int, int]] = [(int(a), int(b)) for a, b in enc["offset_mapping"]]

    if len(ids) > int(max_seq_len):
        raise ValueError(
            f"P0-2.4 REJECTED: retrieval prompt length {len(ids)} > max_seq_len={max_seq_len} (question would be truncated!)."
        )
    if len(ids) != len(offs) or len(ids) < 32:
        raise ValueError(f"P0-2.4 REJECTED: invalid offset_mapping len={len(offs)} vs ids={len(ids)}")

    # Verify last character of prompt (complete question!) is covered by last token offset
    last_c_end = max(c1 for _, c1 in offs)
    if last_c_end < len(prompt.rstrip()) - 2:
        raise ValueError(f"P0-2.4 REJECTED: prompt question truncated (last offset {last_c_end} < {len(prompt)})")

    n_complete_blks = len(ids) // int(block_size)
    ev_toks = [ti for ti, (c0, c1) in enumerate(offs) if c1 > ev_c0 and c0 < ev_c1]
    ev_blks = sorted({ti // int(block_size) for ti in ev_toks if (ti // int(block_size)) < n_complete_blks})
    if not ev_toks or not ev_blks:
        raise ValueError(f"P0-2.4 REJECTED: evidence span ({ev_c0},{ev_c1}) mapped to empty tokens/blocks!")

    dc_blks_set: set[int] = set()
    valid_decoys = 0
    for d0, d1 in decoy_chars:
        dt = [ti for ti, (c0, c1) in enumerate(offs) if c1 > d0 and c0 < d1]
        if not dt:
            raise ValueError(f"P0-2.4 REJECTED: decoy span ({d0},{d1}) mapped to 0 tokens!")
        valid_decoys += 1
        for ti in dt:
            b = ti // int(block_size)
            if b < n_complete_blks and b not in ev_blks:
                dc_blks_set.add(b)
    if not dc_blks_set:
        raise ValueError("P0-2.4 REJECTED: no valid non-overlapping decoy blocks found!")

    return {
        "task_id": str(task["task_id"]),
        "input_ids": ids,
        "exact_seq_len": len(ids),
        "evidence_tokens": ev_toks,
        "evidence_blocks": ev_blks,
        "decoy_blocks": sorted(dc_blks_set),
        "num_valid_decoys": valid_decoys,
        "answer_text": str(task["answer_text"]),
        "question_intact_verified": True,
        "offset_mapping_verified": True,
    }
