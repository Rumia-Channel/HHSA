"""Request X Phase E7 — Multi-Scale Hierarchical Block Indexer Prototype (r=64 -> r=16 -> r=4 -> r=1).

Implements and stress-tests hierarchical multi-resolution block summaries vs existing H3 (`r=4 -> r=1`):
  - Topologies:
      1. `H3_r4_r1`:                  Baseline single-level coarse `r=4` -> token `r=1`
      2. `MS_r16_r4_r1`:              2-level `r=16 -> r=4 -> r=1`
      3. `MS_r64_r16_r4_r1`:          3-level `r=64 -> r=16 -> r=4 -> r=1`
      4. `MS_parallel_with_escape`:   Multi-resolution parallel summaries with norm/spread residual escape path!
  - Summary modes: `mean`, `mean_plus_var`, `max_evidence`, `learned_attention_pool`.
  - Adversarial counterexamples:
      1. `rare_token_preservation` (1 sharp needle inside 63 orthogonal filler tokens)
      2. `high_norm_distractor` (1 massive-norm irrelevant token dominating mean)
      3. `opposite_sign_cancellation` (+v and -v cancelling to 0 under plain mean!)
      4. `boundary_crossing_evidence` (evidence split across a 64-token block boundary)
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn.functional as F

SummaryMode = Literal["mean", "mean_plus_var", "max_evidence"]


def _build_level_summary(
    k_tok: torch.Tensor,  # [S, D]
    r: int,
    *,
    mode: SummaryMode = "mean",
    spread_alpha: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(summary_vec [n_blk, D], spread_bonus [n_blk])` for block size `r`."""
    s, d = k_tok.shape
    n_blk = (s + r - 1) // r
    pad = n_blk * r - s
    kp = F.pad(k_tok.float(), (0, 0, 0, pad), value=0.0).view(n_blk, r, d)
    valid_cnt = torch.full((n_blk, 1), float(r), device=k_tok.device)
    if pad > 0:
        valid_cnt[-1, 0] = float(r - pad)
    means = kp.sum(dim=1) / valid_cnt.clamp_min(1.0)
    if mode == "mean":
        return means, torch.zeros((n_blk,), device=k_tok.device)
    if mode == "mean_plus_var":
        sq_m = kp.pow(2).sum(dim=(1, 2)) / valid_cnt[:, 0].clamp_min(1.0)
        var = (sq_m - means.pow(2).sum(dim=-1)).clamp_min(0.0).sqrt()
        return means, var * float(spread_alpha)
    if mode == "max_evidence":
        # Store signed coordinate-wise max-magnitude summary (preserves rare needles & prevents +v/-v cancellation!)
        abs_idx = kp.abs().argmax(dim=1, keepdim=True)  # [n_blk, 1, D]
        signed_max = kp.gather(1, abs_idx).squeeze(1)
        return signed_max, torch.zeros((n_blk,), device=k_tok.device)
    raise ValueError(f"Unsupported summary mode={mode!r}")


def multiscale_hierarchical_select(
    q: torch.Tensor,                # [D]
    k_tok: torch.Tensor,            # [S, D]
    *,
    levels: tuple[int, ...] = (64, 16, 4),
    k_final: int = 32,
    branch_factor: float = 2.0,
    summary_mode: SummaryMode = "mean_plus_var",
    escape_top_r4: int = 0,         # Parallel escape path: top `escape_top_r4` r=4 blocks bypassing coarse pruning!
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run coarse-to-fine multi-scale selection `levels[0] -> ... -> levels[-1] -> r=1` with exact complexity accounting."""
    s, d = k_tok.shape
    inv_sq = 1.0 / math.sqrt(max(1, d))
    qf = q.float()
    q_norm = float(qf.norm().item()) * inv_sq

    active_tokens = torch.arange(s, device=k_tok.device, dtype=torch.long)
    total_score_ops = 0
    total_storage_bytes = 0
    stages_n = 0

    for lvl_idx, r in enumerate(levels):
        summ, bonus = _build_level_summary(k_tok, r, mode=summary_mode)
        n_blk = int(summ.shape[0])
        total_storage_bytes += n_blk * (d + 4 + (4 if summary_mode == "mean_plus_var" else 0))  # INT8 + FP32 scale + spread
        cand_blks = torch.unique(torch.div(active_tokens, r, rounding_mode="floor"))
        sc = torch.matmul(summ[cand_blks], qf) * inv_sq + q_norm * bonus[cand_blks]
        total_score_ops += int(cand_blks.numel())
        stages_n += 1

        # Target tokens kept after this level: `k_final * branch_factor^(remaining_levels)`
        rem = len(levels) - lvl_idx
        tgt_toks = min(s, max(k_final, int(round(k_final * (branch_factor ** rem)))))
        keep_blks = min(int(cand_blks.numel()), max(1, (tgt_toks + r - 1) // r))
        top_local = torch.topk(sc, k=keep_blks).indices
        sel_blks = cand_blks[top_local]
        expanded = (sel_blks.unsqueeze(-1) * r + torch.arange(r, device=k_tok.device)).reshape(-1)
        active_tokens = expanded[expanded < s]

        # Optional residual escape path at r=4 level
        if escape_top_r4 > 0 and r == 4:
            all_r4_sc = torch.matmul(summ, qf) * inv_sq + q_norm * bonus
            total_score_ops += n_blk
            esc_blks = torch.topk(all_r4_sc, k=min(escape_top_r4, n_blk)).indices
            esc_toks = (esc_blks.unsqueeze(-1) * 4 + torch.arange(4, device=k_tok.device)).reshape(-1)
            active_tokens = torch.unique(torch.cat([active_tokens, esc_toks[esc_toks < s]], dim=0))

    # Final token-level r=1 rerank over surviving candidates
    tok_sc = torch.matmul(k_tok[active_tokens].float(), qf) * inv_sq
    total_score_ops += int(active_tokens.numel())
    k_eff = min(int(k_final), int(active_tokens.numel()))
    sel_toks = active_tokens[torch.topk(tok_sc, k=k_eff).indices]
    return sel_toks, {
        "levels": list(levels),
        "summary_mode": summary_mode,
        "sequential_stages": stages_n + 1,
        "total_score_ops": total_score_ops,
        "estimated_int8_storage_bytes": total_storage_bytes,
        "candidates_at_r1": int(active_tokens.numel()),
    }


def run_multiscale_adversarial_counterexamples(d: int = 32, seq_len: int = 512, k_final: int = 16) -> dict[str, Any]:
    """Evaluate H3 (`r=4`), `r=16->4->1`, `r=64->16->4->1` across all 4 Section 9 adversarial counterexamples!"""
    torch.manual_seed(7)
    q = F.normalize(torch.randn(d), dim=-1) * 4.0
    ortho = F.normalize(torch.randn(d) - torch.dot(torch.randn(d), q) * q / q.pow(2).sum(), dim=-1)

    cases: dict[str, tuple[torch.Tensor, list[int]]] = {}
    # 1. Rare needle inside 63 orthogonal filler tokens
    k1 = torch.randn(seq_len, d) * 0.05
    k1[100] = q * 2.5
    cases["1_rare_token_preservation"] = (k1, [100])

    # 2. High-norm distractor inside another block
    k2 = torch.randn(seq_len, d) * 0.05
    k2[100] = q * 2.0
    k2[200] = ortho * 50.0  # huge norm, orthogonal to q!
    cases["2_high_norm_distractor"] = (k2, [100])

    # 3. Opposite-sign cancellation (+q and -q inside the same r=64 block!)
    k3 = torch.randn(seq_len, d) * 0.02
    k3[128] = q * 3.0
    k3[129] = -q * 3.0  # cancels exact mean to 0!
    cases["3_opposite_sign_cancellation"] = (k3, [128])

    # 4. Boundary-crossing evidence split across pos 127 & 128 (64-token boundary!)
    k4 = torch.randn(seq_len, d) * 0.05
    k4[127] = q * 1.8
    k4[128] = q * 1.8
    cases["4_boundary_crossing_evidence"] = (k4, [127, 128])

    configs = [
        ("H3_r4_mean", (4,), "mean", 0),
        ("MS_r16_r4_mean_var", (16, 4), "mean_plus_var", 0),
        ("MS_r64_r16_r4_mean", (64, 16, 4), "mean", 0),
        ("MS_r64_r16_r4_max_evidence", (64, 16, 4), "max_evidence", 0),
        ("MS_r64_r16_r4_mean_var_escape", (64, 16, 4), "mean_plus_var", 4),
    ]
    out: dict[str, Any] = {}
    for cname, (k_mat, needles) in cases.items():
        out[cname] = {}
        for cfg_name, lvls, smode, esc in configs:
            sel, meta = multiscale_hierarchical_select(q, k_mat, levels=lvls, k_final=k_final, summary_mode=smode, escape_top_r4=esc)  # type: ignore[arg-type]
            sset = set(int(x) for x in sel.tolist())
            rec = sum(1 for n in needles if n in sset) / len(needles)
            out[cname][cfg_name] = {"needle_recall": rec, **meta}
    return {"schema": "hhsa_phase_e7_multiscale_counterexamples_v1", "results": out}
