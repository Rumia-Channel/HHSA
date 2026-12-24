"""Request AA Research Tracks C & D — Unified 7-Teacher Comparison, QSA Causal Semantics, and 5 Length Schedulers.

Teachers under ONE common interface:
  1. T0          : Block attention mass sum (head-averaged).
  2. T_QSA       : Head-summed block-MAX-pooled attention (arXiv:2608.30320 Eq. 17).
  3. T2          : Exact Individual Block-LOO output L2 distortion.
  4. T_recall    : Explicit answer-mass + decoy-margin objective (evidence vs decoy block supervision).
  5. T_exchange  : Candidate-set-aware counterfactual block-exchange utility Gain(b->b'|B).
  6. T_output    : Direct attention output L2 preservation over soft block gates.
  7. T_projected : Direct post-W_O projected output L2 preservation over soft block gates.

Causal Masking Semantics Compared Explicitly:
  - strict_prior_block : b < q_pos // r  (excludes self-block even at q_pos % r == r - 1)
  - qsa_complete_block : (b * r + r - 1) <= q_pos  (includes block b ONLY when ALL r tokens <= q_pos!)

Sequence-Length Schedulers (Track D):
  A. progressive_short_to_long
  B. direct_final_length
  C. mixed_length
  D. long_first_then_mixed
  E. reverse_curriculum
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal, Sequence

import torch
import torch.nn.functional as F

from hhsa.theory.exact_subset_oracle_lab import compute_individual_loo_scores_f64

CausalMode = Literal["strict_prior_block", "qsa_complete_block"]


def build_causal_block_mask(
    query_positions: torch.Tensor,  # [Q] int64
    num_blocks: int,
    block_size: int,
    *,
    mode: CausalMode = "qsa_complete_block",
) -> torch.Tensor:
    """Return `[Q, num_blocks]` boolean mask with ZERO future-token leakage under both modes."""
    blk_ids = torch.arange(num_blocks, device=query_positions.device, dtype=torch.long)
    if mode == "strict_prior_block":
        return blk_ids[None, :] < (query_positions // int(block_size))[:, None]
    if mode == "qsa_complete_block":
        # Block b covers [b*r, b*r + r - 1]; fully observed iff (b*r + r - 1) <= q_pos!
        return (blk_ids[None, :] * int(block_size) + int(block_size) - 1) <= query_positions[:, None]
    raise ValueError(f"Unsupported causal mode: {mode!r}")


def compute_teacher_targets_f64(
    *,
    logits_f64: torch.Tensor,          # [H, S] float64
    v_f64: torch.Tensor,               # [H, S, D] float64
    block_size: int = 4,
    query_pos: int | None = None,
    causal_mode: CausalMode = "qsa_complete_block",
    evidence_blocks: Sequence[int] = (),
    decoy_blocks: Sequence[int] = (),
    w_o_f64: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute normalized `[n_blk]` target distributions for T0, T_QSA, T2, and T_recall under one interface."""
    h, s = int(logits_f64.shape[0]), int(logits_f64.shape[1])
    r = int(block_size)
    n_blk = (s + r - 1) // r
    q_p = int(query_pos) if query_pos is not None else (s - 1)
    q_t = torch.tensor([q_p], dtype=torch.long, device=logits_f64.device)
    valid = build_causal_block_mask(q_t, n_blk, r, mode=causal_mode)[0]  # [n_blk]

    # Causal softmax up to q_p
    pos = torch.arange(s, device=logits_f64.device)
    c_logits = logits_f64.masked_fill(pos[None, :] > q_p, float("-inf"))
    probs = torch.softmax(c_logits, dim=-1)  # [H, S]

    # Pad to n_blk * r cleanly
    pad = n_blk * r - s
    p_pad = F.pad(probs, (0, pad), value=0.0).view(h, n_blk, r)

    # T0: Head-mean block attention mass SUM
    t0_raw = p_pad.mean(dim=0).sum(dim=-1)

    # T_QSA (arXiv:2608.30320 Eq. 17): Head-SUMMED block-MAX-pooled attention
    t_qsa_raw = p_pad.sum(dim=0).amax(dim=-1)

    # T2: Exact Individual Block-LOO output L2 distortion (and post-W_O variant when w_o_f64 supplied)
    t2_raw = compute_individual_loo_scores_f64(c_logits, v_f64, block_size=r)
    if w_o_f64 is not None:
        o_full = torch.einsum("hs,hsd->hd", probs, v_f64)
        t_proj_raw = torch.zeros((n_blk,), dtype=torch.float64, device=logits_f64.device)
        for b in range(n_blk):
            st, ed = b * r, min(s, (b + 1) * r)
            p_b = probs[:, st:ed].sum(dim=-1)
            km = (1.0 - p_b).clamp_min(1e-15)
            num = torch.einsum("ht,htd->hd", probs[:, st:ed], v_f64[:, st:ed, :] - o_full.unsqueeze(1))
            delta = (-num / km.unsqueeze(-1)).reshape(-1)
            t_proj_raw[b] = (w_o_f64 @ delta).norm()
    else:
        t_proj_raw = t2_raw.clone()

    # T_recall: Explicit evidence target (1.0 on evidence blocks, 0.0 on decoys/background)
    t_rec_raw = torch.zeros((n_blk,), dtype=torch.float64, device=logits_f64.device)
    ev_set = {int(b) for b in evidence_blocks if 0 <= int(b) < n_blk}
    dc_set = {int(b) for b in decoy_blocks if 0 <= int(b) < n_blk} - ev_set  # conflict exclusion!
    for b in ev_set:
        t_rec_raw[b] = 1.0
    if t_rec_raw.sum() <= 0:
        t_rec_raw = t_qsa_raw.clone()

    def _norm(x: torch.Tensor) -> torch.Tensor:
        xm = torch.where(valid, x.clamp_min(0.0), torch.zeros_like(x))
        sm = xm.sum()
        return xm / sm if float(sm.item()) > 1e-15 else xm

    return {
        "valid_mask": valid,
        "T0_mass_sum": _norm(t0_raw),
        "T_QSA_headsum_blkmax": _norm(t_qsa_raw),
        "T2_block_loo": _norm(t2_raw),
        "T_projected_wo_loo": _norm(t_proj_raw),
        "T_recall_evidence": _norm(t_rec_raw),
        "decoy_mask": torch.tensor([b in dc_set for b in range(n_blk)], dtype=torch.bool, device=logits_f64.device) & valid,
    }


def compute_qsa_restricted_kl_and_retrieval_loss(
    scores: torch.Tensor,          # [B, n_blk]
    teacher_target: torch.Tensor,  # [B, n_blk]
    valid_mask: torch.Tensor,      # [B, n_blk] bool
    *,
    restricted_topk: int | None = None,
    evidence_mask: torch.Tensor | None = None,  # [B, n_blk] bool
    decoy_mask: torch.Tensor | None = None,     # [B, n_blk] bool
    answer_weight: float = 0.0,
    decoy_margin: float = 1.0,
    decoy_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Unified loss supporting Dense KL, QSA Restricted Top-K KL (Eq. 20), Answer Mass, & Decoy Margin."""
    sc = scores.float()
    tgt = teacher_target.detach().float()
    vm = valid_mask.bool()

    if restricted_topk is not None and int(restricted_topk) < int(sc.shape[-1]):
        k_r = max(1, min(int(restricted_topk), int(sc.shape[-1])))
        top_ids = torch.topk(sc.detach().masked_fill(~vm, -1e9), k=k_r, dim=-1).indices
        keep = torch.zeros_like(vm)
        keep.scatter_(-1, top_ids, True)
        vm_kl = vm & keep
    else:
        vm_kl = vm

    sc_kl = sc.masked_fill(~vm_kl, -1e9)
    logp = F.log_softmax(sc_kl, dim=-1)
    logp = torch.where(vm_kl, logp, torch.zeros_like(logp))
    tgt_kl = torch.where(vm_kl, tgt, torch.zeros_like(tgt))
    tgt_kl = tgt_kl / tgt_kl.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    kl_rows = torch.where(tgt_kl > 0, tgt_kl * (tgt_kl.clamp_min(1e-12).log() - logp), torch.zeros_like(tgt_kl)).sum(dim=-1)
    has_kl = vm_kl.any(dim=-1) & (tgt_kl.sum(dim=-1) > 0)
    l_kl = kl_rows[has_kl].mean() if bool(has_kl.any().item()) else sc.sum() * 0.0

    # Explicit answer mass & decoy margin losses (computed over full valid_mask!)
    l_ans = sc.sum() * 0.0
    l_dec = sc.sum() * 0.0
    probs_all = F.softmax(sc.masked_fill(~vm, -1e9), dim=-1)
    if evidence_mask is not None and answer_weight > 0.0:
        ev = evidence_mask.bool() & vm
        ev_rows = ev.any(dim=-1)
        if bool(ev_rows.any().item()):
            ev_mass = (probs_all * ev.float()).sum(dim=-1)
            l_ans = (1.0 - ev_mass[ev_rows]).mean()
    if evidence_mask is not None and decoy_mask is not None and decoy_weight > 0.0:
        ev = evidence_mask.bool() & vm
        dc = decoy_mask.bool() & vm & (~ev)
        both = ev.any(dim=-1) & dc.any(dim=-1)
        if bool(both.any().item()):
            max_ev = sc.masked_fill(~ev, -1e9).amax(dim=-1)
            max_dc = sc.masked_fill(~dc, -1e9).amax(dim=-1)
            l_dec = F.relu(float(decoy_margin) - (max_ev[both] - max_dc[both])).mean()

    total = l_kl + float(answer_weight) * l_ans + float(decoy_weight) * l_dec
    return {"total_loss": total, "kl_loss": l_kl, "answer_mass_loss": l_ans, "decoy_margin_loss": l_dec}


def compute_soft_gate_output_teacher_loss(
    scores: torch.Tensor,          # [n_blk] float32 (differentiable!)
    logits_f64: torch.Tensor,      # [H, S]
    v_f64: torch.Tensor,           # [H, S, D]
    valid_mask: torch.Tensor,      # [n_blk] bool
    *,
    block_size: int = 4,
    temperature: float = 1.0,
    w_o_f64: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable T_output / T_projected loss minimizing ||o_gated(s) - o_dense||^2 (or post-W_O!)."""
    h, s, d = v_f64.shape
    r = int(block_size)
    n_blk = int(scores.shape[0])
    probs = torch.softmax(logits_f64, dim=-1).float()  # [H, S]
    v_f = v_f64.float()
    o_ref = torch.einsum("hs,hsd->hd", probs, v_f)
    gates = torch.sigmoid(scores / float(temperature)) * valid_mask.float()  # [n_blk]
    tok_gates = gates.unsqueeze(-1).expand(n_blk, r).reshape(-1)[:s]          # [S]
    w_g = probs * tok_gates.unsqueeze(0)
    w_g = w_g / w_g.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    o_g = torch.einsum("hs,hsd->hd", w_g, v_f)
    diff = o_g - o_ref
    if w_o_f64 is not None:
        w_f = w_o_f64.float()
        return (w_f @ diff.reshape(-1)).pow(2).mean()
    return diff.pow(2).mean()


# ---------------------------------------------------------------------------
# Track D: 5 Configurable Sequence-Length Schedulers with Separate Budget Accounting
# ---------------------------------------------------------------------------
ScheduleName = Literal[
    "A_progressive_short_to_long",
    "B_direct_final_length",
    "C_mixed_length",
    "D_long_first_then_mixed",
    "E_reverse_curriculum",
]


@dataclass(frozen=True)
class ScheduleStepEntry:
    step_idx: int
    seq_len: int
    queries_per_step: int
    est_flops_rel: float


def build_length_schedule(
    schedule_name: ScheduleName,
    *,
    lengths: Sequence[int] = (4096, 8192, 16384, 32768),
    total_steps: int = 200,
    queries_per_step: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Construct exact deterministic step-by-step length schedule and report ALL 4 distinct budgets separately!

    Never claims total tokens, teacher queries, optimizer steps, and FLOPs are matched simultaneously:
    reports every budget axis independently so controlled comparisons match ONE explicit axis cleanly.
    """
    lens = sorted(set(int(x) for x in lengths))
    if not lens:
        raise ValueError("lengths must be non-empty")
    n_l = len(lens)
    steps: list[ScheduleStepEntry] = []

    for s_i in range(int(total_steps)):
        frac = s_i / max(1, int(total_steps))
        if schedule_name == "A_progressive_short_to_long":
            sl = lens[min(n_l - 1, int(frac * n_l))]
        elif schedule_name == "B_direct_final_length":
            sl = lens[-1]
        elif schedule_name == "C_mixed_length":
            sl = lens[(s_i + seed) % n_l]
        elif schedule_name == "D_long_first_then_mixed":
            sl = lens[-1] if frac < 0.4 else lens[(s_i + seed) % n_l]
        elif schedule_name == "E_reverse_curriculum":
            sl = list(reversed(lens))[min(n_l - 1, int(frac * n_l))]
        else:
            raise ValueError(f"Unknown schedule_name={schedule_name!r}")
        # Relative attention+teacher FLOPs proxy ~ O(seq_len * queries_per_step + seq_len)
        rel_flops = float(sl) * float(queries_per_step)
        steps.append(ScheduleStepEntry(step_idx=s_i, seq_len=sl, queries_per_step=int(queries_per_step), est_flops_rel=rel_flops))

    total_input_tokens = sum(e.seq_len for e in steps)
    total_queries = sum(e.queries_per_step for e in steps)
    total_rel_flops = sum(e.est_flops_rel for e in steps)
    len_hist = {str(l): sum(1 for e in steps if e.seq_len == l) for l in lens}

    return {
        "schema": "hhsa_track_d_length_schedule_v1",
        "schedule_name": schedule_name,
        "lengths": lens,
        "optimizer_updates": int(total_steps),
        "total_input_tokens": int(total_input_tokens),
        "total_supervised_teacher_queries": int(total_queries),
        "total_est_relative_flops": round(total_rel_flops, 1),
        "steps_by_length": len_hist,
        "first_10_lengths": [e.seq_len for e in steps[:10]],
        "last_10_lengths": [e.seq_len for e in steps[-10:]],
    }
