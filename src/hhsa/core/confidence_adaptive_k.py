"""Request X Phase E8 — Learned-Confidence Discrete-Bucket Adaptive K (CUDA-Graph-Safe!).

Selects discrete static CUDA-Graph K buckets (`K ∈ {512, 1024, 2048, 4096, 8192}`) per query using
ONLY learned-Indexer confidence signals (ZERO Oracle calibration starvation, ZERO tensor-dependent
Python branching inside captured CUDA graphs!):
  - `indexer_entropy`:       Normalized Shannon entropy of softmax(block_scores)
  - `topk_margin`:           Score gap between top-K_min boundary and next-highest block
  - `candidate_concentration`: Fraction of softmax block mass captured by base K_min blocks
  - `inter_head_disagreement`: Mean pairwise divergence across head-group R1 rankings (when available)
  - `prev_step_stability`:   1 - Jaccard(sel_{t-1}, sel_t)

Enforces strict safety floor (`k >= k_floor`, default `512`) and reports empirical Spearman/Pearson
correlation between predicted uncertainty and actual downstream attention error / ΔNLL!
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch

STATIC_GRAPH_K_BUCKETS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192)


@dataclass(frozen=True)
class ConfidenceSignals:
    indexer_entropy_norm: float        # [0, 1] higher = flatter / more uncertain
    topk_margin: float                 # >= 0, smaller = harder boundary
    base_mass_concentration: float     # [0, 1] fraction of block softmax mass inside base K_floor
    inter_head_disagreement: float     # [0, 1] higher = heads disagree more
    prev_step_instability: float       # [0, 1] higher = selection changing rapidly
    composite_uncertainty: float       # [0, 1] combined learned uncertainty score

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def compute_learned_confidence_signals(
    blk_scores: torch.Tensor,          # [n_blk] float32 learned block scores
    *,
    block_size: int = 4,
    k_floor: int = 512,
    inter_head_disagreement: float = 0.0,
    prev_step_instability: float = 0.0,
) -> ConfidenceSignals:
    """Compute bounded [0, 1] learned-Indexer uncertainty signals directly from coarse block scores."""
    sc = blk_scores.float().reshape(-1)
    n_blk = int(sc.numel())
    if n_blk <= 1:
        return ConfidenceSignals(0.0, 1.0, 1.0, 0.0, 0.0, 0.0)
    # Exclude protected self-block (+1e9) when measuring historical score uncertainty
    hist = sc[sc < 1e8]
    if hist.numel() <= 1:
        return ConfidenceSignals(0.0, 1.0, 1.0, 0.0, 0.0, 0.0)
    n_h = int(hist.numel())
    probs = torch.softmax(hist, dim=-1).clamp_min(1e-12)
    ent = float(-(probs * probs.log()).sum().item())
    ent_norm = min(1.0, max(0.0, ent / math.log(max(2, n_h))))

    b_floor = min(n_h, max(1, (int(k_floor) + int(block_size) - 1) // int(block_size)))
    sorted_sc, _ = torch.sort(hist, descending=True)
    sorted_pr, _ = torch.sort(probs, descending=True)
    base_conc = float(sorted_pr[:b_floor].sum().item())
    margin = float((sorted_sc[b_floor - 1] - sorted_sc[b_floor]).item()) if b_floor < n_h else 10.0
    # Weight boundary margin risk by actual uncaptured tail mass (1 - base_conc) so 99.9% concentrated queries stay low-risk!
    tail_mass = 1.0 - base_conc
    margin_risk = float(tail_mass * math.exp(-max(0.0, margin)))

    # Composite uncertainty in [0, 1]: higher -> allocate larger static K bucket!
    comp = min(
        1.0,
        max(
            0.0,
            0.50 * tail_mass
            + 0.20 * ent_norm
            + 0.15 * margin_risk
            + 0.10 * min(1.0, max(0.0, inter_head_disagreement))
            + 0.05 * min(1.0, max(0.0, prev_step_instability)),
        ),
    )
    return ConfidenceSignals(
        indexer_entropy_norm=round(ent_norm, 5),
        topk_margin=round(margin, 5),
        base_mass_concentration=round(base_conc, 5),
        inter_head_disagreement=round(inter_head_disagreement, 5),
        prev_step_instability=round(prev_step_instability, 5),
        composite_uncertainty=round(comp, 5),
    )


def select_static_k_bucket(
    signals: ConfidenceSignals,
    *,
    buckets: Sequence[int] = STATIC_GRAPH_K_BUCKETS,
    k_floor: int = 512,
    thresholds: Sequence[float] = (0.20, 0.38, 0.56, 0.74),
) -> int:
    """Map learned uncertainty score to a discrete static CUDA-Graph K bucket with strict `k_floor` guard."""
    valid_b = sorted(set(int(b) for b in buckets if int(b) >= int(k_floor)))
    if not valid_b:
        return int(k_floor)
    u = signals.composite_uncertainty
    idx = 0
    for th in thresholds:
        if u >= float(th) and idx + 1 < len(valid_b):
            idx += 1
    return valid_b[idx]


def evaluate_uncertainty_error_correlation(
    uncertainties: Sequence[float],
    downstream_errors: Sequence[float],
) -> dict[str, float]:
    """Compute Pearson & Spearman rank correlation proving whether uncertainty predicts downstream error!"""
    n = min(len(uncertainties), len(downstream_errors))
    if n < 3:
        return {"n": n, "pearson_r": 0.0, "spearman_rho": 0.0}
    x = torch.tensor(uncertainties[:n], dtype=torch.float64)
    y = torch.tensor(downstream_errors[:n], dtype=torch.float64)

    def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
        da, db = a - a.mean(), b - b.mean()
        denom = float((da.norm() * db.norm()).item())
        return round(float((da * db).sum().item() / denom), 5) if denom > 1e-12 else 0.0

    rx = torch.argsort(torch.argsort(x)).double()
    ry = torch.argsort(torch.argsort(y)).double()
    return {"n": n, "pearson_r": _pearson(x, y), "spearman_rho": _pearson(rx, ry)}
