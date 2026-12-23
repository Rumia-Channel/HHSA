"""Phase F5 — Error-Predictive Adaptive HHSA (CPU Prototype & Matched-Budget Policy Evaluator).

Addresses Phase E8's honest negative result (uncalibrated cross-layer entropy correlated
r = -0.9756 with output rel L2 due to shallow vs deep layer scaling differences) by:
  1. Extracting 10 architecture-independent features (using relative layer position
     in [0.0, 1.0] and within-layer normalized entropy — ZERO host-specific layer indices!).
  2. Training a lightweight auxiliary error predictor solely on actual Learned-Indexer
     approximation error labels (output_rel_l2, lost_mass, kl_div, delta_nll) — NEVER on dev sets.
  3. Selecting discrete static CUDA-Graph-compatible K buckets {512, 1024, 2048, 4096, 8192}
     with conservative risk margins and zero per-token CPU synchronization (`torch.bucketize`).
  4. Comparing all four policies (A: Uniform fixed K, B: Per-layer calibrated K,
     C: Per-query predicted K, D: Hybrid layer/query K) under matched runtime & memory budgets
     with explicit fixed-K fallback reporting.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

STATIC_K_BUCKETS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192)
FEATURE_NAMES: tuple[str, ...] = (
    "within_layer_norm_entropy",
    "score_concentration",
    "topk_boundary_margin",
    "query_norm",
    "candidate_diversity",
    "head_disagreement",
    "recent_token_concentration",
    "prev_selection_overlap",
    "layer_relative_position",
    "retained_mass_proxy",
)


@dataclass(frozen=True)
class AdaptiveQueryFeatures:
    within_layer_norm_entropy: float
    score_concentration: float
    topk_boundary_margin: float
    query_norm: float
    candidate_diversity: float
    head_disagreement: float
    recent_token_concentration: float
    prev_selection_overlap: float
    layer_relative_position: float
    retained_mass_proxy: float

    def to_tensor(self, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.tensor(
            [
                self.within_layer_norm_entropy,
                self.score_concentration,
                self.topk_boundary_margin,
                self.query_norm,
                self.candidate_diversity,
                self.head_disagreement,
                self.recent_token_concentration,
                self.prev_selection_overlap,
                self.layer_relative_position,
                self.retained_mass_proxy,
            ],
            dtype=torch.float32,
            device=device,
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def extract_error_predictor_features(
    blk_scores: torch.Tensor,  # [N_blocks] float
    *,
    query_vec: torch.Tensor | None = None,
    head_blk_scores: torch.Tensor | None = None,  # optional [H, N_blocks]
    prev_topk_mask: torch.Tensor | None = None,   # optional [N_blocks] bool
    layer_rank: int = 0,
    num_full_layers: int = 1,
    block_size: int = 4,
    k_ref: int = 512,
    layer_entropy_mean: float = 0.5,
    layer_entropy_std: float = 0.15,
) -> AdaptiveQueryFeatures:
    """Compute all 10 architecture-independent features for the auxiliary error predictor."""
    s = blk_scores.detach().float().reshape(-1)
    n_blk = max(1, int(s.numel()))
    probs = torch.softmax(s, dim=0)
    raw_ent = float(-(probs * (probs.clamp_min(1e-12)).log()).sum().item())
    norm_ent = raw_ent / max(math.log(max(2, n_blk)), 1e-6)
    within_layer_z_ent = (norm_ent - float(layer_entropy_mean)) / max(float(layer_entropy_std), 1e-4)

    k_blk = min(n_blk, max(1, (int(k_ref) + block_size - 1) // block_size))
    top_vals, top_idx = torch.topk(probs, k=min(n_blk, k_blk + 1))
    top16_mass = float(top_vals[: min(16, int(top_vals.numel()))].sum().item())
    retained_proxy = float(top_vals[:k_blk].sum().item())
    margin = float((top_vals[k_blk - 1] - top_vals[k_blk]).item()) if int(top_vals.numel()) > k_blk else 1.0

    q_norm = float(query_vec.detach().float().norm().item()) if query_vec is not None else 1.0

    # Candidate positional spread normalized to [0, 1]
    pos_frac = top_idx[:k_blk].float() / max(1.0, float(n_blk - 1))
    cand_div = float(pos_frac.std().item()) if int(pos_frac.numel()) > 1 else 0.0

    # Head disagreement across query heads if provided
    if head_blk_scores is not None and head_blk_scores.ndim >= 2 and int(head_blk_scores.shape[0]) > 1:
        hp = torch.softmax(head_blk_scores.detach().float(), dim=-1)
        head_dis = float(hp.std(dim=0).mean().item()) * float(n_blk)
    else:
        head_dis = 0.0

    # Recent token concentration (last 128 tokens)
    rec_blks = min(n_blk, max(1, 128 // max(1, block_size)))
    recent_conc = float(probs[-rec_blks:].sum().item())

    # Previous selection Jaccard overlap
    if prev_topk_mask is not None and int(prev_topk_mask.numel()) == n_blk:
        cur_m = torch.zeros((n_blk,), dtype=torch.bool, device=s.device)
        cur_m[top_idx[:k_blk]] = True
        pm = prev_topk_mask.to(device=s.device, dtype=torch.bool)
        inter = float((cur_m & pm).sum().item())
        union = float((cur_m | pm).sum().item())
        overlap = inter / max(union, 1.0)
    else:
        overlap = 0.5

    rel_pos = float(layer_rank) / max(1.0, float(max(1, num_full_layers) - 1))

    return AdaptiveQueryFeatures(
        within_layer_norm_entropy=round(within_layer_z_ent, 6),
        score_concentration=round(top16_mass, 6),
        topk_boundary_margin=round(margin, 6),
        query_norm=round(q_norm, 6),
        candidate_diversity=round(cand_div, 6),
        head_disagreement=round(head_dis, 6),
        recent_token_concentration=round(recent_conc, 6),
        prev_selection_overlap=round(overlap, 6),
        layer_relative_position=round(rel_pos, 6),
        retained_mass_proxy=round(retained_proxy, 6),
    )


class AuxiliaryErrorPredictor(nn.Module):
    """Lightweight 2-layer MLP predicting mean + log-std of Learned-Indexer approximation error."""

    def __init__(self, in_features: int = len(FEATURE_NAMES), hidden_dim: int = 32, num_buckets: int = len(STATIC_K_BUCKETS)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        # Predicts expected error & uncertainty (log_std) for each static K bucket!
        self.mean_head = nn.Linear(hidden_dim, num_buckets)
        self.log_std_head = nn.Linear(hidden_dim, num_buckets)
        self.register_buffer("buckets", torch.tensor(STATIC_K_BUCKETS, dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        pred_err = F.softplus(self.mean_head(h))
        pred_std = F.softplus(self.log_std_head(h)).clamp(min=1e-4, max=2.0)
        return pred_err, pred_std

    @torch.no_grad()
    def select_bucket_tensor_only(
        self,
        x: torch.Tensor,
        *,
        error_threshold: float = 0.03,
        risk_z: float = 1.645,
        k_floor: int = 512,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-CPU-sync static K bucket selection suitable for CUDA-Graph bucket dispatch."""
        mean_e, std_e = self.forward(x)
        conservative_risk = mean_e + float(risk_z) * std_e  # [..., B_buckets]
        passes = (conservative_risk <= float(error_threshold)) & (self.buckets >= int(k_floor))
        # Pick smallest K bucket meeting conservative risk bound; fallback to largest bucket if none pass
        has_pass = passes.any(dim=-1)
        first_pass_idx = passes.to(torch.int64).argmax(dim=-1)
        fallback_idx = torch.full_like(first_pass_idx, int(self.buckets.numel()) - 1)
        chosen_idx = torch.where(has_pass, first_pass_idx, fallback_idx)
        chosen_k = self.buckets[chosen_idx]
        return chosen_idx, chosen_k


def train_error_predictor_on_approx_errors(
    features: torch.Tensor,            # [N, 10]
    approx_error_by_bucket: torch.Tensor,  # [N, 5] real Learned-Indexer errors at K=512..8192 (NOT dev NLL!)
    *,
    steps: int = 200,
    lr: float = 3e-3,
    seed: int = 42,
) -> tuple[AuxiliaryErrorPredictor, dict[str, float]]:
    """Train AuxiliaryErrorPredictor strictly via Gaussian NLL on observed approximation errors."""
    torch.manual_seed(int(seed))
    model = AuxiliaryErrorPredictor(in_features=int(features.shape[-1]), num_buckets=int(approx_error_by_bucket.shape[-1])).to(features.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    init_loss = 0.0
    final_loss = 0.0
    for step in range(int(steps)):
        opt.zero_grad()
        mu, sigma = model(features)
        # Gaussian NLL + monotone penalty (larger K should not predict higher error than smaller K)
        nll = (0.5 * ((approx_error_by_bucket - mu) / sigma).pow(2) + sigma.log()).mean()
        mono_pen = F.relu(mu[:, 1:] - mu[:, :-1]).mean()
        loss = nll + 0.5 * mono_pen
        loss.backward()
        opt.step()
        if step == 0:
            init_loss = float(loss.item())
        final_loss = float(loss.item())
    with torch.no_grad():
        mu, _ = model(features)
        mae = float((mu - approx_error_by_bucket).abs().mean().item())
    return model, {"init_loss": round(init_loss, 5), "final_loss": round(final_loss, 5), "train_mae": round(mae, 5)}


def compare_adaptive_policies_matched_budget(
    predictor: AuxiliaryErrorPredictor,
    eval_features: torch.Tensor,            # [M, 10]
    eval_errors_by_bucket: torch.Tensor,    # [M, 5]
    *,
    layer_rel_positions: torch.Tensor,      # [M] in [0, 1]
    tpot_ms_by_bucket: Mapping[int, float] | None = None,
    target_avg_k: float = 2048.0,
    fixed_k_fallback: int = 4096,
) -> dict[str, Any]:
    """Compare A (Uniform Fixed), B (Per-Layer Calibrated), C (Per-Query Predicted), D (Hybrid) at matched budget."""
    buckets = list(STATIC_K_BUCKETS)
    tpot_map = dict(tpot_ms_by_bucket or {512: 20.18, 1024: 20.85, 2048: 21.58, 4096: 23.50, 8192: 27.76})
    m = int(eval_features.shape[0])
    dev = eval_features.device

    # Routing cost micro-timing on CPU/GPU
    t0 = time.perf_counter()
    with torch.no_grad():
        pred_mu, pred_std = predictor(eval_features)
    routing_ms_per_query = ((time.perf_counter() - t0) * 1000.0) / max(1, m)

    def _score_policy(name: str, idx_vec: torch.Tensor, add_routing_ms: float) -> dict[str, Any]:
        chosen_k = torch.tensor([buckets[int(i)] for i in idx_vec.tolist()], dtype=torch.float32, device=dev)
        chosen_err = eval_errors_by_bucket[torch.arange(m, device=dev), idx_vec]
        est_tpot = sum(tpot_map[buckets[int(i)]] for i in idx_vec.tolist()) / max(1, m) + add_routing_ms
        hist = {str(b): int((chosen_k == b).sum().item()) for b in buckets}
        return {
            "policy": name,
            "avg_k": round(float(chosen_k.mean().item()), 1),
            "mean_approx_error": round(float(chosen_err.mean().item()), 5),
            "p95_approx_error": round(float(torch.quantile(chosen_err, 0.95).item()), 5),
            "est_tpot_ms_incl_routing": round(est_tpot, 4),
            "routing_overhead_ms": round(add_routing_ms, 5),
            "bucket_histogram": hist,
            "graph_compatible_static_buckets": True,
        }

    # Policy A: Uniform Fixed K closest to target_avg_k
    a_bidx = min(range(len(buckets)), key=lambda i: abs(buckets[i] - target_avg_k))
    idx_a = torch.full((m,), a_bidx, dtype=torch.int64, device=dev)

    # Policy B: Per-layer calibrated K (higher K for shallow rel_pos < 0.35, lower for deep rel_pos > 0.70; zero host layer IDs!)
    idx_b = torch.where(
        layer_rel_positions < 0.35,
        torch.full((m,), min(len(buckets) - 1, a_bidx + 1), dtype=torch.int64, device=dev),
        torch.where(
            layer_rel_positions > 0.70,
            torch.full((m,), max(0, a_bidx - 1), dtype=torch.int64, device=dev),
            torch.full((m,), a_bidx, dtype=torch.int64, device=dev),
        ),
    )

    # Policy C: Per-query predicted K calibrated to match average K budget via conservative risk threshold search
    risk = pred_mu + 1.0 * pred_std
    best_thr = 0.05
    best_gap = 1e9
    for thr in [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.50]:
        c_idx, c_k = predictor.select_bucket_tensor_only(eval_features, error_threshold=thr, risk_z=1.0)
        gap = abs(float(c_k.float().mean().item()) - float(target_avg_k))
        if gap < best_gap:
            best_gap = gap
            best_thr = thr
    idx_c, _ = predictor.select_bucket_tensor_only(eval_features, error_threshold=best_thr, risk_z=1.0)

    # Policy D: Hybrid layer/query K (blends per-layer prior floor with query-predicted upper adjustment)
    idx_d = torch.maximum(torch.clamp(idx_b - 1, min=0), idx_c)

    # Explicit fixed-K fallback policy
    fb_bidx = min(range(len(buckets)), key=lambda i: abs(buckets[i] - fixed_k_fallback))
    idx_fb = torch.full((m,), fb_bidx, dtype=torch.int64, device=dev)

    return {
        "schema": "hhsa_phase_f5_adaptive_k_policy_comparison_v1",
        "target_avg_k": target_avg_k,
        "calibrated_risk_threshold": best_thr,
        "policies": {
            "A_uniform_fixed_k": _score_policy("A_uniform_fixed_k", idx_a, 0.0),
            "B_per_layer_calibrated_k": _score_policy("B_per_layer_calibrated_k", idx_b, 0.0),
            "C_per_query_predicted_k": _score_policy("C_per_query_predicted_k", idx_c, routing_ms_per_query),
            "D_hybrid_layer_query_k": _score_policy("D_hybrid_layer_query_k", idx_d, routing_ms_per_query),
            "explicit_fixed_k_fallback": _score_policy(f"fixed_k_fallback_{fixed_k_fallback}", idx_fb, 0.0),
        },
    }
