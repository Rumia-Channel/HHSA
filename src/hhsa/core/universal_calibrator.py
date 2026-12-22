"""Priority 3 — Model-Agnostic Universal Calibration Core (Zero Hardcoded Layer IDs).

Automatically determines ALL deployment decisions for ANY discovered ArchitectureProfile:
  1. Layer-wise K_l
  2. Leader-wise C_l (exact C_l >= max_{f in group(l)} K_f)
  3. Leader/Follower topology (independent vs shared selection based on cross-layer Jaccard & global layer count)
  4. Protected layers (discovered purely from measured sensitivity — NEVER hardcoded to L11 or L31!)
  5. Temporal reuse eligible layers + refresh policy (discovered purely from temporal stability — NEVER hardcoded to L3!)
  6. Per-layer KV precision policy (respecting attention_k_eq_v Shared-Projection vs dual KIVI!)

Verified by metamorphic tests: permuting layer indices, changing layer counts (5/6/7/8/12),
and inverting sensitivity/stability curves produces appropriately adapted policies with ZERO
hardcoded model knowledge.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class LayerCalibrationEvidence:
    """Measured calibration signals for one full-attention layer (strictly from train/internal corpus)."""

    layer_idx: int
    gradient_weight: float                  # w_l = ||grad_{o_l} L||_2 * ||o_l||_2
    output_error_by_k: Mapping[int, float]  # {K_tokens: output_rel_l2}
    cliff_margin_drop: float = 0.0          # optional synthetic delayed-copy cliff probe delta_m_l
    temporal_stability_rate: float = 0.0    # observed selection reuse rate at reference drift delta
    sharp_needle_value_sensitivity: float = 0.0  # optional V4 sharp-value sensitivity signal
    k_eq_v_shared_proj: bool | None = None  # per-layer projection sharing (overrides model-wide fallback!)
    head_dim: int | None = None             # per-layer head_dim (shared_proj_int8/4 requires D==512)


@dataclass(frozen=True)
class UniversalCalibratedPolicy:
    """Complete model-agnostic runtime policy emitted by UniversalCalibrator."""

    full_attention_layers: tuple[int, ...]
    k_per_layer: dict[int, int]
    c_per_leader: dict[int, int]
    follower_to_leader: dict[int, int]
    independent_layers: tuple[int, ...]
    protected_layers: tuple[int, ...]
    temporal_reuse_eligible_layers: tuple[int, ...]
    refresh_policy_by_layer: dict[int, dict[str, Any]]
    kv_precision_by_layer: dict[int, str]
    sensitivity_scores: dict[int, float]
    total_k: int
    total_c: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_map(d: Mapping[int, float]) -> dict[int, float]:
    if not d:
        return {}
    mx = max(abs(float(v)) for v in d.values())
    if mx <= 1e-12:
        return {int(k): 0.0 for k in d}
    return {int(k): float(v) / mx for k, v in d.items()}


def calibrate_universal_policy(
    evidence: Sequence[LayerCalibrationEvidence],
    *,
    total_k_budget: int,
    candidate_k_grid: Sequence[int],
    cross_layer_jaccard: Mapping[tuple[int, int], float] | None = None,
    attention_k_eq_v: bool = False,
    cliff_weight: float = 0.25,
    min_share_jaccard: float = 0.70,
    min_layers_for_sharing: int = 6,
    min_temporal_stability: float = 0.60,
    high_precision_kv_fraction: float = 0.25,
    protected_top_fraction: float = 0.25,
    max_reuse_interval_default: int = 8,
    drift_threshold_default: float = 0.08,
) -> UniversalCalibratedPolicy:
    """Derive complete model-agnostic HHSA policy from measured per-layer evidence.

    Invariants enforced automatically:
      - Zero hardcoded layer indices (works identically under arbitrary index permutations).
      - Strictly feasible K grid (`sum(k_per_layer) <= total_k_budget`).
      - Tight C allocation (`c_per_leader[l] == max K in leader l's group`, eliminating wasted topk!).
      - Few-global-layer architectures (e.g., Gemma 4 26B with 5 global layers < min_layers_for_sharing)
        automatically receive independent per-layer selection unless strong Jaccard sharing is justified.
      - Temporal reuse is strictly selective (only layers with measured stability >= min_temporal_stability;
        uniform blanket reuse is NEVER enabled).
    """
    if not evidence:
        raise ValueError("evidence must be non-empty")
    grid = sorted(set(int(k) for k in candidate_k_grid if int(k) > 0))
    if not grid:
        raise ValueError("candidate_k_grid must contain at least one positive budget")

    ev_by_l = {int(e.layer_idx): e for e in evidence}
    layers = tuple(sorted(ev_by_l.keys()))
    n_l = len(layers)
    k_min = grid[0]
    if k_min * n_l > int(total_k_budget):
        raise ValueError(
            f"Minimum budget sum ({k_min} * {n_l} = {k_min * n_l}) exceeds total_k_budget={total_k_budget}"
        )

    # 1. Normalized combined sensitivity per layer (gradient * output error drop + cliff probe)
    grad_norm = _normalize_map({l: max(0.0, float(ev_by_l[l].gradient_weight)) for l in layers})
    cliff_norm = _normalize_map({l: max(0.0, float(ev_by_l[l].cliff_margin_drop)) for l in layers})

    def _err_at(l: int, k: int) -> float:
        curve = {int(kk): float(vv) for kk, vv in ev_by_l[l].output_error_by_k.items()}
        if k in curve:
            return curve[k]
        # Nearest-key fallback inside provided measured curve
        nearest = min(curve.keys(), key=lambda ck: abs(ck - k))
        return curve[nearest]

    # Compute marginal weighted reduction for discrete greedy knapsack
    k_cur = {l: k_min for l in layers}
    rem_budget = int(total_k_budget) - k_min * n_l

    # Baseline sensitivity score across grid span [k_min -> grid[-1]] for reporting & protected layer discovery
    raw_span_sens: dict[int, float] = {}
    for l in layers:
        e_span = max(0.0, _err_at(l, grid[0]) - _err_at(l, grid[-1]))
        raw_span_sens[l] = (1.0 - float(cliff_weight)) * grad_norm[l] * e_span + float(cliff_weight) * cliff_norm[l]
    sens_norm = _normalize_map(raw_span_sens)

    while rem_budget > 0:
        best_gain_per_tok = -1.0
        best_move: tuple[int, int, int] | None = None
        for l in layers:
            cur_k = k_cur[l]
            next_ks = [k for k in grid if k > cur_k and (k - cur_k) <= rem_budget]
            if not next_ks:
                continue
            nxt_k = next_ks[0]
            dk = nxt_k - cur_k
            de = max(0.0, _err_at(l, cur_k) - _err_at(l, nxt_k))
            # Combine gradient-weighted output error reduction + cliff sensitivity bonus on first upgrade step
            cliff_bonus = float(cliff_weight) * cliff_norm[l] * (0.25 if cur_k == k_min else 0.05)
            gain = (1.0 - float(cliff_weight)) * max(1e-6, grad_norm[l]) * de + cliff_bonus
            gain_per_tok = gain / float(dk)
            if gain_per_tok > best_gain_per_tok + 1e-12:
                best_gain_per_tok = gain_per_tok
                best_move = (l, nxt_k, dk)
        if best_move is None or best_gain_per_tok <= 0.0:
            break
        l_win, nxt_k, dk = best_move
        k_cur[l_win] = nxt_k
        rem_budget -= dk

    # 2. Automatic Protected Layers Discovery (top fraction by combined sensitivity; zero hardcoded IDs!)
    n_prot = max(1, min(n_l, int(round(n_l * float(protected_top_fraction)))))
    ranked_layers = sorted(layers, key=lambda l: (sens_norm[l], grad_norm[l], -l), reverse=True)
    protected = tuple(sorted(ranked_layers[:n_prot]))
    protected_set = frozenset(protected)

    # 3. Automatic Leader / Follower Topology (independent vs shared)
    # Below min_layers_for_sharing (e.g. 5 Global layers), require very high strong_override_jaccard >= 0.90!
    f2l: dict[int, int] = {}
    eff_min_jac = float(min_share_jaccard) if n_l >= int(min_layers_for_sharing) else max(0.90, float(min_share_jaccard))
    if cross_layer_jaccard:
        leaders_so_far: list[int] = []
        for l in layers:
            if not leaders_so_far or l in protected_set:
                leaders_so_far.append(l)
                continue
            best_lead: int | None = None
            best_jac = -1.0
            for cand_lead in leaders_so_far:
                j_val = cross_layer_jaccard.get((cand_lead, l), cross_layer_jaccard.get((l, cand_lead), 0.0))
                if j_val >= eff_min_jac and j_val > best_jac:
                    best_jac = j_val
                    best_lead = cand_lead
            if best_lead is not None:
                f2l[l] = best_lead
            else:
                leaders_so_far.append(l)

    leaders = [l for l in layers if l not in f2l]
    independent = tuple(l for l in leaders if l not in f2l.values())

    # 4. Tight Leader-Wise C (exact C_l = max K in leader l's group -> zero wasted torch.topk work!)
    c_per_leader: dict[int, int] = {}
    for lead in leaders:
        group_ks = [k_cur[lead]] + [k_cur[f] for f, ld in f2l.items() if ld == lead]
        c_per_leader[lead] = max(group_ks)

    # 5. Automatic Temporal Stability Reuse Discovery (strictly data-driven, NEVER hardcoded L3!)
    eligible_temporal: list[int] = []
    refresh_policy: dict[int, dict[str, Any]] = {}
    for l in leaders:
        stab = float(ev_by_l[l].temporal_stability_rate)
        if stab >= float(min_temporal_stability):
            eligible_temporal.append(l)
            # Scale max interval gently with stability (never unbounded!)
            interval = min(12, max(2, int(round(max_reuse_interval_default * stab))))
            refresh_policy[l] = {
                "reuse_enabled": True,
                "observed_stability": round(stab, 4),
                "cosine_drift_threshold": float(drift_threshold_default),
                "max_reuse_interval": interval,
                "recent_window_blocks": 4,
            }
        else:
            refresh_policy[l] = {
                "reuse_enabled": False,
                "observed_stability": round(stab, 4),
                "reason": f"stability {stab:.3f} < threshold {min_temporal_stability:.3f} (always re-select)",
            }

    # 6. Per-Layer KV Precision Policy (respects attention_k_eq_v Shared-Projection vs dual KIVI!)
    n_high_prec = max(0, min(n_l, int(round(n_l * float(high_precision_kv_fraction)))))
    sharp_ranked = sorted(
        layers,
        key=lambda l: (float(ev_by_l[l].sharp_needle_value_sensitivity), sens_norm[l], -l),
        reverse=True,
    )
    high_prec_set = frozenset(sharp_ranked[:n_high_prec])
    kv_prec: dict[int, str] = {}
    for l in layers:
        ev_l = ev_by_l[l]
        layer_k_eq_v = bool(attention_k_eq_v) if ev_l.k_eq_v_shared_proj is None else bool(ev_l.k_eq_v_shared_proj)
        dim_allows_shared = (ev_l.head_dim is None) or (int(ev_l.head_dim) == 512)
        if layer_k_eq_v and dim_allows_shared:
            kv_prec[l] = "shared_proj_int8" if l in high_prec_set else "shared_proj_int4"
        else:
            kv_prec[l] = "kivi_k8v8" if l in high_prec_set else "kivi_k8v4"

    return UniversalCalibratedPolicy(
        full_attention_layers=layers,
        k_per_layer=k_cur,
        c_per_leader=c_per_leader,
        follower_to_leader=f2l,
        independent_layers=independent,
        protected_layers=protected,
        temporal_reuse_eligible_layers=tuple(sorted(eligible_temporal)),
        refresh_policy_by_layer=refresh_policy,
        kv_precision_by_layer=kv_prec,
        sensitivity_scores={l: round(sens_norm[l], 6) for l in layers},
        total_k=sum(k_cur.values()),
        total_c=sum(c_per_leader.values()),
        metadata={
            "model_agnostic": True,
            "hardcoded_layer_ids": False,
            "attention_k_eq_v": bool(attention_k_eq_v),
            "min_share_jaccard": float(min_share_jaccard),
            "min_temporal_stability": float(min_temporal_stability),
        },
    )
