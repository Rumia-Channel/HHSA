"""Priority 3 & External Review 2.2 — Model-Agnostic Universal Calibration Core (Strict Provenance & Cliff Guard).

Automatically determines ALL deployment decisions for ANY discovered ArchitectureProfile:
  1. Layer-wise K_l
  2. Leader-wise C_l (exact C_l >= max_{f in group(l)} K_f)
  3. Leader/Follower topology (independent vs shared selection based on cross-layer Jaccard & global layer count)
  4. Protected layers (discovered purely from measured sensitivity — NEVER hardcoded to L11 or L31!)
  5. Temporal reuse eligible layers + refresh policy (discovered purely from temporal stability — NEVER hardcoded to L3!)
  6. Per-layer KV precision policy (respecting per-layer attention_k_eq_v + D==512 Shared-Projection vs dual KIVI!)

External Review 2.2 Guarantees:
  - `strict_measured_only=True` (DEFAULT for official calibration): NEVER uses nearest-key fallback!
    Unmeasured K candidates are strictly excluded (or rejected with ValueError if required/missing),
    and every selected (layer, K) & (leader, C) carries explicit `"measured"` provenance!
  - Exploratory mode (`strict_measured_only=False`): allows bracketing linear interpolation ONLY when
    NOT crossing a detected discrete quality cliff (`cliff_ratio_threshold` / `cliff_abs_jump_threshold`),
    explicitly stamping provenance `"estimated_linear_interp"` or `"rejected_unmeasured_cliff"`!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class LayerCalibrationEvidence:
    """Measured calibration signals for one full-attention layer (strictly from train/internal corpus)."""

    layer_idx: int
    gradient_weight: float                  # w_l = ||grad_{o_l} L||_2 * ||o_l||_2
    output_error_by_k: Mapping[int, float]  # {K_tokens: measured output_rel_l2}
    cliff_margin_drop: float = 0.0          # optional synthetic delayed-copy cliff probe delta_m_l
    temporal_stability_rate: float = 0.0    # observed selection reuse rate at reference drift delta
    sharp_needle_value_sensitivity: float = 0.0  # optional V4 sharp-value sensitivity signal
    k_eq_v_shared_proj: bool | None = None  # per-layer projection sharing (overrides model-wide fallback!)
    head_dim: int | None = None             # per-layer head_dim (shared_proj_int8/4 requires D==512)
    measured_kc_pairs: Sequence[tuple[int, int]] | None = None  # optional explicit measured (K, C) pairs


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
    candidate_provenance: dict[int, dict[int, dict[str, Any]]] = field(default_factory=dict)
    selected_kc_provenance: dict[int, dict[str, Any]] = field(default_factory=dict)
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


def _detect_cliff_intervals(
    measured_curve: Mapping[int, float],
    *,
    cliff_abs_jump_threshold: float = 0.05,
    cliff_ratio_threshold: float = 2.0,
) -> list[tuple[int, int]]:
    """Identify adjacent measured intervals (k_lo, k_hi) exhibiting a discrete quality cliff."""
    ks = sorted(int(k) for k in measured_curve.keys())
    cliffs: list[tuple[int, int]] = []
    for k_lo, k_hi in zip(ks, ks[1:]):
        e_lo = float(measured_curve[k_lo])
        e_hi = float(measured_curve[k_hi])
        jump = e_lo - e_hi
        ratio = e_lo / max(1e-6, e_hi)
        if jump >= cliff_abs_jump_threshold and ratio >= cliff_ratio_threshold:
            cliffs.append((k_lo, k_hi))
    return cliffs


def _resolve_layer_curve(
    layer_idx: int,
    raw_curve: Mapping[int, float],
    grid: list[int],
    *,
    strict_measured_only: bool,
    reject_missing_in_strict: bool,
    cliff_abs_jump_threshold: float,
    cliff_ratio_threshold: float,
) -> tuple[dict[int, float], dict[int, dict[str, Any]], list[tuple[int, int]]]:
    """Resolve admissible candidate K errors & provenance with ZERO silent nearest-key fallback."""
    measured = {int(k): float(v) for k, v in raw_curve.items() if int(k) > 0}
    if not measured:
        raise ValueError(f"Layer {layer_idx} has empty output_error_by_k; cannot calibrate without measurements")

    cliffs = _detect_cliff_intervals(
        measured,
        cliff_abs_jump_threshold=cliff_abs_jump_threshold,
        cliff_ratio_threshold=cliff_ratio_threshold,
    )
    measured_ks = sorted(measured.keys())

    resolved: dict[int, float] = {}
    provenance: dict[int, dict[str, Any]] = {}

    for k in grid:
        if k in measured:
            resolved[k] = measured[k]
            is_cliff_edge = any(k in pair for pair in cliffs)
            provenance[k] = {
                "error": round(measured[k], 6),
                "provenance": "measured",
                "admissible": True,
                "is_cliff_boundary": is_cliff_edge,
            }
            continue

        # Candidate k was NOT directly measured!
        if strict_measured_only:
            if reject_missing_in_strict:
                raise ValueError(
                    f"Strict calibration rejected unmeasured candidate K={k} on layer {layer_idx} "
                    f"(measured keys={measured_ks})"
                )
            provenance[k] = {
                "error": None,
                "provenance": "excluded_unmeasured_strict",
                "admissible": False,
                "is_cliff_boundary": False,
            }
            continue

        # Exploratory mode (strict_measured_only=False): ONLY allow strict interior linear interpolation
        # when NOT spanning a detected discrete quality cliff (NEVER extrapolate or silently copy nearest key!).
        lo_ks = [mk for mk in measured_ks if mk < k]
        hi_ks = [mk for mk in measured_ks if mk > k]
        if not lo_ks or not hi_ks:
            provenance[k] = {
                "error": None,
                "provenance": "rejected_out_of_measured_range",
                "admissible": False,
                "is_cliff_boundary": False,
            }
            continue

        k_lo, k_hi = lo_ks[-1], hi_ks[0]
        if (k_lo, k_hi) in cliffs:
            provenance[k] = {
                "error": None,
                "provenance": "rejected_unmeasured_cliff",
                "admissible": False,
                "is_cliff_boundary": True,
                "bracketing_measured": [k_lo, k_hi],
            }
            continue

        alpha = float(k - k_lo) / float(k_hi - k_lo)
        est_err = (1.0 - alpha) * measured[k_lo] + alpha * measured[k_hi]
        resolved[k] = est_err
        provenance[k] = {
            "error": round(est_err, 6),
            "provenance": "estimated_linear_interp",
            "admissible": True,
            "is_cliff_boundary": False,
            "bracketing_measured": [k_lo, k_hi],
        }

    if not resolved:
        raise ValueError(
            f"Layer {layer_idx} has zero admissible candidates in grid={grid} "
            f"(strict_measured_only={strict_measured_only}, measured={measured_ks})"
        )
    return resolved, provenance, cliffs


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
    strict_measured_only: bool = True,
    reject_missing_in_strict: bool = False,
    cliff_abs_jump_threshold: float = 0.05,
    cliff_ratio_threshold: float = 2.0,
) -> UniversalCalibratedPolicy:
    """Derive complete model-agnostic HHSA policy from measured per-layer evidence.

    Invariants enforced automatically:
      - Zero hardcoded layer indices (permutation-invariant under distinct scores; ties break by layer order).
      - `strict_measured_only=True` (default): excludes unmeasured candidates (or raises if `reject_missing_in_strict=True`);
        NEVER uses silent nearest-key fallback!
      - Discrete quality cliff guard: detects steep cliffs `(k_lo, k_hi)` and prevents unsafe interpolation across them;
        also prioritizes upgrading cliff-exposed layers above their cliff boundary!
      - Strictly feasible K grid (`sum(k_per_layer) <= total_k_budget`).
      - Tight C allocation (`c_per_leader[l] == max K in leader l's group`), verified against measured_kc_pairs if provided.
    """
    if not evidence:
        raise ValueError("evidence must be non-empty")
    grid = sorted(set(int(k) for k in candidate_k_grid if int(k) > 0))
    if not grid:
        raise ValueError("candidate_k_grid must contain at least one positive budget")

    ev_by_l = {int(e.layer_idx): e for e in evidence}
    layers = tuple(sorted(ev_by_l.keys()))
    n_l = len(layers)

    resolved_curves: dict[int, dict[int, float]] = {}
    cand_prov: dict[int, dict[int, dict[str, Any]]] = {}
    cliffs_by_layer: dict[int, list[tuple[int, int]]] = {}
    admissible_ks_by_layer: dict[int, list[int]] = {}

    for l in layers:
        res_c, prov_c, cliffs_c = _resolve_layer_curve(
            l,
            ev_by_l[l].output_error_by_k,
            grid,
            strict_measured_only=strict_measured_only,
            reject_missing_in_strict=reject_missing_in_strict,
            cliff_abs_jump_threshold=cliff_abs_jump_threshold,
            cliff_ratio_threshold=cliff_ratio_threshold,
        )
        resolved_curves[l] = res_c
        cand_prov[l] = prov_c
        cliffs_by_layer[l] = cliffs_c
        admissible_ks_by_layer[l] = sorted(res_c.keys())

    # Initial feasible baseline = smallest admissible K per layer
    k_cur = {l: admissible_ks_by_layer[l][0] for l in layers}
    min_sum = sum(k_cur.values())
    if min_sum > int(total_k_budget):
        raise ValueError(
            f"Minimum admissible budget sum ({min_sum}) exceeds total_k_budget={total_k_budget}"
        )
    rem_budget = int(total_k_budget) - min_sum

    # 1. Normalized combined sensitivity per layer (gradient * measured error drop + cliff probe + discrete cliff bonus)
    grad_norm = _normalize_map({l: max(0.0, float(ev_by_l[l].gradient_weight)) for l in layers})
    cliff_norm = _normalize_map({l: max(0.0, float(ev_by_l[l].cliff_margin_drop)) for l in layers})

    raw_span_sens: dict[int, float] = {}
    for l in layers:
        adm = admissible_ks_by_layer[l]
        e_span = max(0.0, resolved_curves[l][adm[0]] - resolved_curves[l][adm[-1]])
        raw_span_sens[l] = (1.0 - float(cliff_weight)) * grad_norm[l] * e_span + float(cliff_weight) * cliff_norm[l]
    sens_norm = _normalize_map(raw_span_sens)

    while rem_budget > 0:
        best_gain_per_tok = -1.0
        best_move: tuple[int, int, int] | None = None
        for l in layers:
            cur_k = k_cur[l]
            next_ks = [k for k in admissible_ks_by_layer[l] if k > cur_k and (k - cur_k) <= rem_budget]
            if not next_ks:
                continue
            nxt_k = next_ks[0]
            dk = nxt_k - cur_k
            de = max(0.0, resolved_curves[l][cur_k] - resolved_curves[l][nxt_k])
            # Discrete cliff guard bonus: explicitly prioritize crossing detected (cur_k, nxt_k) quality cliffs!
            crosses_cliff = any(lo >= cur_k and hi <= nxt_k for lo, hi in cliffs_by_layer[l])
            cliff_jump_bonus = 0.50 * de if crosses_cliff else 0.0
            cliff_probe_bonus = float(cliff_weight) * cliff_norm[l] * (0.25 if cur_k == admissible_ks_by_layer[l][0] else 0.05)
            gain = (1.0 - float(cliff_weight)) * max(1e-6, grad_norm[l]) * de + cliff_probe_bonus + cliff_jump_bonus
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

    # 4. Tight Leader-Wise C (exact C_l = max K in leader l's group) + (K, C) Provenance Check
    c_per_leader: dict[int, int] = {}
    for lead in leaders:
        group_ks = [k_cur[lead]] + [k_cur[f] for f, ld in f2l.items() if ld == lead]
        c_per_leader[lead] = max(group_ks)

    selected_kc_prov: dict[int, dict[str, Any]] = {}
    all_selected_k_measured = True
    all_selected_kc_measured = True
    for l in layers:
        eff_c = c_per_leader[f2l[l]] if l in f2l else c_per_leader[l]
        k_prov = cand_prov[l][k_cur[l]]["provenance"]
        if k_prov != "measured":
            all_selected_k_measured = False
        kc_pairs = ev_by_l[l].measured_kc_pairs
        if kc_pairs is not None:
            kc_is_meas = (int(k_cur[l]), int(eff_c)) in {(int(a), int(b)) for a, b in kc_pairs}
            kc_prov_str = "measured_kc_pair" if kc_is_meas else "unmeasured_kc_pair"
            if not kc_is_meas:
                all_selected_kc_measured = False
                if strict_measured_only and reject_missing_in_strict:
                    raise ValueError(
                        f"Strict calibration rejected unmeasured (K={k_cur[l]}, C={eff_c}) pair on layer {l}"
                    )
        else:
            # Independent K==C or tight C==max_K derived directly from measured K
            kc_prov_str = "measured_k_with_tight_c" if k_prov == "measured" else f"estimated_k_with_tight_c({k_prov})"
            if k_prov != "measured":
                all_selected_kc_measured = False
        selected_kc_prov[l] = {
            "selected_k": int(k_cur[l]),
            "effective_c": int(eff_c),
            "k_provenance": k_prov,
            "kc_provenance": kc_prov_str,
            "cliffs_detected": [list(p) for p in cliffs_by_layer[l]],
        }

    # 5. Automatic Temporal Stability Reuse Discovery (strictly data-driven, NEVER hardcoded L3!)
    eligible_temporal: list[int] = []
    refresh_policy: dict[int, dict[str, Any]] = {}
    for l in leaders:
        stab = float(ev_by_l[l].temporal_stability_rate)
        if stab >= float(min_temporal_stability):
            eligible_temporal.append(l)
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

    # 6. Per-Layer KV Precision Policy (respects per-layer attention_k_eq_v + D==512 vs dual KIVI!)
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
        candidate_provenance=cand_prov,
        selected_kc_provenance=selected_kc_prov,
        metadata={
            "model_agnostic": True,
            "hardcoded_layer_ids": False,
            "strict_measured_only": bool(strict_measured_only),
            "all_selected_k_measured": bool(all_selected_k_measured),
            "all_selected_kc_measured": bool(all_selected_kc_measured),
            "nearest_key_fallback_disabled": True,
            "cliff_guarded_layers": [l for l in layers if cliffs_by_layer[l]],
            "attention_k_eq_v": bool(attention_k_eq_v),
            "min_share_jaccard": float(min_share_jaccard),
            "min_temporal_stability": float(min_temporal_stability),
        },
    )
