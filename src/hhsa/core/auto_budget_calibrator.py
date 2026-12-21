"""Model-agnostic discrete layer-wise K/C budget calibration.

The optimizer is deliberately independent of model classes, checkpoint formats, layer
counts, layer names, and any model-specific preferred layer indices.  Callers provide
measured per-layer curves (or an already measured proxy for a candidate signal), the
actual discovered layer identifiers, and a total budget.  All layer identifiers are
opaque integers read from the input; no layer indices are embedded in this module.

Primary objective: minimize mean per-layer **attention output relative L2 error**
(``output_rel_l2``), not training loss alone, attention mass, attention entropy, or a
uniform-K baseline.  ``attention_output_relative_l2`` and ``relative_l2`` are accepted
aliases for the primary signal.

Optional candidate signals supported for comparison / alternative ordering:

* ``attention_mass_recall`` (``amr`` / ``mass_recall``)
* ``attention_entropy`` (``entropy``)
* ``kl_divergence`` (``kl``)
* ``value_aware_output_error`` (``value_aware``)
* ``leader_follower_drop`` (``leader_follower_sharing`` / ``pool_drop``)
* ``cross_layer_propagation`` (``cross_layer_error_propagation`` /
  ``cross_layer_coupled_nll`` / ``cross_layer``)
* ``marginal_quality_per_k``
* ``marginal_quality_per_latency``

K allocation uses discrete per-layer marginal-gain greedy optimization.  At each step,
the upgrade with the largest eligible marginal gain per signal is chosen among moves
that fit the total K budget (and, if supplied, a hard total measured-latency budget).
C choices for leaders can independently be optimized from measured C curves under an
optional C budget.  Without C curves, C is conservatively raised to satisfy leader /
follower sharing and K requirements.  This module neither reads nor writes datasets;
callers must measure curves only from ``train_corpus_v2`` (never dev/sealed test).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite

TRAIN_CORPUS_V2 = "train_corpus_v2"

OUTPUT_REL_L2 = "output_rel_l2"
ATTENTION_MASS_RECALL = "attention_mass_recall"
ATTENTION_ENTROPY = "attention_entropy"
KL_DIVERGENCE = "kl_divergence"
VALUE_AWARE_OUTPUT_ERROR = "value_aware_output_error"
LEADER_FOLLOWER_DROP = "leader_follower_drop"
CROSS_LAYER_PROPAGATION = "cross_layer_propagation"
MARGINAL_QUALITY_PER_K = "marginal_quality_per_k"
MARGINAL_QUALITY_PER_LATENCY = "marginal_quality_per_latency"

CANDIDATE_SIGNALS: tuple[str, ...] = (
    OUTPUT_REL_L2,
    ATTENTION_MASS_RECALL,
    ATTENTION_ENTROPY,
    KL_DIVERGENCE,
    VALUE_AWARE_OUTPUT_ERROR,
    LEADER_FOLLOWER_DROP,
    CROSS_LAYER_PROPAGATION,
    MARGINAL_QUALITY_PER_K,
    MARGINAL_QUALITY_PER_LATENCY,
)

_SIGNAL_ALIASES = {
    "attention_output_relative_l2": OUTPUT_REL_L2,
    "attention_output_relative_l2_error": OUTPUT_REL_L2,
    "output_relative_l2": OUTPUT_REL_L2,
    "rel_l2": OUTPUT_REL_L2,
    "relative_l2": OUTPUT_REL_L2,
    "amr": ATTENTION_MASS_RECALL,
    "mass_recall": ATTENTION_MASS_RECALL,
    "attention_mass": ATTENTION_MASS_RECALL,
    "entropy": ATTENTION_ENTROPY,
    "kl": KL_DIVERGENCE,
    "kl_div": KL_DIVERGENCE,
    "value_aware": VALUE_AWARE_OUTPUT_ERROR,
    "value_aware_output_distill": VALUE_AWARE_OUTPUT_ERROR,
    "pool_drop": LEADER_FOLLOWER_DROP,
    "leader_follower": LEADER_FOLLOWER_DROP,
    "leader_follower_sharing": LEADER_FOLLOWER_DROP,
    "leader_follower_sharing_candidate_drop": LEADER_FOLLOWER_DROP,
    "candidate_drop": LEADER_FOLLOWER_DROP,
    "cross_layer": CROSS_LAYER_PROPAGATION,
    "cross_layer_error_propagation": CROSS_LAYER_PROPAGATION,
    "cross_layer_coupled_nll": CROSS_LAYER_PROPAGATION,
    "coupled_nll_propagation": CROSS_LAYER_PROPAGATION,
    "marginal_per_k": MARGINAL_QUALITY_PER_K,
    "marginal_quality_k": MARGINAL_QUALITY_PER_K,
    "marginal_per_latency": MARGINAL_QUALITY_PER_LATENCY,
    "marginal_quality_latency": MARGINAL_QUALITY_PER_LATENCY,
}


def normalize_signal(signal: str) -> str:
    key = str(signal).strip().lower().replace("-", "_").replace(" ", "_")
    key = _SIGNAL_ALIASES.get(key, key)
    if key not in CANDIDATE_SIGNALS:
        raise ValueError(f"Unknown candidate signal {signal!r}; choose one of {CANDIDATE_SIGNALS}")
    return key


@dataclass(frozen=True)
class LayerCurve:
    """Measured K grid and candidate/error curves for one arbitrary layer."""

    layer_idx: int
    k_candidates: tuple[int, ...]
    output_rel_l2: tuple[float, ...]
    attention_mass_recall: tuple[float, ...] = ()
    attention_entropy: tuple[float, ...] = ()
    kl_divergence: tuple[float, ...] = ()
    value_aware_output_error: tuple[float, ...] = ()
    leader_follower_drop: tuple[float, ...] = ()
    cross_layer_output_rel_l2: tuple[float, ...] = ()
    latency_ms: tuple[float, ...] = ()
    extra: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ks = [int(k) for k in self.k_candidates]
        if not ks or any(k <= 0 for k in ks):
            raise ValueError(f"layer {self.layer_idx}: k_candidates must contain positive integers")
        if ks != sorted(set(ks)):
            raise ValueError(f"layer {self.layer_idx}: k_candidates must be strictly increasing")
        object.__setattr__(self, "k_candidates", tuple(ks))
        _validate_series("output_rel_l2", self.output_rel_l2, len(ks), required=True)
        object.__setattr__(self, "output_rel_l2", _floats(self.output_rel_l2))
        for name in (
            "attention_mass_recall",
            "attention_entropy",
            "kl_divergence",
            "value_aware_output_error",
            "leader_follower_drop",
            "cross_layer_output_rel_l2",
            "latency_ms",
        ):
            vals = getattr(self, name)
            if vals:
                _validate_series(name, vals, len(ks), required=False)
                object.__setattr__(self, name, _floats(vals))

    def series(self, name: str) -> tuple[float, ...]:
        vals = getattr(self, name)
        return vals if vals else self.output_rel_l2


@dataclass(frozen=True)
class CCurve:
    """Measured candidate-pool C grid and output error for one leader."""

    leader_idx: int
    c_candidates: tuple[int, ...]
    output_rel_l2: tuple[float, ...]
    latency_ms: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        cs = [int(c) for c in self.c_candidates]
        if not cs or any(c <= 0 for c in cs) or cs != sorted(set(cs)):
            raise ValueError(f"leader {self.leader_idx}: invalid c_candidates")
        object.__setattr__(self, "c_candidates", tuple(cs))
        _validate_series("output_rel_l2", self.output_rel_l2, len(cs), required=True)
        object.__setattr__(self, "output_rel_l2", _floats(self.output_rel_l2))
        if self.latency_ms:
            _validate_series("latency_ms", self.latency_ms, len(cs), required=False)
            object.__setattr__(self, "latency_ms", _floats(self.latency_ms))


@dataclass(frozen=True)
class BudgetCalibrationResult:
    k_per_layer: dict[int, int]
    c_per_leader: dict[int, int]
    k_per_layer_str: dict[str, int]
    c_per_leader_str: dict[str, int]
    total_token_budget: int
    total_k: int
    mean_k: float
    total_k_budget: int
    latency_budget_ms: float | None
    predicted_latency_ms: float | None
    predicted_output_rel_l2_per_layer: dict[int, float]
    per_layer_marginal_gain: dict[int, list[float]]
    signal: str
    objective: str
    calibration_source: str
    method: str
    model_agnostic: bool = True
    hardcoded_layer_indices: tuple[int, ...] = ()

    def to_policy(self) -> dict[str, object]:
        """Return the JSON-compatible schema consumed by ``p8b_formal_gate``."""
        return {
            "k_per_layer": {str(k): int(v) for k, v in sorted(self.k_per_layer.items())},
            "c_per_leader": {str(k): int(v) for k, v in sorted(self.c_per_leader.items())},
            "method": self.method,
            "calibration_source": self.calibration_source,
            "signal": self.signal,
            "objective": self.objective,
            "total_token_budget": int(self.total_k_budget),
            "total_k": int(self.total_k),
            "mean_k": float(self.mean_k),
            "model_agnostic": bool(self.model_agnostic),
            "hardcoded_layer_indices": list(self.hardcoded_layer_indices),
        }

    write_policy = to_policy


def _floats(vals: Sequence[float]) -> tuple[float, ...]:
    out = tuple(float(x) for x in vals)
    if any(not isfinite(x) for x in out):
        raise ValueError("curves must contain only finite numbers")
    return out


def _validate_series(name: str, vals: Sequence[float], n: int, *, required: bool) -> None:
    if required and not vals:
        raise ValueError(f"missing required series {name}")
    if len(vals) != n:
        raise ValueError(f"{name}: expected {n} values, got {len(vals)}")


def _step_gain(curve: LayerCurve, i: int, field_name: str, *, lower_is_better: bool = True) -> float:
    vals = list(getattr(curve, field_name) or curve.output_rel_l2)
    if i + 1 >= len(vals):
        return 0.0
    delta = vals[i] - vals[i + 1] if lower_is_better else vals[i + 1] - vals[i]
    return float(delta)


def _latency_step(curve: LayerCurve, i: int) -> float:
    if not curve.latency_ms or i + 1 >= len(curve.latency_ms):
        return 0.0
    return max(0.0, float(curve.latency_ms[i + 1] - curve.latency_ms[i]))


def _k_step(curve: LayerCurve, i: int) -> int:
    return int(curve.k_candidates[i + 1] - curve.k_candidates[i])


def marginal_gains(
    curve: LayerCurve,
    *,
    signal: str = OUTPUT_REL_L2,
    cross_layer_contributions: Sequence[float] = (),
) -> list[float]:
    """Return marginal quality gain for each discrete upgrade on one layer."""
    sig = normalize_signal(signal)
    n_up = max(0, len(curve.k_candidates) - 1)
    out: list[float] = []
    for i in range(n_up):
        output_gain = _step_gain(curve, i, "output_rel_l2", lower_is_better=True)
        k_cost = max(1, _k_step(curve, i))
        if sig == OUTPUT_REL_L2:
            gain = output_gain
        elif sig == ATTENTION_MASS_RECALL:
            recall_gain = _step_gain(curve, i, "attention_mass_recall", lower_is_better=False)
            gain = recall_gain if curve.attention_mass_recall else output_gain
        elif sig == ATTENTION_ENTROPY:
            entropy_gain = _step_gain(curve, i, "attention_entropy", lower_is_better=True)
            gain = entropy_gain if curve.attention_entropy else output_gain
        elif sig == KL_DIVERGENCE:
            kl_gain = _step_gain(curve, i, "kl_divergence", lower_is_better=True)
            gain = kl_gain if curve.kl_divergence else output_gain
        elif sig == VALUE_AWARE_OUTPUT_ERROR:
            value_gain = _step_gain(curve, i, "value_aware_output_error", lower_is_better=True)
            gain = value_gain if curve.value_aware_output_error else output_gain
        elif sig == LEADER_FOLLOWER_DROP:
            drop_gain = _step_gain(curve, i, "leader_follower_drop", lower_is_better=True)
            gain = output_gain + (drop_gain if curve.leader_follower_drop else 0.0)
        elif sig == CROSS_LAYER_PROPAGATION:
            cross_gain = _step_gain(curve, i, "cross_layer_output_rel_l2", lower_is_better=True)
            gain = cross_gain if curve.cross_layer_output_rel_l2 else output_gain
            if cross_layer_contributions:
                j = min(i, len(cross_layer_contributions) - 1)
                gain += float(cross_layer_contributions[j])
        elif sig == MARGINAL_QUALITY_PER_K:
            gain = output_gain / k_cost
        elif sig == MARGINAL_QUALITY_PER_LATENCY:
            lat_cost = _latency_step(curve, i)
            if lat_cost > 0:
                gain = output_gain / lat_cost
            else:
                gain = output_gain / k_cost
        else:  # pragma: no cover - normalize_signal guards this
            raise ValueError(sig)
        out.append(float(gain))
    return out


def score_layers(curves: Sequence[LayerCurve], *, signal: str = OUTPUT_REL_L2) -> dict[int, float]:
    """Return scalar per-layer scores for comparing candidate importance signals."""
    sig = normalize_signal(signal)
    scores: dict[int, float] = {}
    for c in curves:
        lid = int(c.layer_idx)
        if sig == OUTPUT_REL_L2:
            score = max(0.0, c.output_rel_l2[0] - c.output_rel_l2[-1])
        elif sig == ATTENTION_MASS_RECALL:
            score = max(c.attention_mass_recall) if c.attention_mass_recall else max(0.0, c.output_rel_l2[0] - c.output_rel_l2[-1])
        elif sig == ATTENTION_ENTROPY:
            score = max(0.0, c.attention_entropy[0] - c.attention_entropy[-1]) if c.attention_entropy else max(0.0, c.output_rel_l2[0] - c.output_rel_l2[-1])
        elif sig == KL_DIVERGENCE:
            score = max(0.0, c.kl_divergence[0] - c.kl_divergence[-1]) if c.kl_divergence else max(0.0, c.output_rel_l2[0] - c.output_rel_l2[-1])
        elif sig == VALUE_AWARE_OUTPUT_ERROR:
            score = max(0.0, c.value_aware_output_error[0] - c.value_aware_output_error[-1]) if c.value_aware_output_error else max(0.0, c.output_rel_l2[0] - c.output_rel_l2[-1])
        elif sig == LEADER_FOLLOWER_DROP:
            score = max(0.0, c.leader_follower_drop[0] - c.leader_follower_drop[-1]) if c.leader_follower_drop else max(0.0, c.output_rel_l2[0] - c.output_rel_l2[-1])
        elif sig == CROSS_LAYER_PROPAGATION:
            if c.cross_layer_output_rel_l2:
                score = max(0.0, c.cross_layer_output_rel_l2[0] - c.cross_layer_output_rel_l2[-1])
            else:
                score = max(0.0, c.output_rel_l2[0] - c.output_rel_l2[-1])
        else:
            gains = marginal_gains(c, signal=sig)
            score = max(gains) if gains else 0.0
        scores[lid] = float(score)
    return scores


def _optimize_1d_discrete(
    grids: Mapping[int, Sequence[int]],
    errors: Mapping[int, Sequence[float]],
    total_budget: int,
    *,
    start: Mapping[int, int] | None = None,
    required_min: Mapping[int, int] | None = None,
    latency: Mapping[int, Sequence[float]] | None = None,
    latency_budget: float | None = None,
    latency_start_value: float = 0.0,
    signal: str = OUTPUT_REL_L2,
    gain_overrides: Mapping[int, Sequence[float]] | None = None,
) -> tuple[dict[int, int], list[dict[str, float]]]:
    """Pure discrete marginal-gain greedy solver used for K and C grids."""
    layers = sorted(int(x) for x in grids)
    if not layers:
        raise ValueError("no layers")
    chosen_idx: dict[int, int] = {lid: 0 for lid in layers}
    required = {lid: int((required_min or {}).get(lid, 0)) for lid in layers}
    for lid in layers:
        vals = [int(v) for v in grids[lid]]
        req = int((start or {}).get(lid, required[lid]))
        for j, v in enumerate(vals):
            if v >= req:
                chosen_idx[lid] = j
                break
        else:
            chosen_idx[lid] = len(vals) - 1

    def value(lid: int, j: int) -> int:
        return int(list(grids[lid])[j])

    used = sum(value(lid, chosen_idx[lid]) for lid in layers)
    if used > int(total_budget):
        raise ValueError(f"minimum allocation {used} exceeds total budget {total_budget}")
    latency_used = float(latency_start_value)
    trace: list[dict[str, float]] = []

    while True:
        candidates: list[tuple[float, float, int, int, int]] = []
        for lid in layers:
            i = chosen_idx[lid]
            vals = list(grids[lid])
            errs = list(errors[lid])
            if i + 1 >= len(vals):
                continue
            cur_v = int(vals[i])
            nxt_v = int(vals[i + 1])
            cost = nxt_v - cur_v
            if cost <= 0:
                continue
            if used + cost > int(total_budget):
                continue
            output_gain = float(errs[i] - errs[i + 1])
            if gain_overrides is not None and lid in gain_overrides:
                ordering_values = list(gain_overrides[lid])
                order_gain = float(ordering_values[i]) if i < len(ordering_values) else output_gain
            else:
                order_gain = output_gain
            lat_cost = 0.0
            if latency is not None:
                lat_vals = list(latency.get(lid, [0.0] * len(vals)))
                if len(lat_vals) == len(vals):
                    lat_cost = max(0.0, float(lat_vals[i + 1] - lat_vals[i]))
                    if latency_budget is not None and latency_used + lat_cost > float(latency_budget) + 1e-9:
                        continue
            # Strictly positive improvements only; ties are broken deterministically.
            if order_gain <= 1e-12:
                continue
            candidates.append((float(order_gain), float(output_gain), -lid, lid, i + 1))
        if not candidates:
            break
        candidates.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        order_gain, raw_gain, _neg_lid, lid, next_i = candidates[0]
        prev_i = chosen_idx[lid]
        cost = value(lid, next_i) - value(lid, prev_i)
        lat_cost = 0.0
        if latency is not None:
            lat_vals = list(latency.get(lid, []))
            if len(lat_vals) == len(list(grids[lid])):
                lat_cost = max(0.0, float(lat_vals[next_i] - lat_vals[prev_i]))
        chosen_idx[lid] = next_i
        used += cost
        latency_used += lat_cost
        trace.append(
            {
                "layer": float(lid),
                "marginal_gain": float(raw_gain),
                "ordering_gain": float(order_gain),
                "cost": float(cost),
                "k_after": float(value(lid, next_i)),
                "total_used": float(used),
            }
        )

    result = {lid: value(lid, chosen_idx[lid]) for lid in layers}
    return result, trace


def calibrate_layerwise_budget(
    curves: Sequence[LayerCurve],
    total_token_budget: int,
    *,
    signal: str = OUTPUT_REL_L2,
    total_k_budget: int | None = None,
    total_token_budget_k: int | None = None,
    total_budget: int | None = None,
    total_latency_budget: float | None = None,
    latency_budget_ms: float | None = None,
    max_latency_ms: float | None = None,
    total_c_budget: int | None = None,
    c_curves: Sequence[CCurve] = (),
    follower_to_leader: Mapping[int, int] | None = None,
    rerank_followers: Sequence[int] = (),
    calibration_source: str = TRAIN_CORPUS_V2,
    method: str | None = None,
    cross_layer_coupling: Sequence[Sequence[float]] | None = None,
    cross_layer_propagation: Mapping[int, Sequence[float]] | None = None,
) -> BudgetCalibrationResult:
    """Allocate per-layer K and per-leader C under discrete budget constraints.

    ``total_token_budget`` and ``total_k_budget`` refer to sum(K_l), matching the
    existing token-budget per full-attention-layer convention.  Pass
    ``total_latency_budget`` / ``latency_budget_ms`` for an additional hard total
    measured latency constraint.  Layer ids are taken verbatim from ``curves``.
    """
    if calibration_source != TRAIN_CORPUS_V2:
        raise ValueError(f"calibration_source must be {TRAIN_CORPUS_V2!r}, got {calibration_source!r}")
    if not curves:
        raise ValueError("curves must not be empty")
    sig = normalize_signal(signal)
    layer_curves = sorted(curves, key=lambda c: int(c.layer_idx))
    layers = [int(c.layer_idx) for c in layer_curves]
    if len(layers) != len(set(layers)):
        raise ValueError("duplicate layer_idx values")
    f2l = {int(f): int(l) for f, l in (follower_to_leader or {}).items() if int(f) in layers}
    for f, leader in f2l.items():
        if int(leader) not in layers:
            raise ValueError(f"leader {leader} for follower {f} not present")
    leaders = sorted(set(layers) - set(f2l))
    if not leaders:
        raise ValueError("no leader layers")

    k_budget = int(
        total_k_budget
        if total_k_budget is not None
        else total_token_budget_k
        if total_token_budget_k is not None
        else total_budget
        if total_budget is not None
        else total_token_budget
    )
    if k_budget <= 0:
        raise ValueError("total token budget must be positive")

    grids: dict[int, Sequence[int]] = {int(c.layer_idx): list(c.k_candidates) for c in layer_curves}
    k_errors: dict[int, Sequence[float]] = {int(c.layer_idx): list(c.output_rel_l2) for c in layer_curves}
    k_latency: dict[int, Sequence[float]] = {int(c.layer_idx): list(c.latency_ms) for c in layer_curves}
    min_k = {lid: int(grids[lid][0]) for lid in layers}
    if sum(min_k.values()) > k_budget:
        raise ValueError(f"total K budget {k_budget} is below per-layer minimum sum {sum(min_k.values())}")

    # Cross-layer propagation adjusts measured per-layer marginal errors without
    # introducing model-specific weights.  Values are additive measured/estimated
    # reductions in *other* layers attributable to improving this layer.
    signal_required_field = {
        ATTENTION_MASS_RECALL: "attention_mass_recall",
        ATTENTION_ENTROPY: "attention_entropy",
        KL_DIVERGENCE: "kl_divergence",
        VALUE_AWARE_OUTPUT_ERROR: "value_aware_output_error",
        LEADER_FOLLOWER_DROP: "leader_follower_drop",
        CROSS_LAYER_PROPAGATION: "cross_layer_output_rel_l2",
    }.get(sig)
    if signal_required_field is not None:
        for c in layer_curves:
            if not getattr(c, signal_required_field):
                raise ValueError(
                    f"signal {sig} requires measured series {signal_required_field} for layer {int(c.layer_idx)}; "
                    "refusing silent output_rel_l2 proxy"
                )
    if sig == MARGINAL_QUALITY_PER_LATENCY:
        for c in layer_curves:
            if len(c.latency_ms) != len(c.k_candidates):
                raise ValueError(f"marginal_quality_per_latency requires complete measured latency for layer {int(c.layer_idx)}")
    marginal_input_signal = MARGINAL_QUALITY_PER_K if sig == OUTPUT_REL_L2 else sig
    k_gains_per_layer = {int(c.layer_idx): marginal_gains(c, signal=marginal_input_signal) for c in layer_curves}
    if sig == CROSS_LAYER_PROPAGATION:
        for i, lid in enumerate(layers):
            own = k_gains_per_layer[lid]
            if cross_layer_propagation and lid in cross_layer_propagation:
                prop = list(cross_layer_propagation[lid])
            elif cross_layer_coupling is not None and i < len(cross_layer_coupling):
                prop = list(cross_layer_coupling[i])
                # Convert coupling coefficients into marginal gains on other layers.
                if len(prop) == len(layers):
                    prop = [
                        sum(
                            float(prop[j]) * (
                                k_gains_per_layer[other][min(step_idx, len(k_gains_per_layer[other]) - 1)]
                                if k_gains_per_layer[other]
                                else 0.0
                            )
                            for j, other in enumerate(layers)
                            if j != i
                        )
                        for step_idx in range(len(prop))
                    ]
            else:
                prop = []
            if prop:
                own_len = len(own)
                k_gains_per_layer[lid] = [own[j] + float(prop[min(j, len(prop) - 1)]) for j in range(own_len)]

    latency_total_budget = (
        total_latency_budget
        if total_latency_budget is not None
        else latency_budget_ms
        if latency_budget_ms is not None
        else max_latency_ms
    )
    initial_latency = 0.0
    for lid in layers:
        lat_vals = k_latency.get(lid) or []
        if lat_vals:
            initial_latency += float(lat_vals[0])
    if latency_total_budget is not None:
        for c in layer_curves:
            if len(c.latency_ms) != len(c.k_candidates):
                raise ValueError(
                    f"hard total latency budget requires complete measured latency for layer {int(c.layer_idx)}; unmeasured costs are not zero"
                )
        if initial_latency > float(latency_total_budget) + 1e-9:
            raise ValueError(
                f"minimum latency {initial_latency}ms exceeds total latency budget {latency_total_budget}ms"
            )

    # Keep measured output-error curves intact; candidate signals provide only
    # marginal ordering scores.  They never fabricate a replacement output curve.
    k_per_layer, _trace = _optimize_1d_discrete(
        grids,
        k_errors,
        k_budget,
        required_min=min_k,
        latency=k_latency if any(k_latency.values()) else None,
        latency_budget=latency_total_budget,
        latency_start_value=initial_latency if any(k_latency.values()) else 0.0,
        signal=sig,
        gain_overrides=k_gains_per_layer,
    )

    # Latency-only objective: if signal=marginal_quality_per_latency and a hard
    # latency budget was not supplied, K-budget greedy on output remains conservative;
    # expose predicted measured latency separately.  No synthetic speed claims.
    predicted_latency = None
    if any(k_latency.values()):
        predicted_latency = 0.0
        for c in layer_curves:
            lid = int(c.layer_idx)
            vals = list(grids[lid])
            idx = vals.index(int(k_per_layer[lid]))
            lat_vals = list(k_latency.get(lid) or [])
            if len(lat_vals) == len(vals):
                predicted_latency += float(lat_vals[idx])
        predicted_latency = round(predicted_latency, 6)

    required_c: dict[int, int] = {lid: k_per_layer[lid] for lid in leaders}
    for f, l in f2l.items():
        required_c[l] = max(required_c.get(l, 0), int(k_per_layer[f]))
    for rf in rerank_followers:
        rf = int(rf)
        if rf in f2l:
            l = int(f2l[rf])
            required_c[l] = max(required_c.get(l, 0), int(k_per_layer[rf]))

    if total_c_budget is not None and sum(required_c.values()) > int(total_c_budget):
        raise ValueError(
            f"C budget {int(total_c_budget)} below required minimum {sum(required_c.values())}"
        )

    c_per_leader: dict[int, int]
    if c_curves:
        c_layers = sorted(int(x.leader_idx) for x in c_curves)
        if set(c_layers) != set(leaders):
            raise ValueError(f"c_curves leaders {c_layers} do not match inferred leaders {leaders}")
        c_grids = {int(x.leader_idx): list(x.c_candidates) for x in c_curves}
        c_errors = {int(x.leader_idx): list(x.output_rel_l2) for x in c_curves}
        c_latency = {int(x.leader_idx): list(x.latency_ms) for x in c_curves}
        # Conservative minima: C cannot be smaller than K sharing requirements.
        for lid, req in required_c.items():
            vals = list(c_grids[lid])
            for v in vals:
                if v >= req:
                    break
            else:
                raise ValueError(f"leader {lid}: no C candidate >= required minimum {req}")
        c_min = {lid: req for lid, req in required_c.items()}
        for lid in leaders:
            vals = list(c_grids[lid])
            first_fit = next((v for v in vals if v >= c_min[lid]), vals[-1])
            c_min[lid] = first_fit
        c_budget = int(total_c_budget) if total_c_budget is not None else sum(c_min.values())
        if c_budget < sum(c_min.values()):
            raise ValueError(f"C budget {c_budget} below required minimum {sum(c_min.values())}")
        c_gain_overrides: dict[int, Sequence[float]] | None = None
        if sig == MARGINAL_QUALITY_PER_LATENCY:
            for lid in leaders:
                if len(c_latency.get(lid, [])) != len(c_grids[lid]):
                    raise ValueError(f"marginal_quality_per_latency requires complete measured C latency for leader {lid}")
        if sig == MARGINAL_QUALITY_PER_LATENCY:
            c_gain_overrides = {}
            for lid in leaders:
                lat_vals = list(c_latency[lid]); errs = list(c_errors[lid]); vals = list(c_grids[lid])
                output_gains = [float(errs[i] - errs[i + 1]) for i in range(len(vals) - 1)]
                latency_gains = [max(1e-12, float(lat_vals[i + 1] - lat_vals[i])) for i in range(len(vals) - 1)]
                c_gain_overrides[lid] = [gain / latency_gains[i] for i, gain in enumerate(output_gains)]
        c_per_leader, _c_trace = _optimize_1d_discrete(
            c_grids, c_errors, c_budget, start=c_min, required_min=c_min,
            latency=c_latency if any(c_latency.values()) else None,
            signal=sig, gain_overrides=c_gain_overrides,
        )
    else:
        c_per_leader = {lid: int(required_c.get(lid, k_per_layer[lid])) for lid in leaders}

    predicted_output = {}
    for c in layer_curves:
        lid = int(c.layer_idx)
        vals = list(grids[lid])
        idx = vals.index(int(k_per_layer[lid]))
        predicted_output[lid] = round(float(c.output_rel_l2[idx]), 6)

    total_k = int(sum(k_per_layer.values()))
    k_str = {str(k): int(v) for k, v in sorted(k_per_layer.items())}
    c_str = {str(k): int(v) for k, v in sorted(c_per_leader.items())}
    return BudgetCalibrationResult(
        k_per_layer=k_per_layer,
        c_per_leader=c_per_leader,
        k_per_layer_str=k_str,
        c_per_leader_str=c_str,
        total_token_budget=k_budget,
        total_k=total_k,
        mean_k=round(total_k / max(1, len(layers)), 2),
        total_k_budget=k_budget,
        latency_budget_ms=latency_total_budget,
        predicted_latency_ms=predicted_latency,
        predicted_output_rel_l2_per_layer=predicted_output,
        per_layer_marginal_gain=k_gains_per_layer,
        signal=sig,
        objective="minimize_attention_output_relative_l2_error",
        calibration_source=TRAIN_CORPUS_V2,
        method=method or f"attention_output_relative_l2_discrete_marginal_greedy[{sig}]",
    )


def validate_leader_follower_consistency(
    k_per_layer: Mapping[int, int],
    c_per_leader: Mapping[int, int],
    follower_to_leader: Mapping[int, int],
) -> None:
    """Validate arbitrary leader/follower maps; no layer ids are assumed."""
    for f_raw, l_raw in follower_to_leader.items():
        f, l = int(f_raw), int(l_raw)
        if f not in k_per_layer:
            raise ValueError(f"missing K for follower {f}")
        if l not in k_per_layer or l not in c_per_leader:
            raise ValueError(f"missing leader K/C for layer {l}")
        if int(k_per_layer[f]) > int(c_per_leader[l]):
            raise ValueError(f"K_f={k_per_layer[f]} > C_leader={c_per_leader[l]} at {f}->{l}")
        if int(k_per_layer[l]) > int(c_per_leader[l]):
            raise ValueError(f"K_leader={k_per_layer[l]} > C_leader={c_per_leader[l]} at leader {l}")


# ---------------------------------------------------------------------------
# Exact discrete references, conditions, Pareto frontier, fair ablation helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParetoPoint:
    """One measured or synthetic alternative for quality / latency / memory.

    ``quality`` is higher-is-better.  If omitted, lower ``output_rel_l2`` is used.
    ``latency_ms`` and ``memory_bytes`` are lower-is-better.  ``*_measured`` flags
    are provenance, not dominance inputs: numeric comparison still requires actual
    numbers, while output/report generators must not call synthetic points measured.
    """

    name: str
    quality: float | None = None
    latency_ms: float | None = None
    memory_bytes: float | None = None
    output_rel_l2: float | None = None
    k_per_layer: Mapping[int, int] = field(default_factory=dict)
    c_per_leader: Mapping[int, int] = field(default_factory=dict)
    quality_measured: bool = False
    latency_measured: bool = False
    memory_measured: bool = False
    latency_source: str = "unverified"
    memory_source: str = "unverified"
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.quality is None and self.output_rel_l2 is None:
            raise ValueError("ParetoPoint needs quality or output_rel_l2")
        for field_name in ("quality", "latency_ms", "memory_bytes", "output_rel_l2"):
            value = getattr(self, field_name)
            if value is not None and not isfinite(float(value)):
                raise ValueError(f"{field_name} must be finite")

    @property
    def effective_quality(self) -> float:
        if self.quality is not None:
            return float(self.quality)
        assert self.output_rel_l2 is not None
        return -float(self.output_rel_l2)


def _point_latency(point: ParetoPoint) -> float:
    return float("inf") if point.latency_ms is None else float(point.latency_ms)


def _point_memory(point: ParetoPoint) -> float:
    return float("inf") if point.memory_bytes is None else float(point.memory_bytes)


def _pareto_dominates(
    a: ParetoPoint,
    b: ParetoPoint,
    *,
    require_measured: bool = False,
    include_latency: bool = True,
    include_memory: bool = True,
) -> bool:
    """Whether a no-worse + at least one strictly-better than b.

    Points missing an objective are not silently treated as zero.  A missing
    optional objective makes dominance inconclusive unless it is excluded.
    With ``require_measured`` all included objectives must have provenance.
    """
    if require_measured:
        if not a.quality_measured:
            return False
        if include_latency and not a.latency_measured:
            return False
        if include_memory and not a.memory_measured:
            return False
    if include_latency and (a.latency_ms is None or b.latency_ms is None):
        return False
    if include_memory and (a.memory_bytes is None or b.memory_bytes is None):
        return False
    a_lat = _point_latency(a)
    b_lat = _point_latency(b)
    a_mem = _point_memory(a)
    b_mem = _point_memory(b)
    quality_no_worse = a.effective_quality >= b.effective_quality - 1e-12
    quality_better = a.effective_quality > b.effective_quality + 1e-12
    if include_latency:
        latency_no_worse = a_lat <= b_lat + 1e-12
        latency_better = a_lat < b_lat - 1e-12
    else:
        latency_no_worse = latency_better = False
    if include_memory:
        memory_no_worse = a_mem <= b_mem + 1e-12
        memory_better = a_mem < b_mem - 1e-12
    else:
        memory_no_worse = memory_better = False
    no_worse = quality_no_worse and (not include_latency or latency_no_worse) and (not include_memory or memory_no_worse)
    better = quality_better or (include_latency and latency_better) or (include_memory and memory_better)
    return bool(no_worse and better)


def pareto_frontier(
    points: Sequence[ParetoPoint],
    *,
    objectives: Sequence[str] = ("quality", "latency", "memory"),
    require_measured: bool = False,
) -> list[ParetoPoint]:
    """Return nondominated points for quality + measured/estimated latency + memory.

    ``objectives`` may select ``quality``, ``latency``, ``memory``.  Missing
    objectives are retained unless a caller explicitly checks provenance.  No
    synthetic value is converted into ``*_measured=True``; numeric Pareto output
    must be read together with per-point provenance.  Tie order is input order
    with name as a deterministic tie breaker only for exact duplicates.
    """
    valid = {x.lower().replace("-", "_").replace(" ", "_") for x in objectives}
    unknown = valid - {"quality", "latency", "memory"}
    if unknown:
        raise ValueError(f"unknown Pareto objectives: {sorted(unknown)}")
    if not valid:
        raise ValueError("objectives must not be empty")
    if "quality" not in valid:
        raise ValueError("quality objective is required")
    include_latency = "latency" in valid
    include_memory = "memory" in valid

    def measured(point: ParetoPoint) -> bool:
        return bool(
            point.quality_measured
            and (not include_latency or point.latency_measured)
            and (not include_memory or point.memory_measured)
        )

    out: list[ParetoPoint] = []
    for i, p in enumerate(points):
        if require_measured and not measured(p):
            continue
        dominated = False
        for j, q in enumerate(points):
            if i == j:
                continue
            if require_measured and not measured(q):
                continue
            if _pareto_dominates(
                q,
                p,
                require_measured=False,
                include_latency=include_latency,
                include_memory=include_memory,
            ):
                dominated = True
                break
        if not dominated:
            out.append(p)
    return out


def pareto_quality_latency_memory(
    points: Sequence[ParetoPoint], *, require_measured: bool = False
) -> list[ParetoPoint]:
    return pareto_frontier(points, objectives=("quality", "latency", "memory"), require_measured=require_measured)


def exhaustive_search_reference(
    curves: Sequence[LayerCurve],
    total_token_budget: int,
    *,
    signal_irrelevant: bool = False,
) -> dict[int, int]:
    """Exhaustive separable K search; global reference for small convex/nonconvex curves.

    ``total_token_budget`` means sum(K_l) <= B.  Per-layer C, leader/follower,
    cross-layer joint grids, and latency/memory constraints are *not* hidden in
    this restricted reference; use `exhaustive_joint_kc_reference` or test the
    calibration output separately.  No per-model assumptions are introduced.
    """
    del signal_irrelevant
    layer_curves = sorted(curves, key=lambda c: int(c.layer_idx))
    if not layer_curves:
        raise ValueError("curves must not be empty")
    layers = [int(c.layer_idx) for c in layer_curves]
    grids = {lid: [int(k) for k in c.k_candidates] for lid, c in zip(layers, layer_curves)}
    errors = {lid: list(c.output_rel_l2) for lid, c in zip(layers, layer_curves)}
    k_budget = int(total_token_budget)
    min_total = sum(grid[0] for grid in grids.values())
    if k_budget < min_total:
        raise ValueError("total budget below per-layer minimum")
    best_value = float("inf")
    best_k: dict[int, int] | None = None
    # Candidate grids are short; refuse accidental explosive calls unless caller
    # explicitly uses this *small-problem* reference.
    combo_count = 1
    for grid in grids.values():
        combo_count *= len(grid)
    if combo_count > 1_000_000:
        raise ValueError(f"exhaustive reference too large: {combo_count}; use DP/MILP for separable K")
    # itertools.product is intentionally local to keep module import lightweight.
    import itertools

    choices_per_layer = [list(enumerate(grids[lid])) for lid in layers]
    for choice in itertools.product(*choices_per_layer):
        total_k = sum(k for _idx, k in choice)
        if total_k > k_budget:
            continue
        value = sum(float(errors[lid][idx]) for lid, (idx, _k) in zip(layers, choice))
        key = value
        if key < best_value - 1e-12 or (
            abs(key - best_value) <= 1e-12
            and best_k is not None
            and [k for _i, k in choice] < [best_k[lid] for lid in layers]
        ):
            best_value = key
            best_k = {lid: int(k) for lid, (_idx, k) in zip(layers, choice)}
    if best_k is None:  # pragma: no cover - min check above
        raise RuntimeError("exhaustive search found no allocation")
    return best_k


def dynamic_programming_reference(
    curves: Sequence[LayerCurve], total_token_budget: int
) -> dict[int, int]:
    """Exact separable discrete K DP reference (sum K <= B, no other constraints).

    ``DP[i][used_k]`` = minimum output error for first i arbitrary layers.  Each
    layer chooses one K in its own candidate grid.  Candidate grids need not be
    convex or share increments.  Leader/C/latency/memory/cross-layer conditions
    require a different formulation and are explicitly not silently relaxed.
    """
    layer_curves = sorted(curves, key=lambda c: int(c.layer_idx))
    if not layer_curves:
        raise ValueError("curves must not be empty")
    layers = [int(c.layer_idx) for c in layer_curves]
    grids = {int(c.layer_idx): [int(k) for k in c.k_candidates] for c in layer_curves}
    errs = {int(c.layer_idx): [float(x) for x in c.output_rel_l2] for c in layer_curves}
    k_budget = int(total_token_budget)
    n = len(layers)
    inf = float("inf")
    dp: list[dict[int, float]] = [{0: 0.0}]
    back: list[dict[int, tuple[int, int]]] = []
    for i, lid in enumerate(layers):
        next_dp: dict[int, float] = {}
        next_back: dict[int, tuple[int, int]] = {}
        for used, prev_value in dp[i].items():
            for choice_idx, k in enumerate(grids[lid]):
                new_used = used + int(k)
                if new_used > k_budget:
                    continue
                candidate = prev_value + errs[lid][choice_idx]
                old = next_dp.get(new_used, inf)
                if candidate < old - 1e-12:
                    next_dp[new_used] = candidate
                    next_back[new_used] = (used, choice_idx)
                elif abs(candidate - old) <= 1e-12 and (used, choice_idx) < next_back.get(new_used, (k_budget + 1, k_budget + 1)):
                    # Deterministic tie break; objective value is unchanged.
                    next_dp[new_used] = candidate
                    next_back[new_used] = (used, choice_idx)
        if not next_dp:
            raise ValueError("no feasible allocation")
        dp.append(next_dp)
        back.append(next_back)
    if not dp[n]:
        raise ValueError("no feasible allocation")
    final_used = min(dp[n], key=lambda used: (dp[n][used], used))
    chosen_idx = [0] * n
    used = final_used
    for i in range(n - 1, -1, -1):
        prev_used, choice_idx = back[i][used]
        chosen_idx[i] = int(choice_idx)
        used = prev_used
    return {lid: int(grids[lid][chosen_idx[i]]) for i, lid in enumerate(layers)}


def integer_optimization_reference(
    curves: Sequence[LayerCurve],
    total_token_budget: int,
    *,
    time_limit_s: float | None = None,
) -> dict[int, int]:
    """Optional SciPy MILP reference for separable discrete K (small problems).

    Binary ``x[i,j]`` chooses K candidate j for layer i.  Constraints: exactly one
    choice per layer and sum K <= B.  Objective: sum output_rel_l2[i,j] x[i,j].
    This reference intentionally excludes C, leader/follower, latency, memory,
    cross-layer, and quality shaping unless added as extra constraints.  Raises
    `ImportError` if SciPy is unavailable; never silently returns greedy output
    labeled as integer-optimal.
    """
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
    except Exception as exc:  # pragma: no cover - environment dependent
        raise ImportError("SciPy with scipy.optimize.milp is required for integer_optimization_reference") from exc
    layer_curves = sorted(curves, key=lambda c: int(c.layer_idx))
    layers = [int(c.layer_idx) for c in layer_curves]
    if not layers:
        raise ValueError("curves must not be empty")
    grids = {int(c.layer_idx): [int(k) for k in c.k_candidates] for c in layer_curves}
    errs = {int(c.layer_idx): [float(x) for x in c.output_rel_l2] for c in layer_curves}
    offsets: dict[int, int] = {}
    nvars = 0
    for lid in layers:
        offsets[lid] = nvars
        nvars += len(grids[lid])
    objective = np.zeros(nvars, dtype=float)
    integrality = np.ones(nvars, dtype=int)
    constraints_rows: list[list[float]] = []
    lower: list[float] = []
    upper: list[float] = []
    for i, lid in enumerate(layers):
        var_indices = range(offsets[lid], offsets[lid] + len(grids[lid]))
        for j in var_indices:
            objective[j] = errs[lid][j - offsets[lid]]
        row = [0.0] * nvars
        for j in var_indices:
            row[j] = 1.0
        constraints_rows.append(row)
        lower.append(1.0)
        upper.append(1.0)
    k_row = [0.0] * nvars
    for lid in layers:
        for j, k in enumerate(grids[lid]):
            k_row[offsets[lid] + j] = float(k)
    constraints_rows.append(k_row)
    lower.append(0.0)
    upper.append(float(total_token_budget))
    options: dict[str, float] = {}
    if time_limit_s is not None:
        options["time_limit"] = float(time_limit_s)
    sol = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(np.asarray(constraints_rows, dtype=float), np.asarray(lower), np.asarray(upper)),
        options=options,
    )
    if sol.x is None or not bool(sol.success):
        raise RuntimeError(f"integer optimization failed: {sol.message}")
    result: dict[int, int] = {}
    for lid in layers:
        chosen = max(range(len(grids[lid])), key=lambda j: float(sol.x[offsets[lid] + j]))
        result[lid] = int(grids[lid][chosen])
    return result


@dataclass(frozen=True)
class JointKCCurve:
    """Small full K×C per-layer error grid for exact joint K/C search.

    `output_rel_l2` has one row per K and one column per C.  `layers` / leader
    restrictions must not be invented; this restricted reference assumes each
    layer owns an independent C pool.  Leader/follower shared C needs a separate
    constraint formulation.  No hardcoded layer ids.
    """

    layer_idx: int
    k_candidates: tuple[int, ...]
    c_candidates: tuple[int, ...]
    output_rel_l2: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if not self.k_candidates or not self.c_candidates:
            raise ValueError("K/C candidates must not be empty")
        if len(self.output_rel_l2) != len(self.k_candidates):
            raise ValueError("joint output rows must match K candidates")
        if any(len(row) != len(self.c_candidates) for row in self.output_rel_l2):
            raise ValueError("joint output columns must match C candidates")
        if any(not isfinite(float(v)) for row in self.output_rel_l2 for v in row):
            raise ValueError("joint output must contain only finite values")


def exhaustive_joint_kc_reference(
    curves: Sequence[JointKCCurve],
    total_token_budget: int,
    *,
    total_c_budget: int | None = None,
    total_k_budget: int | None = None,
    latency_ms: Mapping[int, tuple[tuple[float, ...], ...]] | None = None,
    latency_budget_ms: float | None = None,
    memory_bytes: Mapping[int, tuple[tuple[float, ...], ...]] | None = None,
    memory_budget_bytes: float | None = None,
) -> tuple[dict[int, int], dict[int, int]]:
    """Exhaustive joint K/C small reference with optional latency + memory budgets.

    Returns `(k_per_layer,c_per_layer)`.  C key means per-leader C only when caller
    uses leader-only curves; this generic function does not invent sharing.  K and
    C totals are independently constrained.  Latency/memory are lower constraints
    when numeric budgets are supplied; they do not replace output error objective.
    """
    if not curves:
        raise ValueError("curves must not be empty")
    layers = [int(c.layer_idx) for c in curves]
    if len(layers) != len(set(layers)):
        raise ValueError("duplicate layer ids")
    for c in curves:
        max_c = max(int(v) for v in c.c_candidates)
        if max_c < max(int(k) for k in c.k_candidates):
            kmax = max(int(k) for k in c.k_candidates)
            raise ValueError(f"layer {int(c.layer_idx)}: no C candidate >= own K maximum {kmax}")
        for k in c.k_candidates:
            if not any(int(candidate_c) >= int(k) for candidate_c in c.c_candidates):
                raise ValueError(f"layer {int(c.layer_idx)}: K={int(k)} has no feasible C >= K")
    k_budget = int(total_k_budget if total_k_budget is not None else total_token_budget)
    per_layer_choices: list[list[tuple[int, int, float, float, float, int, int]]] = []
    # Each choice tuple = K,C,output_error,latency,memory,k_idx,c_idx.
    for c in curves:
        lid = int(c.layer_idx)
        choices: list[tuple[int, int, float, float, float, int, int]] = []
        lat_grid = (latency_ms or {}).get(lid, ())
        mem_grid = (memory_bytes or {}).get(lid, ())
        for ki, k in enumerate(c.k_candidates):
            for ci, candidate_c in enumerate(c.c_candidates):
                latency = float(lat_grid[ki][ci]) if lat_grid else 0.0
                memory = float(mem_grid[ki][ci]) if mem_grid else 0.0
                choices.append((int(k), int(candidate_c), float(c.output_rel_l2[ki][ci]), latency, memory, ki, ci))
        per_layer_choices.append(choices)
    best_value = float("inf")
    best: tuple[dict[int, int], dict[int, int]] | None = None
    import itertools

    for combo in itertools.product(*per_layer_choices):
        sum_k = sum(x[0] for x in combo)
        sum_c = sum(x[1] for x in combo)
        if any(int(x[1]) < int(x[0]) for x in combo):
            continue
        if sum_k > k_budget:
            continue
        if total_c_budget is not None and sum_c > int(total_c_budget):
            continue
        if latency_budget_ms is not None and sum(x[3] for x in combo) > float(latency_budget_ms):
            continue
        if memory_budget_bytes is not None and sum(x[4] for x in combo) > float(memory_budget_bytes):
            continue
        value = sum(x[2] for x in combo)
        if value < best_value - 1e-12:
            best_value = value
            best = (
                {lid: int(x[0]) for lid, x in zip(layers, combo)},
                {lid: int(x[1]) for lid, x in zip(layers, combo)},
            )
    if best is None:
        raise ValueError("no feasible joint K/C allocation")
    return best


def fair_ablation_protocol(
    *,
    shared_config: Mapping[str, object] | None = None,
    calibration_source: str = TRAIN_CORPUS_V2,
) -> dict[str, object]:
    """Reusable fair ablation matrix + invariants; no experiment is executed."""
    if calibration_source != TRAIN_CORPUS_V2:
        raise ValueError("calibration_source must be train_corpus_v2")
    shared: dict[str, object] = {
        "model_revision": None,
        "checkpoint_sha256": None,
        "corpus_sha256": None,
        "eval_documents": None,
        "eval_seed": None,
        "nll_eval_tokens": None,
        "retrieval_trials": None,
        "bootstrap_resamples": None,
        "bootstrap_seed": None,
        "gen_tokens": 128,
        "repeats": 5,
        "warmup": 3,
        "total_token_budget": None,
        "same_dense_reference": True,
        "frozen_backbone": True,
        "same_cache_len": True,
        "same_dtype": True,
        "cuda_graph": True,
        "splitk_num_splits": None,
        **(shared_config or {}),
    }
    arms = [
        {"name": "uniform", "k_policy": "uniform", "c_policy": "uniform"},
        {"name": "manual_adaptive", "k_policy": "existing_manual", "c_policy": "existing_manual"},
        {"name": "auto_output_rel_l2", "k_policy": "auto", "c_policy": "auto", "signal": OUTPUT_REL_L2},
        {"name": "auto_amr", "k_policy": "auto", "c_policy": "auto", "signal": ATTENTION_MASS_RECALL},
        {"name": "auto_entropy", "k_policy": "auto", "c_policy": "auto", "signal": ATTENTION_ENTROPY},
        {"name": "auto_kl", "k_policy": "auto", "c_policy": "auto", "signal": KL_DIVERGENCE},
        {"name": "auto_value_aware", "k_policy": "auto", "c_policy": "auto", "signal": VALUE_AWARE_OUTPUT_ERROR},
        {"name": "auto_leader_follower_drop", "k_policy": "auto", "c_policy": "auto", "signal": LEADER_FOLLOWER_DROP},
        {"name": "auto_cross_layer", "k_policy": "auto", "c_policy": "auto", "signal": CROSS_LAYER_PROPAGATION},
        {"name": "auto_marginal_per_k", "k_policy": "auto", "c_policy": "auto", "signal": MARGINAL_QUALITY_PER_K},
        {"name": "auto_marginal_per_latency", "k_policy": "auto", "c_policy": "auto", "signal": MARGINAL_QUALITY_PER_LATENCY},
    ]
    return {
        "calibration_source": TRAIN_CORPUS_V2,
        "dev_test_protocol": "freeze before run; identical held-out evaluation; no calibration on dev/test; sealed test untouched",
        "shared_config": shared,
        "arms": arms,
        "quality_metrics": ["attention_output_rel_l2", "delta_nll", "ppl", "bootstrap_ci95", "needle_accuracy", "delta_nll_per_mean_k"],
        "latency_metrics": ["ttft_ms", "tpot_ms", "prefill_ms", "e2e_ms", "tokens_per_sec", "marginal_latency_per_k", "marginal_latency_per_c"],
        "memory_metrics": ["main_kv_bytes", "indexer_bytes", "quant_metadata_bytes", "sink_residual_bytes", "gdn_state_bytes", "splitk_workspace_bytes", "peak_allocated_bytes", "peak_reserved_bytes", "cuda_graph_bytes"],
        "failure_rules": ["no silent fallback", "no dual BF16 retention for KIVI", "no post-hoc exclusion", "no post-hoc threshold change", "checkpoint output restore", "timeout abort"],
    }


# Short aliases for callers / tests.
CalibrationCurve = LayerCurve
LeaderCCurve = CCurve
calibrate_layer_wise_budget = calibrate_layerwise_budget
calibrate_budget = calibrate_layerwise_budget
score_candidate_signals = score_layers
pareto_front = pareto_frontier
exhaustive_reference = exhaustive_search_reference
dp_reference = dynamic_programming_reference
milp_reference = integer_optimization_reference
joint_kc_exhaustive = exhaustive_joint_kc_reference
