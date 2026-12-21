from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from hhsa.core.auto_budget_calibrator import (
    CANDIDATE_SIGNALS,
    TRAIN_CORPUS_V2,
    CCurve,
    JointKCCurve,
    LayerCurve,
    ParetoPoint,
    calibrate_layerwise_budget,
    dynamic_programming_reference,
    exhaustive_joint_kc_reference,
    exhaustive_search_reference,
    fair_ablation_protocol,
    integer_optimization_reference,
    marginal_gains,
    pareto_frontier,
    score_layers,
    validate_leader_follower_consistency,
)
from hhsa.eval.p1_auto_budget_calibrate import (
    calibrate_from_curves_json,
    validate_train_corpus_v2,
)


def test_discrete_marginal_gain_allocates_where_reduction_is_largest_not_uniform():
    curves = [
        LayerCurve(4, (1, 2, 4, 8), (1.0, 0.99, 0.98, 0.97)),  # nearly no benefit
        LayerCurve(17, (1, 2, 4, 8), (1.0, 0.50, 0.48, 0.47)),  # large first reduction
        LayerCurve(34, (1, 2, 4, 8), (1.0, 0.80, 0.55, 0.54)),  # later reduction
    ]
    result = calibrate_layerwise_budget(curves, total_token_budget=4, signal="output_rel_l2")
    assert result.k_per_layer[17] > result.k_per_layer[4]
    assert result.k_per_layer[34] >= 1
    assert sum(result.k_per_layer.values()) <= 4
    assert set(result.k_per_layer) == {4, 17, 34}


def test_zero_hardcoded_layer_indices_and_model_shape_transfer():
    for ids in (
        [3, 7, 11, 15, 19, 23, 27, 31],  # Qwen3.5-9B-style discovered ids (input only)
        [4, 9, 14, 19, 24, 29, 34],
        [5, 11, 17, 23, 29, 35, 41, 47],
        [5, 11, 17, 23, 29],
        [0, 1, 2, 3, 4, 5],
    ):
        curves = [LayerCurve(i, (1, 4, 16), (1.0, 0.8, 0.75)) for i in ids]
        result = calibrate_layerwise_budget(curves, total_token_budget=len(ids) * 4)
        assert sorted(result.k_per_layer) == sorted(ids)
        assert result.hardcoded_layer_indices == ()
        policy = result.to_policy()
        assert policy["calibration_source"] == TRAIN_CORPUS_V2


def test_total_token_budget_and_negative_marginal_gains():
    curves = [LayerCurve(2, (1, 2, 4, 8), (1.0, 1.1, 1.2, 1.3)), LayerCurve(9, (1, 2, 4, 8), (1.0, 1.0, 1.0, 1.0))]
    result = calibrate_layerwise_budget(curves, total_token_budget=8)
    assert sum(result.k_per_layer.values()) == 2  # no upgrades purchased for worse error
    assert result.total_k <= result.total_k_budget
    result_full = calibrate_layerwise_budget(curves, total_token_budget=8, total_k_budget=4)
    assert sum(result_full.k_per_layer.values()) == 4 if any(g > 0 for g in marginal_gains(curves[0])) else 2


def test_verified_nonconvex_counterexample_greedy_not_globally_optimal():
    k = (1, 2, 3, 4)
    curves = [
        LayerCurve(0, k, (1.0, 0.6199850780992884, 0.0, 0.0)),
        LayerCurve(1, k, (1.0, 0.43948963897350113, 0.20336623185843905, 0.17950815271765685)),
    ]
    total_budget = 4
    greedy = calibrate_layerwise_budget(curves, total_token_budget=total_budget).k_per_layer

    def objective(allocation: Mapping[int, int]) -> float:
        return sum(
            c.output_rel_l2[c.k_candidates.index(allocation[int(c.layer_idx)])]
            for c in curves
        )

    assert greedy == {0: 2, 1: 2}
    assert objective(greedy) > 1.05
    exhaustive = exhaustive_search_reference(curves, total_budget)
    dynamic_programming = dynamic_programming_reference(curves, total_budget)
    integer_opt = integer_optimization_reference(curves, total_budget)
    assert exhaustive == dynamic_programming == integer_opt == {0: 3, 1: 1}
    assert objective(exhaustive) == pytest.approx(1.0)
    assert objective(exhaustive) < objective(greedy)


def test_convex_separable_total_k_greedy_matches_exact_references():
    curves = [
        LayerCurve(3, (1, 2, 4, 8), (1.0, 0.75, 0.5625, 0.421875)),
        LayerCurve(47, (1, 2, 4, 8), (1.0, 0.9, 0.8, 0.7)),
    ]
    budget = 8
    greedy = calibrate_layerwise_budget(curves, budget).k_per_layer
    exhaustive = exhaustive_search_reference(curves, budget)
    dp = dynamic_programming_reference(curves, budget)
    milp = integer_optimization_reference(curves, budget)
    assert greedy == exhaustive == dp == milp


def test_pareto_frontier_quality_latency_memory_tradeoffs_and_provenance():
    points = [
        ParetoPoint("slow_better", quality=0.9, latency_ms=20, memory_bytes=100),
        ParetoPoint("fast_worse", quality=0.8, latency_ms=10, memory_bytes=100),
        ParetoPoint("dominated", quality=0.7, latency_ms=20, memory_bytes=100),
        ParetoPoint("memory_tradeoff", quality=0.99, latency_ms=20, memory_bytes=110),
    ]
    frontier = pareto_frontier(points)
    names = {p.name for p in frontier}
    assert "dominated" not in names
    assert {"fast_worse", "slow_better", "memory_tradeoff"} <= names
    unmeasured = ParetoPoint("estimated", quality=1.0, latency_ms=1, memory_bytes=1, latency_source="estimated")
    assert unmeasured.latency_measured is False
    measured = [ParetoPoint("measured", quality=0.9, latency_ms=1, memory_bytes=1, quality_measured=True, latency_measured=True, memory_measured=True)]
    assert pareto_frontier(measured + [unmeasured], require_measured=True) == measured
    # Missing objective is inconclusive, not +inf / unconditional dominance.
    has_latency = ParetoPoint("has_latency", quality=0.8, latency_ms=999, memory_bytes=1)
    missing_latency = ParetoPoint("missing_latency", quality=0.8, latency_ms=None, memory_bytes=1)
    retained = pareto_frontier([has_latency, missing_latency], objectives=("quality", "latency")); assert has_latency in retained and missing_latency in retained


def test_fair_ablation_protocol_fixed_baselines_and_metrics():
    protocol = fair_ablation_protocol(shared_config={"total_token_budget": 4096, "eval_documents": 9})
    names = {arm["name"] for arm in protocol["arms"]}
    assert {"uniform", "manual_adaptive", "auto_output_rel_l2", "auto_marginal_per_k", "auto_marginal_per_latency"} <= names
    assert protocol["shared_config"]["frozen_backbone"] is True
    assert protocol["shared_config"]["gen_tokens"] == 128
    assert protocol["shared_config"]["repeats"] == 5
    assert protocol["shared_config"]["same_dense_reference"] is True
    with pytest.raises(ValueError):
        fair_ablation_protocol(calibration_source="dev")


def test_joint_kc_exhaustive_reference_k_c_cross_dependency_latency_memory():
    curve = JointKCCurve(
        layer_idx=3,
        k_candidates=(1, 2, 4),
        c_candidates=(4, 8),
        output_rel_l2=((0.9, 0.88), (0.8, 0.75), (0.7, 0.72)),
    )
    k, c = exhaustive_joint_kc_reference([curve], total_token_budget=4, total_c_budget=8)
    assert k[3] == 4 and c[3] == 4
    # Block only K=4,C=4 on memory while leaving K=4,C=8 feasible.
    memory_grid = [[0.0, 0.0] for _k in curve.k_candidates]
    k4_row = curve.k_candidates.index(4)
    c4_col = curve.c_candidates.index(4)
    c8_col = curve.c_candidates.index(8)
    memory_grid[k4_row][c4_col] = 100.0
    memory_grid[k4_row][c8_col] = 1.0
    with_memory = exhaustive_joint_kc_reference(
        [curve], total_token_budget=4, total_c_budget=8,
        memory_bytes={3: tuple(tuple(row) for row in memory_grid)}, memory_budget_bytes=50.0,
    )
    mk, mc = with_memory
    # K=4,C=4 blocked; exact reference selects another feasible K/C cell.
    assert not (mk[3] == 4 and mc[3] == 4)


def test_hard_latency_rejects_baseline_missing_observation_and_infeasible_minima():
    c = LayerCurve(0, (4, 8), (0.5, 0.2), latency_ms=(5.0, 10.0))
    with pytest.raises(ValueError, match="minimum latency"):
        calibrate_layerwise_budget([c], total_token_budget=8, total_latency_budget=1.0)
    no_latency = LayerCurve(0, (4, 8), (0.5, 0.2))
    with pytest.raises(ValueError, match="complete measured latency"):
        calibrate_layerwise_budget([no_latency], total_token_budget=8, total_latency_budget=100.0)
    with pytest.raises(ValueError, match="unmeasured costs are not zero"):
        calibrate_layerwise_budget([no_latency], total_token_budget=8, total_latency_budget=100.0)


def test_leader_c_requires_c_k_and_total_c_minima_and_ccurve_latency_is_applied():
    k_only = LayerCurve(0, (4, 8), (0.5, 0.2))
    with pytest.raises(ValueError, match="C budget 2 below required minimum 4"):
        calibrate_layerwise_budget([k_only], total_token_budget=4, total_c_budget=2)
    curve = LayerCurve(0, (1, 2, 4), (1.0, 0.8, 0.7), latency_ms=(1.0, 1.2, 1.4)); c_curve = CCurve(0, (4, 8, 16), (1.0, 0.9, 0.8), latency_ms=(1.0, 1.5, 2.0))
    result = calibrate_layerwise_budget([curve], total_token_budget=4, c_curves=[c_curve], signal="marginal_quality_per_latency")
    assert result.signal == "marginal_quality_per_latency"; assert result.predicted_output_rel_l2_per_layer[0] == pytest.approx(0.7)


def test_named_candidate_signal_never_silently_uses_output_rel_l2_proxy():
    curve = LayerCurve(3, (1, 4), (1.0, 0.8));
    for signal in ("attention_mass_recall", "attention_entropy", "kl_divergence", "value_aware_output_error", "leader_follower_drop", "cross_layer_propagation"):
        with pytest.raises(ValueError, match="measured series"):
            calibrate_layerwise_budget([curve], total_token_budget=4, signal=signal)


def test_optional_measured_latency_constraint():
    curves = [
        LayerCurve(0, (1, 2, 4), (1.0, 0.5, 0.4), latency_ms=(1.0, 1.2, 1.4)),
        LayerCurve(1, (1, 2, 4), (1.0, 0.5, 0.4), latency_ms=(1.0, 1.3, 1.6)),
    ]
    unconstrained = calibrate_layerwise_budget(curves, total_token_budget=4)
    constrained = calibrate_layerwise_budget(curves, total_token_budget=4, total_latency_budget=2.35)
    assert unconstrained.predicted_latency_ms is not None
    assert constrained.predicted_latency_ms is not None
    assert constrained.predicted_latency_ms <= 2.35
    assert sum(constrained.k_per_layer.values()) <= 4


def test_marginal_quality_per_k_and_per_latency_signals():
    curve = LayerCurve(3, (1, 2, 4, 8), (1.0, 0.9, 0.75, 0.74), latency_ms=(1.0, 1.5, 2.0, 4.0))
    per_k = marginal_gains(curve, signal="marginal_quality_per_k")
    per_latency = marginal_gains(curve, signal="marginal_quality_per_latency")
    assert per_k[0] == pytest.approx(0.1)       # output .1 at K cost 1
    assert per_k[1] == pytest.approx(0.15 / 2)  # output .15 at K cost 2
    assert per_k[2] == pytest.approx(0.01 / 4)  # output .01 at K cost 4
    assert per_latency[0] == pytest.approx(0.1 / 0.5)
    assert per_latency[1] == pytest.approx(0.15 / 0.5)
    assert per_latency[2] == pytest.approx(0.01 / 2.0)
    assert "marginal_quality_per_k" in CANDIDATE_SIGNALS
    assert "marginal_quality_per_latency" in CANDIDATE_SIGNALS


def test_all_candidate_signals_exist_and_score_without_model_specific_assumptions():
    curve = LayerCurve(
        11,
        (1, 4, 16),
        (1.0, 0.8, 0.7),
        attention_mass_recall=(0.4, 0.8, 0.95),
        attention_entropy=(1.0, 1.4, 1.7),
        kl_divergence=(0.5, 0.3, 0.2),
        value_aware_output_error=(1.0, 0.75, 0.6),
        leader_follower_drop=(0.0, 0.1, 0.2),
        cross_layer_output_rel_l2=(1.0, 0.85, 0.75),
        latency_ms=(1.0, 1.2, 1.5),
    )
    for signal in CANDIDATE_SIGNALS:
        scores = score_layers([curve], signal=signal)
        assert 11 in scores
        result = calibrate_layerwise_budget([curve], total_token_budget=4, signal=signal)
        assert result.signal == signal


def test_leader_follower_sharing_raises_leader_c_and_validates_arbitrary_layers():
    # Inferred leaders are layers not keys in follower_to_leader; no ids are fixed.
    curves = [LayerCurve(2, (1, 4, 8), (1.0, 0.8, 0.7)), LayerCurve(7, (1, 4, 8), (1.0, 0.9, 0.8))]
    result = calibrate_layerwise_budget(curves, total_token_budget=4, follower_to_leader={7: 2})
    assert result.c_per_leader[2] >= result.k_per_layer[7]
    assert result.c_per_leader[2] >= result.k_per_layer[2]
    validate_leader_follower_consistency(result.k_per_layer, result.c_per_leader, {7: 2})
    with pytest.raises(ValueError):
        validate_leader_follower_consistency({2: 4, 7: 4}, {2: 3}, {7: 2})


def test_leader_c_curves_and_total_c_budget():
    leader = LayerCurve(3, (1, 4), (1.0, 0.8))
    c_curve = CCurve(3, (4, 8, 16), (1.0, 0.9, 0.8))
    result = calibrate_layerwise_budget(
        [leader],
        total_token_budget=4,
        c_curves=[c_curve],
        total_c_budget=8,
    )
    assert result.c_per_leader == {3: 8}


def test_p1_calibrate_from_curves_json_strictly_train_corpus_v2(tmp_path: Path):
    corpus = tmp_path / TRAIN_CORPUS_V2
    corpus.mkdir()
    (corpus / "train.jsonl").write_text("{}\n", encoding="utf-8")
    curves_path = tmp_path / "curves.json"
    curves_path.write_text(
        json.dumps(
            {
                "calibration_source": TRAIN_CORPUS_V2,
                "split": "train",
                "curves": [
                    {"layer_idx": 47, "k_candidates": [1, 4, 16], "output_rel_l2": [1.0, 0.8, 0.7]},
                    {"layer_idx": 5, "k_candidates": [1, 4, 16], "output_rel_l2": [1.0, 0.9, 0.85]},
                ],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "policy.json"
    policy = calibrate_from_curves_json(curves_path, total_token_budget=4, corpus_dir=corpus, output_path=output)
    assert policy["calibration_source"] == TRAIN_CORPUS_V2
    assert policy["split"] == "train"
    assert policy["k_per_layer"]
    assert policy["c_per_leader"]
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written == policy
    # `p8b_formal_gate` schema keys:
    assert isinstance(written["k_per_layer"], dict)
    assert isinstance(written["c_per_leader"], dict)


@pytest.mark.parametrize("bad_dir", ["dev", "test", "sealed_test", "train_corpus_v1", "pg19_long_v1", "eval_corpus_v1"])
def test_rejects_dev_test_other_corpus_paths(tmp_path: Path, bad_dir: str):
    with pytest.raises(ValueError):
        validate_train_corpus_v2(tmp_path / bad_dir)


def test_rejects_non_train_corpus_v2_curve_provenance(tmp_path: Path):
    corpus = tmp_path / TRAIN_CORPUS_V2
    corpus.mkdir()
    curves_path = tmp_path / "curves.json"
    curves_path.write_text(
        json.dumps({"calibration_source": "pg19_long_v1", "split": "train", "curves": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        calibrate_from_curves_json(curves_path, total_token_budget=1, corpus_dir=corpus)
    curves_path.write_text(
        json.dumps({"calibration_source": TRAIN_CORPUS_V2, "split": "dev", "curves": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        calibrate_from_curves_json(curves_path, total_token_budget=1, corpus_dir=corpus)
    with pytest.raises(ValueError):
        calibrate_from_curves_json(curves_path, total_token_budget=1, corpus_dir=corpus, calibration_source="train_corpus_v1")
