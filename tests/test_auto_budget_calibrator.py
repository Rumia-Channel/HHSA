from __future__ import annotations

import json
from pathlib import Path

import pytest

from hhsa.core.auto_budget_calibrator import (
    CANDIDATE_SIGNALS,
    TRAIN_CORPUS_V2,
    CCurve,
    LayerCurve,
    calibrate_layerwise_budget,
    marginal_gains,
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
