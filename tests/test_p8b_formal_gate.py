"""Pure-Python CPU tests for Phase 8B formal Gate evaluator (`p8b_formal_gate.py`)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from hhsa.eval import p8b_formal_gate as fg


def _nll_records(arm_id: str, kind: str, doc_deltas: dict[str, float], n_tokens: int = 4) -> list[dict]:
    out = []
    for doc_id, delta in doc_deltas.items():
        ref_base = 2.0
        per_tok = [ref_base + delta + 0.001 * i for i in range(n_tokens)] if kind == "hhsa" else [
            ref_base + 0.001 * i for i in range(n_tokens)
        ]
        out.append({
            "doc_id": doc_id,
            "per_token_nll": per_tok,
            "mean_nll": sum(per_tok) / len(per_tok),
            "prompt_token_ids_sha256": "same",
            "continuation_token_ids_sha256": "same",
        })
    return out


def _retrieval_records(arm_id: str, trial_ids: list[str], correct: set[str]) -> list[dict]:
    return [
        {
            "trial_id": tid,
            "sample_id": tid,
            "exact_match": tid in correct,
            "score": {"exact_match": tid in correct},
        }
        for tid in trial_ids
    ]


def test_parse_budget_specs_and_build_arms():
    assert fg.parse_budget_specs(["2048:8192", "4096:16384"]) == [(2048, 8192), (4096, 16384)]
    assert fg.parse_budget_specs(k_tokens=[2048, 4096]) == [(2048, 8192), (4096, 16384)]
    with pytest.raises(ValueError):
        fg.parse_budget_specs(["2048"])
    with pytest.raises(ValueError):
        fg.parse_budget_specs(["4096:2048"])
    arms = fg.build_arms([(2048, 8192), (4096, 16384)])
    assert arms[0].arm_id == "dense_native_bf16" and arms[0].kind == "dense"
    assert [a.arm_id for a in arms[1:]] == ["hhsa_g4_k2048_c8192", "hhsa_g4_k4096_c16384"]
    assert arms[1].follower_map() == {11: 7, 19: 15, 23: 15, 31: 27}


def test_pure_paired_delta_stats_and_ci():
    deltas = {"b0": 0.01, "b1": 0.02, "b2": 0.03, "b3": 0.04, "b4": 0.05}
    cand = {k: [2.0 + v, 2.0 + v] for k, v in deltas.items()}
    ref = {k: [2.0, 2.0] for k in deltas}
    stats = fg._compute_book_level_paired_delta_stats_pure(
        cand, ref, n_bootstrap=2000, bootstrap_seed=7
    )
    assert stats["n_books"] == 5
    assert math.isclose(stats["mean_delta"], 0.03, rel_tol=1e-6)
    assert stats["book_paired_t_ci95"][0] < 0.03 < stats["book_paired_t_ci95"][1]
    mi = fg.compute_book_level_paired_delta_stats(cand, ref, n_bootstrap=500, pure=True)
    assert mi["mean_delta"] == stats["mean_delta"]


def test_aggregate_and_gate_pass_fail_and_incomplete():
    arms = fg.build_arms([(2048, 8192)])
    dense_id, hhsa_id = arms[0].arm_id, arms[1].arm_id
    books = ["d0", "d1", "d2", "d3", "d4"]
    trials = ["t0", "t1", "t2", "t3", "t4"]
    dense_nll = _nll_records(dense_id, "dense", {b: 0.0 for b in books})
    hhsa_nll = _nll_records(hhsa_id, "hhsa", {b: 0.005 for b in books})
    nll_agg = fg.aggregate_paired_nll(
        {dense_id: dense_nll, hhsa_id: hhsa_nll}, arms, n_bootstrap=500, pure_stats=True
    )
    dense_ret = _retrieval_records(dense_id, trials, set(trials))
    hhsa_ret = _retrieval_records(hhsa_id, trials, set(trials) - {"t4"})
    ret_agg = fg.aggregate_retrieval(
        {dense_id: dense_ret, hhsa_id: hhsa_ret}, arms, planned_trial_ids=trials
    )
    gate = fg.evaluate_gate_for_length(
        length=16384,
        arms=arms,
        nll_agg=nll_agg,
        ret_agg=ret_agg,
        planned_book_ids=books,
        planned_trial_ids=trials,
    )
    arm_gate = gate["arm_gate_results"][hhsa_id]
    assert arm_gate["checks"]["paired_nll_complete"] is True
    assert arm_gate["checks"]["dnll_mean_le_threshold"] is True
    assert arm_gate["checks"]["retrieval_identifiable_drop_pp_le_threshold"] is False
    assert arm_gate["passed"] is False and gate["passed"] is False

    # Same retrieval as dense -> passes
    hhsa_ret_same = _retrieval_records(hhsa_id, trials, set(trials))
    ret_agg2 = fg.aggregate_retrieval(
        {dense_id: dense_ret, hhsa_id: hhsa_ret_same}, arms, planned_trial_ids=trials
    )
    gate2 = fg.evaluate_gate_for_length(
        length=16384, arms=arms, nll_agg=nll_agg, ret_agg=ret_agg2,
        planned_book_ids=books, planned_trial_ids=trials,
    )
    assert gate2["passed"] is True and gate2["selected_arm_id"] == hhsa_id

    # Missing books -> incomplete, not silently passed
    gate3 = fg.evaluate_gate_for_length(
        length=16384, arms=arms, nll_agg=nll_agg, ret_agg=ret_agg2,
        planned_book_ids=books + ["d_missing"], planned_trial_ids=trials,
    )
    assert gate3["passed"] is False and gate3["length_complete"] is False


def test_needle_prompt_and_trial_specs_pure_python():
    class FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False):
            return [ord(c) % 97 + 1 for c in text]

    tok = FakeTokenizer()
    filler = [[i % 50 + 1 for i in range(1000)] for _ in range(3)]
    sample = fg.build_needle_passkey_sample(
        tok, filler, seq_len=512, depth=0.5, seed=123, sample_idx=0
    )
    assert len(sample.prompt_ids) == 512
    assert len(sample.expected_values) == 1 and sample.expected_values[0].isdigit()
    assert sample.metadata["task_origin"] == fg.RETRIEVAL_TASK_ORIGIN
    specs = fg.build_retrieval_trial_specs(seq_len=512, n_trials=4, depths=[0.1, 0.5, 0.9])
    assert [s["depth"] for s in specs] == [0.1, 0.5, 0.9, 0.1]
    assert len({s["trial_id"] for s in specs}) == 4
    assert fg.sha256_token_ids([1, 2, 3]) == fg.sha256_token_ids([1, 2, 3])


def test_parse_layer_int_map_pure_python():
    assert fg.parse_layer_int_map(None) == {}
    assert fg.parse_layer_int_map([]) == {}
    assert fg.parse_layer_int_map(["7:8192"]) == {7: 8192}
    assert fg.parse_layer_int_map(["11:16384", "7:8192"]) == {11: 16384, 7: 8192}
    for bad in (["7"], ["x:8192"], ["7:x"], ["-1:8192"], ["7:0"], ["7:8192", "7:4096"]):
        try:
            fg.parse_layer_int_map(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")


def test_arg_parser_layer_overrides_and_clamp():
    parser = fg.build_arg_parser()
    args = parser.parse_args(
        [
            "--out-dir",
            "/tmp/out",
            "--leader-rel-dist-clamp",
            "7:8192",
            "--layer-k-override",
            "3:2048",
            "27:8192",
            "31:8192",
            "--layer-c-override",
            "27:32768",
            "--rerank-followers",
            "11",
            "23",
        ]
    )
    assert fg.parse_layer_int_map(args.leader_rel_dist_clamp) == {7: 8192}
    assert fg.parse_layer_int_map(args.layer_k_override) == {3: 2048, 27: 8192, 31: 8192}
    assert fg.parse_layer_int_map(args.layer_c_override) == {27: 32768}
    assert args.rerank_followers == [11, 23]
