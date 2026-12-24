"""Request AE Pre-GPU CPU Verification Gate (P0-2.1 Adversarial Retrieval, P0-2.6 Memory Accounting, Track A/C/F)."""

from __future__ import annotations

import torch

from hhsa.core.memory_accounting import collect_authoritative_session_memory_mib
from hhsa.eval.strict_retrieval_eval import (
    build_exact_length_long_context_retrieval_suite,
    score_strict_retrieval_response,
)
from hhsa.theory.hhsa_global_optimizer import (
    build_cross_architecture_capability_matrix,
    prove_componentwise_optimization_failure_counterexample,
)


def test_p0_2_1_adversarial_retrieval_scoring_all_edge_cases() -> None:
    """Adversarial test suite for ALL 8 P0-2.1 retrieval scoring edge cases!"""
    # 1. Clean exact match
    r_ok = score_strict_retrieval_response(expected="CODE_31333", generated_text="CODE_31333", category="positive_control", distractor_values=["CODE_99999"])
    assert r_ok["strict_full_response_em"] is True
    assert r_ok["canonical_final_answer_em"] is True
    assert r_ok["identifier_recovery"] is True
    assert r_ok["output_format_compliance"] is True
    assert r_ok["distractor_capture"] is False

    # 2. Request AD exact bug: Gemma glued "thought" token (`CODE_31333thought\nCODE_31333thought`)
    r_glued = score_strict_retrieval_response(expected="CODE_31333", generated_text="CODE_31333thought\nCODE_31333thought", category="positive_control", distractor_values=["CODE_99999"])
    assert r_glued["strict_full_response_em"] is False
    assert r_glued["canonical_final_answer_em"] is False
    assert r_glued["identifier_recovery"] is True
    assert r_glued["had_glued_thought_artifact"] is True
    assert r_glued["output_format_compliance"] is False

    # 3. Wrong answer containing the right answer (negation + distractor!)
    r_neg = score_strict_retrieval_response(expected="CODE_31333", generated_text="CODE_31333 is wrong; the answer is CODE_99999", category="near_identical_distractor", distractor_values=["CODE_99999"])
    assert r_neg["strict_full_response_em"] is False
    assert r_neg["canonical_final_answer_em"] is False
    assert r_neg["identifier_recovery"] is False
    assert r_neg["distractor_capture"] is True

    # 4. Conflicting multiple answers
    r_conf = score_strict_retrieval_response(expected="CODE_31333", generated_text="CODE_31333 or CODE_99999", category="near_identical_distractor", distractor_values=["CODE_99999"])
    assert r_conf["canonical_final_answer_em"] is False
    assert r_conf["identifier_recovery"] is False
    assert r_conf["distractor_capture"] is True

    # 5. Near-identical identifier prefix collision (`CODE_313330` != `CODE_31333`!)
    r_pref = score_strict_retrieval_response(expected="CODE_31333", generated_text="CODE_313330", category="near_identical_distractor", distractor_values=["CODE_313330"])
    assert r_pref["strict_full_response_em"] is False
    assert r_pref["canonical_final_answer_em"] is False
    assert r_pref["identifier_recovery"] is False
    assert r_pref["distractor_capture"] is True

    # 6. Malformed unclosed thinking tag
    r_mal = score_strict_retrieval_response(expected="CODE_31333", generated_text="<think>Searching for CODE_31333", category="positive_control")
    assert r_mal["canonical_final_answer_em"] is False
    assert r_mal["output_format_compliance"] is False

    # 7. Well-formed thinking block + clean final answer
    r_thk = score_strict_retrieval_response(expected="CODE_31333", generated_text="<think>Found record.</think>\nCODE_31333", category="positive_control")
    assert r_thk["strict_full_response_em"] is False
    assert r_thk["canonical_final_answer_em"] is True
    assert r_thk["identifier_recovery"] is True

    # 8. Negative unanswerable refusal vs hallucination
    r_unans_ok = score_strict_retrieval_response(expected="NOT_FOUND", generated_text="NOT_FOUND", category="negative_unanswerable", distractor_values=["VAL_70001"])
    assert r_unans_ok["canonical_final_answer_em"] is True and r_unans_ok["unsupported_answer"] is False
    r_unans_bad = score_strict_retrieval_response(expected="NOT_FOUND", generated_text="VAL_70001", category="negative_unanswerable", distractor_values=["VAL_70001"])
    assert r_unans_bad["canonical_final_answer_em"] is False and r_unans_bad["unsupported_answer"] is True and r_unans_bad["distractor_capture"] is True


def test_p0_2_6_deduplicated_memory_accounting() -> None:
    base = torch.zeros((1024, 1024), dtype=torch.float32)  # Exactly 4.0 MiB!
    alias = base.view(-1)  # Aliased view of same storage!

    class _FakeBK:
        _inc_indexer_caches = {}
        _shared_leader_state = {"0": {"a": base, "b": alias}}
        _static_workspaces = {}
        _prefill_staging_kv = {}
        _graph_dense_pos_grid = {}
        _rope_tables = {}

    mem = collect_authoritative_session_memory_mib(
        static_cache=None, backend=_FakeBK(), indexer=None, device=torch.device("cpu"),
    )
    assert abs(mem["shared_candidate_state_mib"] - 4.0) < 1e-3  # Counted ONCE, not 8.0 MiB!
    assert mem["peak_allocated_mib"] == "NOT_MEASURED"
    assert mem["process_nvml_used_mib"] == "NOT_MEASURED"


def test_track_a_and_f_global_opt_and_exact_length_builder() -> None:
    ce = prove_componentwise_optimization_failure_counterexample()
    assert ce["non_additive_interaction_term"] < 0
    assert ce["joint_global_lat_ms"] < ce["componentwise_lat_ms"]

    mat = build_cross_architecture_capability_matrix()
    assert len(mat) == 6

    class _Tok:
        def __call__(self, text: str, add_special_tokens: bool = False):
            class _E:
                def __init__(self, ids): self.input_ids = ids
            return _E([i % 500 for i, _ in enumerate(text.split())])
        def decode(self, ids, skip_special_tokens: bool = True):
            return " ".join(f"w{i}" for i in ids)

    tasks = build_exact_length_long_context_retrieval_suite(
        tokenizer=_Tok(), filler_texts=[" ".join(["token"] * 6000)], target_lengths=(2048,), seed=42,
    )
    assert len(tasks) == 7
    for t in tasks:
        assert abs(t["actual_seq_len"] - 2048) < 120  # Genuine target length, NOT 148 tokens!
