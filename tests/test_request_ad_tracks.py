"""Request AD Pre-GPU CPU Verification Gate (P0-2.1..2.4, Track A, Track B CSA2, Track C §5.4)."""

from __future__ import annotations

import json
import pytest
import torch

from hhsa.core.artifact_store import write_immutable_unit_json
from hhsa.theory.global_design_space import (
    SYSTEM_CONFIG_REGISTRY,
    compute_pareto_frontier,
    discover_optimal_layer_topology,
)
from hhsa.theory.request_ad_training_and_retrieval import (
    build_language_stratified_length_pools,
    build_validated_chat_retrieval_suite,
    make_paired_seed_init_and_order,
    score_generated_retrieval_response,
)


def test_p0_2_1_language_stratified_length_pools_strict_balance() -> None:
    """Guarantees identical language distribution inside EVERY sequence length & zero family reuse!"""
    tok_fn = lambda s: list(range(len(s.split())))
    docs = {
        "en": [{"doc_id": f"en_{i}", "group_id": f"g_en_{i}", "text": " ".join(["w"] * 120)} for i in range(6)],
        "ja": [{"doc_id": f"ja_{i}", "group_id": f"g_ja_{i}", "text": " ".join(["w"] * 120)} for i in range(6)],
        "code": [{"doc_id": f"co_{i}", "group_id": f"g_co_{i}", "text": " ".join(["w"] * 120)} for i in range(6)],
    }
    out = build_language_stratified_length_pools(
        docs_by_language=docs, tokenize_fn=tok_fn, lengths=(32, 64, 96), per_lang_per_length=2, seed=42,
    )
    assert out["all_lengths_language_balanced"] is True
    assert out["total_unique_families"] == 18
    for L in ("32", "64", "96"):
        assert out["lang_counts_by_length"][L] == {"code": 2, "en": 2, "ja": 2}
    # Verify all 18 group_ids are strictly disjoint across lengths
    gids = [r["group_id"] for arr in out["pools"].values() for r in arr]
    assert len(gids) == len(set(gids)) == 18


def test_p0_2_2_genuine_multi_seed_distinct_init_and_order() -> None:
    s1 = make_paired_seed_init_and_order(seed=101, full_layers=[5, 29], hidden_size=32, d_idx=8, block_size=4, backbone_fp="fp", num_docs=6, num_steps=24)
    s2 = make_paired_seed_init_and_order(seed=202, full_layers=[5, 29], hidden_size=32, d_idx=8, block_size=4, backbone_fp="fp", num_docs=6, num_steps=24)
    s1_dup = make_paired_seed_init_and_order(seed=101, full_layers=[5, 29], hidden_size=32, d_idx=8, block_size=4, backbone_fp="fp", num_docs=6, num_steps=24)
    assert s1["init_sha256"] != s2["init_sha256"]
    assert s1["order_sha256"] != s2["order_sha256"]
    assert s1["init_sha256"] == s1_dup["init_sha256"]
    assert s1["step_doc_order"] == s1_dup["step_doc_order"]


def test_p0_2_3_immutable_append_safe_artifact_store(tmp_path) -> None:
    p1 = write_immutable_unit_json(tmp_path, exp_id="p3_graph", context_len=32768, arm_id="P32", payload={"v": 1})
    p2 = write_immutable_unit_json(tmp_path, exp_id="p3_graph", context_len=32768, arm_id="P32", payload={"v": 2})
    assert p1 != p2 and p1.exists() and p2.exists()
    assert json.loads(p1.read_text())["v"] == 1
    assert json.loads(p2.read_text())["v"] == 2
    lines = (tmp_path / "manifest_ledger.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2


def test_track_a_and_b_pareto_and_causal_topology_discovery() -> None:
    assert len(SYSTEM_CONFIG_REGISTRY) == 11
    pts = [
        {"id": "A", "error": 0.1, "latency_ms": 2.0, "kv_mib": 100.0},
        {"id": "B", "error": 0.2, "latency_ms": 1.0, "kv_mib": 50.0},
        {"id": "C_dom", "error": 0.3, "latency_ms": 2.5, "kv_mib": 110.0},
    ]
    pf = compute_pareto_frontier(pts)
    assert set(pf["pareto_optimal_ids"]) == {"A", "B"}
    assert "C_dom" in pf["dominated_by"]

    # Causal topology discovery: follower MUST have leader < follower!
    topo = discover_optimal_layer_topology(
        layers=[5, 17, 29, 47],
        own_err_by_layer={5: 0.3, 17: 0.35, 29: 0.32, 47: 0.28},
        l3_err_by_pair={(5, 17): 0.31, (5, 29): 0.33, (5, 47): 0.27, (17, 29): 0.34, (17, 47): 0.30, (29, 47): 0.29},
        l1_err_by_pair={(5, 17): 0.40, (5, 29): 0.42, (5, 47): 0.38, (17, 29): 0.41, (17, 47): 0.39, (29, 47): 0.37},
        dense_err_by_layer={5: 0.0, 17: 0.0, 29: 0.0, 47: 0.0},
        max_total_latency_ms=1.70,
    )
    sp = topo["best_sparse_only_csa2"]
    assert sp is not None and sp["total_routing_ms"] <= 1.70 + 1e-6
    for f, l in sp["follower_to_leader"].items():
        assert int(l) < int(f)


def test_track_c_validated_chat_retrieval_suite_and_scoring() -> None:
    class _FakeChatTok:
        chat_template = "dummy"
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
            return f"<user>\n{msgs[0]['content']}\n</user>\n<assistant>\n"
        def __call__(self, text: str, add_special_tokens=False, return_offsets_mapping=False):
            ids, offs, i = [], [], 0
            while i < len(text):
                while i < len(text) and text[i].isspace():
                    i += 1
                if i >= len(text):
                    break
                j = i
                while j < len(text) and not text[j].isspace():
                    j += 1
                ids.append(hash(text[i:j]) % 5000)
                offs.append((i, j))
                i = j
            return {"input_ids": ids, "offset_mapping": offs if return_offsets_mapping else None}

    suite = build_validated_chat_retrieval_suite(tokenizer=_FakeChatTok(), max_seq_len=4096, block_size=4, seed=777)
    assert len(suite) == 12
    cats = {t["category"] for t in suite}
    assert cats == {"positive_control", "near_identical_distractor", "negative_unanswerable", "two_hop_reasoning"}
    assert all(t["prompt_format_mode"] == "native_chat_template" for t in suite)
    assert all(t["question_intact_verified"] for t in suite)

    sc_ok = score_generated_retrieval_response(expected="VAL_55000", generated_text="VAL_55000.", category="near_identical_distractor")
    assert sc_ok["generated_exact_match"] is True and sc_ok["normalized_em"] is True
    sc_hal = score_generated_retrieval_response(expected="NOT_FOUND", generated_text="VAL_77001", category="negative_unanswerable")
    assert sc_hal["normalized_em"] is False and sc_hal["unsupported_answer"] is True
