"""Unit tests for GSM-Infinite evaluation, signal-preserving subsampling, and batched parity."""

from __future__ import annotations

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.hierarchical_indexer import HierarchicalConfig, HierarchicalSparseAttentionBackend
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.eval.gsm_infinite import (
    build_gsm_prompt_tokens,
    evaluate_gsm_cell,
    extract_medium_gt,
    partition_medium_sentences,
    partition_symbolic_clauses,
    score_medium_output,
    score_symbolic_output,
    solve_symbolic_clauses,
)
from hhsa.utils.batch_tuner import clear_probe_cache
from hhsa.utils.device import set_seed


class _CharTok:
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [((ord(ch) % 240) + 1) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(((i - 1) % 90) + 32) for i in ids)


def test_symbolic_solver_and_subsampling_invariance() -> None:
    tok = _CharTok()
    signal_clauses = [
        "assign V100 = 3.",
        "assign V101 = V100 + 1.",
        "assign V102 = V101.",
    ]
    distractor_clauses = [f"assign V{200 + i} = {i % 7}." for i in range(60)]
    problem = " ".join(distractor_clauses[:30] + signal_clauses + distractor_clauses[30:])
    solution = (
        "First, there are such direct assignment(s):\nV100 = 3;\n"
        "Derived variables are:\nV101 = 4;\nV102 = 4;\nANSWER:\nV101, V102\n"
    )
    answer_list = ["V101", "V102"]

    assert solve_symbolic_clauses(problem, 4) >= {"V101", "V102"}
    # Make distractors non-colliding with target_val=4 for exact test check
    distractor_clauses = [f"assign V{200 + i} = 9." for i in range(60)]
    problem = " ".join(distractor_clauses[:30] + signal_clauses + distractor_clauses[30:])
    assert solve_symbolic_clauses(problem, 4) == {"V101", "V102"}

    sig, dist, _ = partition_symbolic_clauses(problem, solution, answer_list)
    assert len(sig) == 3
    assert len(dist) == 60

    row = {"problem": problem, "solution": solution, "answer_q": 4, "answer_list": answer_list}
    shots = [row, row]
    p_ids, meta = build_gsm_prompt_tokens(
        subset="symbolic",
        row=row,
        shots=shots,
        tokenizer=tok,
        context_len=2048,
        max_new_tokens=64,
        reserve_extra_tokens=16,
        seed=42,
        item_idx=0,
    )
    assert len(p_ids) <= 2048 - (64 + 16)
    assert meta["subsampled"] is True


def test_medium_signal_partition_and_subsampling() -> None:
    tok = _CharTok()
    signal_sents = [
        "The number of adult fox in Cedar Valley equals 2.",
        "The number of adult bear in Maple Creek equals the total number of adult animals in Cedar Valley.",
    ]
    distractor_sents = [
        f"The number of adult tiger in Fake Basin {i} equals {i % 5}." for i in range(50)
    ]
    problem = " ".join(distractor_sents[:25] + signal_sents + distractor_sents[25:])
    question = "How many adult bear does Maple Creek have?"
    solution = (
        "Define adult fox in Cedar Valley as A; so A = 2. "
        "Define total number of adult animals in Cedar Valley as B; so B = A = 2. "
        "Define adult bear in Maple Creek as C; so C = B = 2. Answer: 2."
    )
    sig, dist, _ = partition_medium_sentences(problem, question, solution)
    assert len(sig) == 2
    assert len(dist) == 50

    row = {"problem": problem, "question": question, "solution": solution}
    shots = [row, row]
    p_ids, meta = build_gsm_prompt_tokens(
        subset="medium",
        row=row,
        shots=shots,
        tokenizer=tok,
        context_len=2048,
        max_new_tokens=64,
        reserve_extra_tokens=16,
        seed=42,
        item_idx=1,
        rule_header="Answer the questions below.",
    )
    assert len(p_ids) <= 2048 - (64 + 16)
    assert meta["expected_int"] == 2
    assert meta["subsampled"] is True


def test_scoring_parsers_edge_cases() -> None:
    assert score_symbolic_output("... ANSWER: V12, V04\n\n<context>", ["V04", "V12"]) == (
        True,
        1.0,
        ["V04", "V12"],
    )
    assert score_symbolic_output("... ANSWER: None\nQuestion: x", [])[0] is True
    assert score_symbolic_output("wrong text V99", ["V04"]) == (False, 0.0, ["V99"])

    assert extract_medium_gt("Define a as x; Answer: 14.") == 14
    assert score_medium_output("So x = 3 + 2 = 5. Answer: 5.\n\nProblem: next", 5) == (True, 5)
    assert score_medium_output(r"Therefore \boxed{12}.", 12) == (True, 12)
    assert score_medium_output("No clear format here", 7)[0] is False


def test_batched_gsm_cell_matches_b1_with_hierarchical_backend() -> None:
    set_seed(42)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        rope_theta=10000.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    adp = Qwen3Adapter(query_chunk_size=16)
    spec = adp.get_model_spec(model)
    bank = IndexerBank.from_model_spec(
        spec,
        IndexerConfig(
            num_q_heads=4,
            num_k_heads=1,
            head_dim=16,
            block_size=4,
            teacher_pool="sum",
            rope_theta=10000.0,
            partial_rotary_factor=0.5,
        ),
    )
    bank.eval()
    hcfg = HierarchicalConfig(
        group_size=4, candidate_budget=32, token_budget=8, mandatory_sink_blocks=1
    )
    backend = HierarchicalSparseAttentionBackend(bank, hcfg)
    adp.set_attention_backend(backend)
    adp.install(model)

    tok = _CharTok()
    rows = [
        {
            "problem": f"assign V{i} = {i + 1}.",
            "solution": f"V{i} = {i + 1}\nANSWER:\nV{i}\n",
            "answer_q": i + 1,
            "answer_list": [f"V{i}"],
        }
        for i in range(5)
    ]

    clear_probe_cache()
    res_b1 = evaluate_gsm_cell(
        model=model,
        tokenizer=tok,
        subset="symbolic",
        op=1,
        context_len=0,
        zero_rows=rows,
        eval_rows=rows[:3],
        shot_indices=[3, 4],
        num_examples=3,
        max_new_tokens=8,
        reserve_extra_tokens=4,
        seed=42,
        device=torch.device("cpu"),
        batch_size=1,
        adapter=adp,
        query_chunk_size=16,
    )
    assert adp.get_candidate_cache().memory_bytes() == 0  # type: ignore[union-attr]

    res_b3 = evaluate_gsm_cell(
        model=model,
        tokenizer=tok,
        subset="symbolic",
        op=1,
        context_len=0,
        zero_rows=rows,
        eval_rows=rows[:3],
        shot_indices=[3, 4],
        num_examples=3,
        max_new_tokens=8,
        reserve_extra_tokens=4,
        seed=42,
        device=torch.device("cpu"),
        batch_size=3,
        adapter=adp,
        query_chunk_size=16,
    )
    assert adp.get_candidate_cache().memory_bytes() == 0  # type: ignore[union-attr]
    adp.uninstall(model)

    assert [e["generated_tail"] for e in res_b1["examples"]] == [
        e["generated_tail"] for e in res_b3["examples"]
    ]


def test_paired_dense_matching_and_recompute_without_inference(tmp_path) -> None:
    import json
    from hhsa.eval.gsm_infinite import recompute_paired_gsm_file

    # Dense has 15 examples (idx 0..14): 12 first items have EM=10/12=0.8333, items 12..14 wrong -> full EM=10/15=0.6667
    dense_examples = [
        {"idx": i, "exact_match": (i < 10), "f1": 1.0 if i < 10 else 0.0}
        for i in range(15)
    ]
    p0_file = tmp_path / "dense.json"
    p0_file.write_text(
        json.dumps(
            {
                "unsolvable_em_threshold": 0.20,
                "by_subset": {
                    "medium": {
                        "4096": {
                            "3": {
                                "em": 10.0 / 15.0,
                                "f1": 10.0 / 15.0,
                                "num_examples": 15,
                                "examples": dense_examples,
                            }
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    # Sparse evaluated only first 12 items (idx 0..11), matching 9/12=0.75 vs matched Dense 10/12=0.8333
    sparse_examples = [
        {"idx": i, "exact_match": (i < 9), "f1": 1.0 if i < 9 else 0.0}
        for i in range(12)
    ]
    sp_file = tmp_path / "sparse.json"
    sp_file.write_text(
        json.dumps(
            {
                "unsolvable_em_threshold": 0.20,
                "specs": {
                    "gad_g4": {
                        "seeds": [42],
                        "per_seed": {
                            "42": {
                                "by_subset": {
                                    "medium": {
                                        "4096": {
                                            "3": {
                                                "em": 9.0 / 12.0,
                                                "f1": 9.0 / 12.0,
                                                "num_examples": 12,
                                                "examples": sparse_examples,
                                            }
                                        }
                                    }
                                },
                                "summary_by_length": {},
                            }
                        },
                        "aggregate_by_length": {},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    out = recompute_paired_gsm_file(sp_file, p0_file)
    cell = out["specs"]["gad_g4"]["per_seed"]["42"]["by_subset"]["medium"]["4096"]["3"]
    assert cell["num_matched_examples"] == 12
    assert abs(cell["dense_full_em"] - (10.0 / 15.0)) < 1e-6
    assert abs(cell["dense_matched_em"] - (10.0 / 12.0)) < 1e-6
    assert abs(cell["delta_em_vs_dense_matched"] - (-1.0 / 12.0)) < 1e-6
    assert cell["paired_counts"] == {
        "both_correct": 9,
        "sparse_only": 0,
        "dense_only": 1,
        "both_wrong": 2,
    }
    agg = out["specs"]["gad_g4"]["aggregate_by_length"]["4096"]
    assert abs(agg["dense_matched_solvable_cells_em"]["mean"] - (10.0 / 12.0)) < 1e-6
    assert abs(agg["delta_solvable_em_vs_dense_matched"]["mean"] - (-1.0 / 12.0)) < 1e-6

