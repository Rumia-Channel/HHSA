"""CPU unit tests for s2_long_quality_eval and unified KV-only vs GDN memory accounting."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hhsa.eval.s1_kivi_graph_bench import _measure_bf16_static_cache_breakdown
from hhsa.eval.s2_long_quality_eval import (
    build_decoy_resistance_sample,
    build_depth_sensitivity_sample,
    build_eval_suite,
    build_mk_niah_sample,
    build_multi_evidence_vt_sample,
    build_paired_nll_sample,
    compute_indexer_attribution,
    compute_paired_delta_stats,
    load_split_documents,
    score_retrieval_sample,
)


class _WordTokenizer:
    """Deterministic whitespace tokenizer for CPU unit tests."""

    def __init__(self) -> None:
        self._s2i: dict[str, int] = {}
        self._i2s: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for tok in text.split():
            if tok not in self._s2i:
                self._s2i[tok] = len(self._i2s) + 1
                self._i2s.append(tok)
            ids.append(self._s2i[tok])
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self._i2s[i - 1] for i in ids if 1 <= i <= len(self._i2s))


def _dummy_docs() -> list[dict]:
    return [
        {
            "doc_id": f"pg19_dev_{k}",
            "domain": "pg19_book",
            "source_repo": "emozilla/pg19",
            "title": f"Book {k}",
            "text": " ".join(f"book{k}_word{i}" for i in range(600)),
        }
        for k in range(5)
    ]


def test_split_loading_and_isolation(tmp_path: Path) -> None:
    (tmp_path / "dev.jsonl").write_text(json.dumps({"doc_id": "d1", "domain": "en", "text": "dev text"}) + "\n", encoding="utf-8")
    (tmp_path / "test.jsonl").write_text(json.dumps({"doc_id": "t1", "domain": "en", "text": "test text"}) + "\n", encoding="utf-8")
    dev_docs, dev_meta = load_split_documents(tmp_path, "dev")
    test_docs, test_meta = load_split_documents(tmp_path, "sealed_test")
    assert dev_docs[0]["doc_id"] == "d1"
    assert test_docs[0]["doc_id"] == "t1"
    assert dev_meta["sha256"] != test_meta["sha256"]
    assert dev_meta["seed_offset"] != test_meta["seed_offset"]


def test_all_five_sample_builders_exact_length_and_spans() -> None:
    tok = _WordTokenizer()
    docs = _dummy_docs()
    seq_len = 512

    s_mk = build_mk_niah_sample(tok, docs, seq_len=seq_len, split="dev", sample_idx=0, seed=101)
    assert len(s_mk.prompt_ids) == seq_len
    assert len(s_mk.expected_values) == 2
    assert len(s_mk.evidence_spans) == 2
    assert len(s_mk.decoy_spans) == 2
    for (st, en), val in zip(s_mk.evidence_spans, s_mk.expected_values):
        assert val in tok.decode(s_mk.prompt_ids[st:en])

    s_vt = build_multi_evidence_vt_sample(tok, docs, seq_len=seq_len, split="dev", sample_idx=0, seed=102)
    assert len(s_vt.prompt_ids) == seq_len
    assert len(s_vt.evidence_spans) == 3
    assert len(s_vt.decoy_spans) == 2
    assert s_vt.expected_values[0] in tok.decode(s_vt.prompt_ids[s_vt.evidence_spans[0][0] : s_vt.evidence_spans[0][1]])

    s_dep = build_depth_sensitivity_sample(tok, docs, seq_len=seq_len, split="dev", sample_idx=0, seed=103, depth=0.5)
    assert len(s_dep.prompt_ids) == seq_len
    assert len(s_dep.evidence_spans) == 1
    assert s_dep.expected_values[0] in tok.decode(s_dep.prompt_ids[s_dep.evidence_spans[0][0] : s_dep.evidence_spans[0][1]])

    s_dec = build_decoy_resistance_sample(tok, docs, seq_len=seq_len, split="dev", sample_idx=0, seed=104)
    assert len(s_dec.prompt_ids) == seq_len
    assert len(s_dec.evidence_spans) == 1
    assert len(s_dec.decoy_spans) == 4
    assert len(s_dec.decoy_values) == 4

    s_nll = build_paired_nll_sample(tok, docs, seq_len=seq_len, eval_tokens=32, split="dev", sample_idx=0, seed=105)
    assert len(s_nll.prompt_ids) == seq_len
    assert len(s_nll.eval_continuation_ids) == 32


def test_scoring_paired_nll_and_indexer_attribution() -> None:
    # Multi-needle scoring
    sc_full = score_retrieval_sample("123456 and 654321.", ["123456", "654321"], ["999999"])
    assert sc_full["exact_match"] is True
    assert sc_full["per_needle_recall"] == 1.0
    assert sc_full["decoy_confused"] is False

    sc_part = score_retrieval_sample("123456 and 999999.", ["123456", "654321"], ["999999"])
    assert sc_part["exact_match"] is False
    assert sc_part["per_needle_recall"] == 0.5
    assert sc_part["decoy_confused"] is True

    # Paired delta-NLL
    st = compute_paired_delta_stats([2.1, 2.2, 2.3, 2.4], [2.0, 2.0, 2.0, 2.0])
    assert st["count"] == 4
    assert st["mean_delta"] == pytest.approx(0.25, abs=1e-5)
    assert st["ci95"][0] < st["mean_delta"] < st["ci95"][1]

    # Indexer attribution: evidence 0 in K=512 on L3; evidence 1 in C=2048 block 10 only (truncated by K=512!)
    attr = compute_indexer_attribution(
        leader_token_slots={3: [100, 101, 500], 7: [500]},
        leader_pool_blocks={3: [1, 10], 7: [10]},
        evidence_spans=[(98, 105), (640, 650)],  # blocks 1 and 10
        decoy_spans=[(498, 502)],
        block_size=64,
    )
    assert attr["evidence_recall_k512_mean"] == pytest.approx(0.25)  # L3: 0.5, L7: 0.0
    assert attr["evidence_recall_c2048_mean"] == pytest.approx(0.75)  # L3: 1.0, L7: 0.5
    assert attr["k512_truncation_drop_mean"] == pytest.approx(0.5)
    assert attr["leader_recall_spread"] == pytest.approx(0.5)
    assert attr["decoy_hit_rate_k512_mean"] == pytest.approx(1.0)


def test_unified_bf16_static_cache_breakdown_separates_kv_and_gdn() -> None:
    kv_layer = SimpleNamespace(
        keys=torch.zeros((1, 4, 128, 64), dtype=torch.bfloat16),
        values=torch.zeros((1, 4, 128, 64), dtype=torch.bfloat16),
    )
    gdn_layer = SimpleNamespace(
        conv_states={"a": torch.zeros((1, 16, 4), dtype=torch.float32)},
        recurrent_states={"b": torch.zeros((1, 16, 16), dtype=torch.float32)},
    )
    cache = SimpleNamespace(layers=[kv_layer, gdn_layer])
    bd = _measure_bf16_static_cache_breakdown(cache, active_seq_len=64)
    assert bd["reserved_kv_bytes"] == 2 * (1 * 4 * 128 * 64 * 2)
    assert bd["active_kv_bytes"] == 2 * (1 * 4 * 64 * 64 * 2)
    assert bd["gdn_state_bytes"] == (16 * 4 + 16 * 16) * 4
    assert bd["reserved_total_cache_bytes"] == bd["reserved_kv_bytes"] + bd["gdn_state_bytes"]
