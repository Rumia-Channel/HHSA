from __future__ import annotations

import hashlib
import json

import pytest
import torch
import torch.nn.functional as F
import yaml
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from hhsa.adapters.hybrid import Qwen35Adapter
from hhsa.eval.hybrid_quality import _compare, _document_nll, _load_corpus, _retrieval_summary


def test_chunked_nll_matches_full_hybrid_forward():
    torch.manual_seed(42)
    config = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
        layer_types=["full_attention"], num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        attn_implementation="eager",
    )
    model = Qwen3_5ForCausalLM(config).eval()
    adapter = Qwen35Adapter()
    adapter.install(model)
    ids = torch.tensor([[1, 4, 5, 3, 7, 8, 9, 2]])
    try:
        with torch.inference_mode():
            logits = model(input_ids=ids, use_cache=False).logits
        expected = F.cross_entropy(logits[0, :-1], ids[0, 1:]).item()
        assert _document_nll(model, ids, lm_head_chunk=3) == pytest.approx(expected, abs=1e-6)
    finally:
        adapter.uninstall(model)


def test_frozen_corpus_rejects_unpinned_content(tmp_path):
    rows = [
        dict(split="dev", doc_id="a", text="独立した文書", domain="ja"),
        dict(split="test", doc_id="b", text="Held out text", domain="en"),
    ]
    entries = []
    for row in rows:
        path = tmp_path / f"{row['split']}.jsonl"
        path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        entries.append((row["split"], row["doc_id"], hashlib.sha256(row["text"].encode()).hexdigest()))
    frozen = hashlib.sha256(json.dumps(sorted(entries), ensure_ascii=False).encode()).hexdigest()
    (tmp_path / "manifest.yaml").write_text(yaml.safe_dump({"dataset_sha": frozen}), encoding="utf-8")
    docs, provenance = _load_corpus(tmp_path, "dev")
    assert [doc["doc_id"] for doc in docs] == ["a"]
    assert provenance["frozen_dataset_sha256"] == frozen
    rows[0]["text"] = "変更された文書"
    (tmp_path / "dev.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen dataset SHA-256 mismatch"):
        _load_corpus(tmp_path, "dev")


def test_pairing_preserves_domain_and_passkey_outcomes():
    docs = [(dict(doc_id="a", domain="ja"), [1, 2, 3]), (dict(doc_id="b", domain="en"), [4, 5, 6])]
    trials = [dict(seed=s, depth=d, expected="123456", ids=[1, 2, 3]) for s in (42, 43) for d in (0.1, 0.9)]
    dense = ([2.0, 6.0], [dict(text="", correct=x) for x in (True, True, False, False)])
    sparse = ([3.0, 5.0], [dict(text="", correct=x) for x in (True, False, True, False)])
    result = _compare(docs, trials, dense, sparse, 1000)
    assert result["nll"]["delta_nll"] == 0
    assert result["nll"]["delta_nll_ci95_by_document"] == [-1, 1]
    assert result["by_domain"]["ja"]["delta_nll"] == 1
    assert result["by_domain"]["en"]["delta_nll"] == -1
    em = result["retrieval"]
    assert [em[k] for k in ("both_correct", "dense_only", "sparse_only", "both_wrong")] == [1, 1, 1, 1]
    assert em["dense_correct_retention"] == 0.5
    assert em["delta_em_pp_ci95_by_seed"] == [-50, 50]


def test_zero_dense_retrieval_is_unidentifiable_even_when_sparse_wins():
    trials = [{"seed": 42}, {"seed": 43}]
    baseline = [{"correct": False}, {"correct": False}]
    result = _retrieval_summary(trials, baseline, [{"correct": True}, {"correct": False}], 100)
    assert result["sparse_em"] == 0.5
    assert result["status"] == "unidentifiable_dense_zero"
    assert result["dense_correct_retention"] is None
    assert result["delta_em_pp_ci95_by_seed"] is None
