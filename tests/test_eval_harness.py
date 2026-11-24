"""Unit tests for Phase 0 evaluation harness and frozen corpus integrity."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import yaml
from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.eval.nll import compute_document_nll, paired_bootstrap_ci
from hhsa.eval.retrieval import build_passkey_prompt_tokens, score_retrieval_exact_match
from hhsa.utils.device import set_seed


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) % 250 + 1 for c in text]


def test_chunked_nll_matches_standard_cross_entropy() -> None:
    set_seed(42)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()

    input_ids = torch.randint(0, 256, (1, 23), dtype=torch.long)
    with torch.no_grad():
        ref_loss = float(model(input_ids=input_ids, labels=input_ids, use_cache=False).loss.item())
    chunked_nll, n_tok = compute_document_nll(model, input_ids, lm_head_chunk_size=5)
    assert n_tok == 22
    assert abs(chunked_nll - ref_loss) < 1e-5


def test_paired_bootstrap_ci_determinism_and_ordering() -> None:
    a = [2.1, 2.3, 2.0, 2.5, 2.2, 2.4]
    b = [2.0, 2.1, 1.9, 2.4, 2.0, 2.2]
    m1, lo1, hi1 = paired_bootstrap_ci(a, b, n_resamples=500, seed=42)
    m2, lo2, hi2 = paired_bootstrap_ci(a, b, n_resamples=500, seed=42)
    assert (m1, lo1, hi1) == (m2, lo2, hi2)
    assert lo1 <= m1 <= hi1
    assert m1 > 0.0


def test_retrieval_prompt_builder_and_scorer() -> None:
    tok = _DummyTokenizer()
    haystack = ["alpha beta gamma delta epsilon " * 20]
    prompt_ids, expected = build_passkey_prompt_tokens(
        tok,
        haystack,
        target_tokens=512,
        depth=0.5,
        key_id="K42_2",
        magic_number="918273",
        reserve_answer_tokens=32,
    )
    assert expected == "918273"
    assert len(prompt_ids) <= 480
    assert score_retrieval_exact_match("918273.", "918273") is True
    assert score_retrieval_exact_match(" 918273\nNext", "918273") is True
    assert score_retrieval_exact_match("123456", "918273") is False
    assert score_retrieval_exact_match("no digits", "918273") is False


def test_frozen_eval_corpus_integrity_if_present() -> None:
    corpus_dir = Path("data/eval_corpus_v1")
    manifest_path = corpus_dir / "manifest.yaml"
    if not manifest_path.exists():
        return

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)

    dev_rows = [json.loads(line) for line in (corpus_dir / "dev.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    test_rows = [json.loads(line) for line in (corpus_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    assert len(dev_rows) == 100
    assert len(test_rows) == 100
    assert manifest["splits"]["dev"]["total"] == 100
    assert manifest["splits"]["test"]["total"] == 100

    dev_ids = {r["doc_id"] for r in dev_rows}
    test_ids = {r["doc_id"] for r in test_rows}
    assert dev_ids.isdisjoint(test_ids)

    dev_hashes = {r["text_sha256"] for r in dev_rows}
    test_hashes = {r["text_sha256"] for r in test_rows}
    assert dev_hashes.isdisjoint(test_hashes)

    allowed_code_licenses = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense"}
    for r in dev_rows + test_rows:
        assert r["token_count"] >= 2048
        if r["domain"] == "code":
            assert r["license"].lower() in allowed_code_licenses
        else:
            assert r["license"] == "cc-by-sa-3.0"
