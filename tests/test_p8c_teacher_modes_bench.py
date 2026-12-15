"""Tests for Gate 8B-Teacher 3-mode benchmark (`p8c_teacher_modes_bench.py`)."""

from __future__ import annotations

import math

import pytest


def _torch():
    pytest.importorskip("torch")
    import torch
    return torch


def test_select_query_rows_and_metric_helpers():
    torch = _torch()
    from hhsa.eval import p8c_teacher_modes_bench as tb

    rows = tb.select_query_rows(1024, 8)
    assert rows.numel() == 8
    assert int(rows[0]) >= 512 and int(rows[-1]) == 1023
    assert torch.all(rows[1:] > rows[:-1])
    one = tb.select_query_rows(1024, 1)
    assert int(one[0]) == 1023
    p = torch.tensor([[0.7, 0.3, 0.0], [0.2, 0.2, 0.6]])
    assert tb.block_mass_max_abs_diff(p, p) == 0.0
    assert abs(tb.block_mass_kl(p, p)) < 1e-6
    q = torch.tensor([[0.6, 0.4, 0.0], [0.2, 0.2, 0.6]])
    assert tb.block_mass_kl(p, q) > 0.0


def test_grad_cosine_helper():
    torch = _torch()
    from hhsa.eval import p8c_teacher_modes_bench as tb

    q_idx = torch.tensor([8, 12])
    exact = torch.tensor([[0.5, 0.3, 0.2, 0.0, 0.0], [0.1, 0.2, 0.3, 0.4, 0.0]], dtype=torch.float32)
    scores = torch.zeros((2, 5), dtype=torch.float32)
    cos_same = tb._grad_cosine_vs_exact(exact, exact, scores, q_idx, block_size=4)
    assert cos_same is not None and abs(cos_same - 1.0) < 1e-5
    # Entirely different target mass should not be identical gradient direction (or None).
    other = torch.tensor([[0.0, 0.0, 0.1, 0.1, 0.8], [0.0, 0.5, 0.3, 0.2, 0.0]], dtype=torch.float32)
    cos_other = tb._grad_cosine_vs_exact(other, exact, scores, q_idx, block_size=4)
    assert cos_other is None or cos_other < 0.99


def test_run_length_benchmark_cuda_smoke():
    torch = _torch()
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for run_length_benchmark smoke")
    from hhsa.eval import p8c_teacher_modes_bench as tb

    device = torch.device("cuda")
    cfg = tb.BenchmarkConfig(
        lengths=(256,), query_rows=4, streaming_rows=8, kv_chunk=64,
        candidate_pool_blocks=8, include_synthetic_256k=False, repeats=1,
    )
    torch.manual_seed(0)
    q = torch.randn((4, 256, 32), device=device, dtype=torch.float32)
    k = torch.randn((2, 256, 32), device=device, dtype=torch.float32)
    hidden = torch.randn((1, 256, 64), device=device, dtype=torch.bfloat16)
    out = tb.run_length_benchmark(
        length=256, q_full=q, k_full=k, hidden_full=hidden, bank=None, target_layer=7,
        cfg=cfg, device=device,
    )
    modes = out["modes"]
    assert modes["streaming"]["max_abs_diff_vs_exact"] < 1e-4
    assert modes["streaming"]["kl_from_exact"] < 1e-5
    assert modes["query_sampled"]["query_count"] == 4
    assert "candidate_restricted" in modes
    assert "outside_pool_mass_ratio" in modes["candidate_restricted"]


def test_corpus_token_loader(tmp_path):
    torch = _torch()
    from hhsa.eval import p8c_teacher_modes_bench as tb

    class FakeTok:
        def encode(self, text, add_special_tokens=False):
            return [ord(c) % 100 + 1 for c in text]

    corpus = tmp_path / "train.jsonl"
    import json
    with corpus.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"doc_id": "d0", "text": "a" * 50}) + "\n")
        f.write(json.dumps({"doc_id": "d1", "text": "b" * 200}) + "\n")
    toks, meta = tb._load_corpus_tokens(FakeTok(), corpus, 100)
    assert len(toks) == 100
    assert meta["doc_ids"] == ["d1"]
