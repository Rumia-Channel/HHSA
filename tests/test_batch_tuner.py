"""Tests for auto VRAM/batch probing and exact B>1 batched NLL, retrieval, and distillation."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.hierarchical_indexer import (
    HierarchicalConfig,
    HierarchicalEvalDiagnostics,
    HierarchicalSparseAttentionBackend,
)
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.eval.nll import compute_batch_nll, compute_document_nll, prepare_nll_batch
from hhsa.eval.retrieval import evaluate_retrieval_length
from hhsa.training.hierarchical_distillation import HierarchicalDistillationBackend
from hhsa.utils.batch_tuner import clear_probe_cache, probe_optimal_batch_size
from hhsa.utils.device import set_seed


def _build_tiny_qwen3(seed: int = 42, *, num_layers: int = 4) -> Qwen3ForCausalLM:
    set_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        rope_theta=10000.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _tiny_bank(model: Qwen3ForCausalLM, *, block_size: int = 4, seed: int = 7) -> IndexerBank:
    set_seed(seed)
    spec = Qwen3Adapter().get_model_spec(model)
    cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=16,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        rope_theta=10000.0,
        block_size=block_size,
        teacher_pool="sum",
        block_rope_position="start",
        partial_rotary_factor=0.5,
        pre_pool_k_norm=True,
    )
    return IndexerBank.from_model_spec(spec, cfg)


def test_batched_nll_and_hierarchical_diagnostics_match_b1() -> None:
    model = _build_tiny_qwen3(seed=10, num_layers=4)
    bank = _tiny_bank(model, block_size=4, seed=21)
    bank.eval()
    hcfg = HierarchicalConfig(
        group_size=4,
        candidate_budget=16,
        token_budget=8,
        mandatory_sink_blocks=1,
    )

    seqs = [
        torch.randint(1, 250, (24,), dtype=torch.long).tolist(),
        torch.randint(1, 250, (24,), dtype=torch.long).tolist(),
        torch.randint(1, 250, (20,), dtype=torch.long).tolist(),
        torch.randint(1, 250, (24,), dtype=torch.long).tolist(),
    ]

    # Reference B=1
    diag_1 = HierarchicalEvalDiagnostics(
        token_budget=8, candidate_budget=16, group_size=4, block_size=4, mandatory_sink_blocks=1
    )
    adp_1 = Qwen3Adapter(
        query_chunk_size=8,
        attention_backend=HierarchicalSparseAttentionBackend(bank, hcfg, diagnostics=diag_1),
    )
    adp_1.install(model)
    ref_nlls: list[tuple[float, int]] = []
    for idx, s in enumerate(seqs):
        with adp_1.request_context(f"s_{idx}"):
            ref_nlls.append(compute_document_nll(model, torch.tensor([s]), lm_head_chunk_size=7))
        assert adp_1.get_candidate_cache().memory_bytes() == 0  # type: ignore[union-attr]
    adp_1.uninstall(model)

    # Batched B=4 (includes one shorter right-padded sequence)
    diag_b = HierarchicalEvalDiagnostics(
        token_budget=8, candidate_budget=16, group_size=4, block_size=4, mandatory_sink_blocks=1
    )
    adp_b = Qwen3Adapter(
        query_chunk_size=8,
        attention_backend=HierarchicalSparseAttentionBackend(bank, hcfg, diagnostics=diag_b),
    )
    adp_b.install(model)
    b_ids, b_mask = prepare_nll_batch(seqs, torch.device("cpu"), pad_token_id=0)
    with adp_b.request_context("batch_4"):
        batch_nlls = compute_batch_nll(model, b_ids, attention_mask=b_mask, lm_head_chunk_size=7)
    assert adp_b.get_candidate_cache().memory_bytes() == 0  # type: ignore[union-attr]
    adp_b.uninstall(model)

    for (rn, rt), (bn, bt) in zip(ref_nlls, batch_nlls):
        assert rt == bt
        assert abs(rn - bn) < 1e-5

    # Verify exact diagnostics parity on uniform-length batches (all dev evals at N=2K/4K/8K/16K)
    seqs_eq = [seqs[0], seqs[1], seqs[3], seqs[0]]
    diag_eq1 = HierarchicalEvalDiagnostics(
        token_budget=8, candidate_budget=16, group_size=4, block_size=4, mandatory_sink_blocks=1
    )
    adp_eq1 = Qwen3Adapter(
        query_chunk_size=8,
        attention_backend=HierarchicalSparseAttentionBackend(bank, hcfg, diagnostics=diag_eq1),
    )
    adp_eq1.install(model)
    eq1_nlls = []
    for idx, s in enumerate(seqs_eq):
        with adp_eq1.request_context(f"eq_{idx}"):
            eq1_nlls.append(compute_document_nll(model, torch.tensor([s]), lm_head_chunk_size=7))
    adp_eq1.uninstall(model)

    diag_eqb = HierarchicalEvalDiagnostics(
        token_budget=8, candidate_budget=16, group_size=4, block_size=4, mandatory_sink_blocks=1
    )
    adp_eqb = Qwen3Adapter(
        query_chunk_size=8,
        attention_backend=HierarchicalSparseAttentionBackend(bank, hcfg, diagnostics=diag_eqb),
    )
    adp_eqb.install(model)
    eq_ids, eq_mask = prepare_nll_batch(seqs_eq, torch.device("cpu"), pad_token_id=0)
    with adp_eqb.request_context("eq_b4"):
        eqb_nlls = compute_batch_nll(model, eq_ids, attention_mask=eq_mask, lm_head_chunk_size=7)
    adp_eqb.uninstall(model)

    for (rn, _), (bn, _) in zip(eq1_nlls, eqb_nlls):
        assert abs(rn - bn) < 1e-5
    s1 = diag_eq1.summary()["global"]
    sb = diag_eqb.summary()["global"]
    assert s1 is not None and sb is not None
    assert s1["query_count"] == sb["query_count"]
    assert abs(s1["mass_recall_eligible_mean"] - sb["mass_recall_eligible_mean"]) < 1e-5
    r1 = diag_eq1.summary()["reindex_layers"]
    rb = diag_eqb.summary()["reindex_layers"]
    assert r1 is not None and rb is not None
    assert abs(r1["pool_candidate_recall_eligible_mean"] - rb["pool_candidate_recall_eligible_mean"]) < 1e-5
    assert abs(r1["pool_mass_recall_eligible_mean"] - rb["pool_mass_recall_eligible_mean"]) < 1e-5


def test_batched_retrieval_matches_b1_with_hierarchical_backend() -> None:
    model = _build_tiny_qwen3(seed=42, num_layers=4)
    bank = _tiny_bank(model, block_size=4, seed=9)
    bank.eval()

    class _CharTok:
        eos_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [((ord(ch) % 240) + 1) for ch in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(chr(((i - 1) % 90) + 32) for i in ids)

    tok = _CharTok()
    dev_docs = [{"domain": "en", "text": "hello world needle haystack test sentence " * 10}]
    hcfg = HierarchicalConfig(group_size=2, candidate_budget=32, token_budget=16, mandatory_sink_blocks=1)
    adp = Qwen3Adapter(
        query_chunk_size=16,
        attention_backend=HierarchicalSparseAttentionBackend(bank, hcfg),
    )
    adp.install(model)
    res_b1 = evaluate_retrieval_length(
        model,
        tok,
        dev_docs,
        context_len=240,
        depths=[0.2, 0.7],
        seeds=[42, 43],
        max_new_tokens=6,
        device=torch.device("cpu"),
        batch_size=1,
    )
    res_b4 = evaluate_retrieval_length(
        model,
        tok,
        dev_docs,
        context_len=240,
        depths=[0.2, 0.7],
        seeds=[42, 43],
        max_new_tokens=6,
        device=torch.device("cpu"),
        batch_size=4,
    )
    adp.uninstall(model)

    assert len(res_b1["trials"]) == len(res_b4["trials"]) == 4
    for t1, t4 in zip(res_b1["trials"], res_b4["trials"]):
        assert t1["predicted_text"] == t4["predicted_text"]
        assert t1["exact_match"] == t4["exact_match"]


def test_probe_optimal_batch_size_oom_recovery_and_rng_preservation(tmp_path: Path) -> None:
    clear_probe_cache()
    py_before = random.getstate()
    np_before = np.random.get_state()
    th_before = torch.get_rng_state()

    total_b = 32 * (1024**3)
    free_b = 30 * (1024**3)
    mem_calls = {"alloc": 2 * (1024**3)}

    def fake_probe(cand_b: int, _qc: int) -> None:
        _ = random.random()
        _ = np.random.rand(2)
        _ = torch.rand(2)
        if cand_b >= 8:
            raise RuntimeError("CUDA out of memory during test probe")
        mem_calls["alloc"] = 1 * (1024**3) + cand_b * 2 * (1024**3)

    with (
        patch("hhsa.utils.batch_tuner.get_free_total_memory", return_value=(free_b, total_b)),
        patch("hhsa.utils.batch_tuner.current_memory_allocated", return_value=1 * (1024**3)),
        patch("hhsa.utils.batch_tuner.max_memory_allocated", side_effect=lambda _d: mem_calls["alloc"]),
        patch("hhsa.utils.batch_tuner.max_memory_reserved", side_effect=lambda _d: mem_calls["alloc"]),
        patch("hhsa.utils.batch_tuner.is_wddm_display_gpu", return_value=False),
    ):
        res = probe_optimal_batch_size(
            device=torch.device("cuda", 0),
            mode="unit_oom_test",
            seq_len=4096,
            probe_fn=fake_probe,
            requested_batch_size="auto",
            target_vram_fraction=0.80,
            max_batch_cap=16,
            profile_path=tmp_path / "profile.json",
        )

    assert res.batch_size == 4
    assert res.source == "auto_probe"
    assert (tmp_path / "profile.json").exists()
    assert random.getstate() == py_before
    assert np.array_equal(np.random.get_state()[1], np_before[1])
    assert torch.equal(torch.get_rng_state(), th_before)
    clear_probe_cache()


def test_batched_hierarchical_distillation_gradient_equivalence() -> None:
    model = _build_tiny_qwen3(seed=99, num_layers=4)
    bank_b1 = _tiny_bank(model, block_size=4, seed=33)
    bank_b2 = copy.deepcopy(bank_b1)
    bank_b1.train()
    bank_b2.train()

    s0 = torch.randint(1, 250, (1, 20), dtype=torch.long)
    s1 = torch.randint(1, 250, (1, 20), dtype=torch.long)
    hcfg = HierarchicalConfig(group_size=4, candidate_budget=12, token_budget=6, mandatory_sink_blocks=1)

    # Sequential 2 x B=1
    be_1 = HierarchicalDistillationBackend(
        bank_b1, hcfg, leader_self_weight=0.25, grad_accum_steps=2, backward_enabled=True
    )
    adp_1 = Qwen3Adapter(query_chunk_size=10, attention_backend=be_1)
    adp_1.install(model)
    model.model(input_ids=s0, use_cache=False)
    be_1.reset_step_stats()
    model.model(input_ids=s1, use_cache=False)
    adp_1.uninstall(model)

    # Single batched B=2
    be_2 = HierarchicalDistillationBackend(
        bank_b2, hcfg, leader_self_weight=0.25, grad_accum_steps=1, backward_enabled=True
    )
    adp_2 = Qwen3Adapter(query_chunk_size=10, attention_backend=be_2)
    adp_2.install(model)
    model.model(input_ids=torch.cat([s0, s1], dim=0), use_cache=False)
    adp_2.uninstall(model)

    for (n1, p1), (n2, p2) in zip(bank_b1.named_parameters(), bank_b2.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p2.grad, p1.grad, atol=1e-5, rtol=1e-4)
