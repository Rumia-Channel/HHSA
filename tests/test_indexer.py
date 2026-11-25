"""Pre-training verification tests for Phase 2 DSA-style r=1 Token Indexer."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.contracts import AttentionInputs, ModelSpec
from hhsa.core.indexer import IndexerBank, IndexerConfig, compute_indexer_kl_loss
from hhsa.core.selector import select_topk_tokens_from_scores
from hhsa.core.sparse_attention import IndexedSparseAttentionBackend, SparseEvalDiagnostics
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.training.distillation import DenseDistillationBackend, compute_backbone_fingerprint
from hhsa.utils.device import set_seed


def _build_tiny_qwen3(seed: int = 42) -> Qwen3ForCausalLM:
    set_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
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


def _tiny_indexer_bank(
    model: Qwen3ForCausalLM, *, sparse_layers: list[int] | None = None, seed: int = 7
) -> IndexerBank:
    set_seed(seed)
    spec = Qwen3Adapter().get_model_spec(model)
    cfg = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=16,
        use_head_weights=True,
        use_qk_norm=True,
        rope_theta=10000.0,
    )
    return IndexerBank.from_model_spec(spec, cfg, sparse_layers=sparse_layers)


def _make_inputs(
    *,
    b: int = 2,
    hq: int = 4,
    hkv: int = 2,
    tq: int = 12,
    tk: int = 12,
    d: int = 16,
    hidden_size: int = 64,
    valid_mask: torch.BoolTensor | None = None,
    q_pos: torch.LongTensor | None = None,
    k_pos: torch.LongTensor | None = None,
    layer_idx: int = 0,
    seed: int = 11,
) -> AttentionInputs:
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(b, hq, tq, d, generator=g)
    k = torch.randn(b, hkv, tk, d, generator=g)
    v = torch.randn(b, hkv, tk, d, generator=g)
    hidden = torch.randn(b, tq, hidden_size, generator=g)
    if q_pos is None:
        q_pos = torch.arange(tq, dtype=torch.long).unsqueeze(0).expand(b, tq).clone()
    if k_pos is None:
        k_pos = torch.arange(tk, dtype=torch.long).unsqueeze(0).expand(b, tk).clone()
    if valid_mask is None:
        valid_mask = torch.ones((b, tq, tk), dtype=torch.bool)
    return AttentionInputs(
        query=q,
        key=k,
        value=v,
        query_positions=q_pos,
        key_positions=k_pos,
        valid_mask=valid_mask,
        scaling=1.0 / (d**0.5),
        layer_idx=layer_idx,
        hidden_states=hidden,
    )


def test_indexer_dense_limit_equivalence() -> None:
    set_seed(0)
    spec = ModelSpec("tiny", num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=16, hidden_size=64, max_position_embeddings=64, rope_theta=10000.0, vocab_size=256)
    bank = IndexerBank.from_model_spec(spec, IndexerConfig(head_dim=16))
    inputs = _make_inputs(tq=18, tk=18)

    ref = dense_attention_reference(inputs, query_chunk_size=5)
    backend = IndexedSparseAttentionBackend(bank, token_budget=18, return_selected_positions=True)
    out = backend(inputs, query_chunk_size=5)
    torch.testing.assert_close(out.output, ref.output, atol=1e-5, rtol=1e-4)

    backend_big = IndexedSparseAttentionBackend(bank, token_budget=64)
    out_big = backend_big(inputs, query_chunk_size=4)
    torch.testing.assert_close(out_big.output, ref.output, atol=1e-5, rtol=1e-4)


def test_indexer_strict_causality_scores_selection_and_output() -> None:
    model = _build_tiny_qwen3(seed=42)
    bank = _tiny_indexer_bank(model)
    bank.eval()
    backend = IndexedSparseAttentionBackend(
        bank, token_budget=4, return_selected_positions=True, record_last_scores=True
    )
    adapter = Qwen3Adapter(query_chunk_size=5, attention_backend=backend)
    adapter.install(model)

    prefix_len = 8
    ids_a = torch.randint(0, 256, (1, 16), dtype=torch.long)
    ids_b = ids_a.clone()
    ids_b[:, prefix_len:] = (ids_b[:, prefix_len:] + 53) % 256

    out_a = model(input_ids=ids_a, use_cache=False)
    scores_a = {l: s[:, :prefix_len, :prefix_len].clone() for l, s in backend.last_scores.items()}
    sel_a = {l: p[:, :prefix_len, :].clone() for l, p in backend.last_selected_positions.items()}

    out_b = model(input_ids=ids_b, use_cache=False)
    scores_b = {l: s[:, :prefix_len, :prefix_len].clone() for l, s in backend.last_scores.items()}
    sel_b = {l: p[:, :prefix_len, :].clone() for l, p in backend.last_selected_positions.items()}

    torch.testing.assert_close(out_a.logits[:, :prefix_len], out_b.logits[:, :prefix_len], atol=1e-5, rtol=1e-4)
    for l_idx in bank.layer_indices:
        torch.testing.assert_close(scores_a[l_idx], scores_b[l_idx], atol=1e-5, rtol=1e-4)
        assert torch.equal(sel_a[l_idx], sel_b[l_idx])


def test_indexer_padding_batch_and_packed_isolation() -> None:
    model = _build_tiny_qwen3(seed=10)
    bank = _tiny_indexer_bank(model)
    bank.eval()

    # Right & left padding batch isolation
    backend = IndexedSparseAttentionBackend(bank, token_budget=4, record_last_scores=True)
    adapter = Qwen3Adapter(query_chunk_size=6, attention_backend=backend)
    adapter.install(model)

    seq_real = torch.tensor([[11, 22, 33, 44, 55, 66]], dtype=torch.long)
    out_solo = model(input_ids=seq_real, use_cache=False).logits

    pad_right = torch.tensor([[11, 22, 33, 44, 55, 66, 0, 0], [9, 8, 7, 6, 5, 4, 3, 2]], dtype=torch.long)
    mask_right = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    out_right = model(input_ids=pad_right, attention_mask=mask_right, use_cache=False).logits
    torch.testing.assert_close(out_right[0:1, :6], out_solo, atol=1e-5, rtol=1e-4)

    # Packed sequence isolation with custom 4D block-diagonal causal mask & per-doc positions
    adapter.uninstall(model)
    spec = Qwen3Adapter().get_model_spec(model)
    doc1_h = torch.randn(1, 5, spec.hidden_size)
    doc2_h = torch.randn(1, 5, spec.hidden_size)
    q_d1 = torch.randn(1, 4, 5, 16)
    k_d1 = torch.randn(1, 2, 5, 16)
    v_d1 = torch.randn(1, 2, 5, 16)
    q_d2 = torch.randn(1, 4, 5, 16)
    k_d2 = torch.randn(1, 2, 5, 16)
    v_d2 = torch.randn(1, 2, 5, 16)

    pos_1 = torch.arange(5, dtype=torch.long).unsqueeze(0)
    pos_2 = torch.arange(5, dtype=torch.long).unsqueeze(0)
    in_d1 = AttentionInputs(q_d1, k_d1, v_d1, pos_1, pos_1, torch.ones(1, 5, 5, dtype=torch.bool), 0.25, 0, hidden_states=doc1_h)

    packed_mask = torch.zeros(1, 10, 10, dtype=torch.bool)
    packed_mask[0, :5, :5] = True
    packed_mask[0, 5:, 5:] = True
    pos_packed = torch.cat([pos_1, pos_2], dim=1)
    in_packed = AttentionInputs(
        torch.cat([q_d1, q_d2], dim=2),
        torch.cat([k_d1, k_d2], dim=2),
        torch.cat([v_d1, v_d2], dim=2),
        pos_packed,
        pos_packed,
        packed_mask,
        0.25,
        0,
        hidden_states=torch.cat([doc1_h, doc2_h], dim=1),
    )
    be = IndexedSparseAttentionBackend(bank, token_budget=3)
    out_d1 = be(in_d1, query_chunk_size=3)
    out_packed = be(in_packed, query_chunk_size=4)
    torch.testing.assert_close(out_packed.output[:, :, :5, :], out_d1.output, atol=1e-5, rtol=1e-4)


def test_indexer_logical_vs_physical_key_permutation_invariance() -> None:
    set_seed(123)
    spec = ModelSpec("tiny", num_layers=1, num_q_heads=4, num_kv_heads=1, head_dim=16, hidden_size=64, max_position_embeddings=64, rope_theta=10000.0, vocab_size=100)
    bank = IndexerBank.from_model_spec(spec, IndexerConfig(head_dim=16))
    bank.eval()

    inputs = _make_inputs(b=1, hq=4, hkv=1, tq=10, tk=10, layer_idx=0, seed=55)
    # Force tied exact-zero / identical scores inside selector too
    scores_orig = bank.get_layer(0).score_chunk(
        inputs.hidden_states, inputs.query_positions, bank.get_layer(0).project_k(inputs.hidden_states, inputs.key_positions)
    )
    mask_orig = inputs.valid_mask & (inputs.key_positions[:, None, :] <= inputs.query_positions[:, :, None])
    sel_orig, pos_orig = select_topk_tokens_from_scores(
        scores_orig, inputs.key_positions, mask_orig, token_budget=4, return_positions=True
    )
    tied_scores = torch.zeros(1, 6, 8)
    tied_scores[0, :, :2] = 5.0
    tied_kpos = torch.arange(8, dtype=torch.long).unsqueeze(0)
    tied_mask = torch.ones(1, 6, 8, dtype=torch.bool)
    _, tied_pos_orig = select_topk_tokens_from_scores(
        tied_scores, tied_kpos, tied_mask, token_budget=4, return_positions=True
    )

    perm = torch.tensor([4, 0, 7, 2, 9, 1, 6, 3, 8, 5], dtype=torch.long)
    be = IndexedSparseAttentionBackend(bank, token_budget=4, return_selected_positions=True)
    out_orig = be(inputs, query_chunk_size=4)

    # End-to-end Decode step (tq=1 at pos=9) with physically permuted past KV + IndexerKVCache (0..8 permuted)
    from hhsa.core.indexer import IndexerKVCache

    perm9 = torch.tensor([4, 0, 7, 2, 8, 1, 6, 3, 5], dtype=torch.long)
    k_idx_past = bank.get_layer(0).project_k(inputs.hidden_states[:, :9, :], inputs.key_positions[:, :9])
    cache_orig = IndexerKVCache()
    cache_orig.set_precomputed(0, k_idx_past)
    cache_perm = IndexerKVCache()
    cache_perm.set_precomputed(0, k_idx_past[:, :, perm9, :])

    q_dec = inputs.query[:, :, 9:10, :]
    h_dec = inputs.hidden_states[:, 9:10, :]
    qp_dec = inputs.query_positions[:, 9:10]
    vm_orig_dec = inputs.valid_mask[:, 9:10, :]
    perm10 = torch.cat([perm9, torch.tensor([9], dtype=torch.long)])

    in_dec_orig = AttentionInputs(
        q_dec, inputs.key, inputs.value, qp_dec, inputs.key_positions, vm_orig_dec,
        inputs.scaling, 0, hidden_states=h_dec, indexer_state=cache_orig,
    )
    in_dec_perm = AttentionInputs(
        q_dec, inputs.key[:, :, perm10, :], inputs.value[:, :, perm10, :], qp_dec,
        inputs.key_positions[:, perm10], vm_orig_dec[:, :, perm10],
        inputs.scaling, 0, hidden_states=h_dec, indexer_state=cache_perm,
    )
    dec_out_orig = be(in_dec_orig)
    dec_out_perm = be(in_dec_perm)
    torch.testing.assert_close(dec_out_perm.output, dec_out_orig.output, atol=1e-5, rtol=1e-4)
    assert dec_out_orig.selected_positions is not None and dec_out_perm.selected_positions is not None
    assert torch.equal(dec_out_orig.selected_positions, dec_out_perm.selected_positions)

    # Permuted tied boundary scores must also produce identical selected logical positions
    perm8 = torch.tensor([5, 1, 7, 3, 0, 6, 2, 4], dtype=torch.long)
    _, tied_pos_perm = select_topk_tokens_from_scores(
        tied_scores[:, :, perm8], tied_kpos[:, perm8], tied_mask[:, :, perm8], token_budget=4, return_positions=True
    )
    assert torch.equal(tied_pos_orig, tied_pos_perm)
    assert out_orig.selected_positions is not None
    assert torch.equal(out_orig.selected_positions, pos_orig)


def test_indexer_edge_cases_k0_empty_single_token_and_duplicates() -> None:
    scores = torch.tensor([[[1.0, 2.0, 3.0], [0.5, 0.2, 0.1], [0.0, 0.0, 0.0]]])
    kpos = torch.tensor([[0, 1, -1]], dtype=torch.long)
    valid = torch.tensor([[[True, False, False], [True, True, False], [False, False, False]]])

    sel0, pos0 = select_topk_tokens_from_scores(scores, kpos, valid, token_budget=0, return_positions=True)
    assert not sel0.any() and pos0 is not None and pos0.shape == (1, 3, 0)

    sel2, pos2 = select_topk_tokens_from_scores(scores, kpos, valid, token_budget=2, return_positions=True)
    assert pos2 is not None
    assert sel2[0, 0].tolist() == [True, False, False]
    assert sel2[0, 1].tolist() == [True, True, False]
    assert not sel2[0, 2].any()
    assert pos2[0, 2].tolist() == [-1, -1]

    # Empty Tk==0 handling
    e_sel, e_pos = select_topk_tokens_from_scores(
        torch.empty(1, 2, 0), torch.empty(1, 0, dtype=torch.long), torch.empty(1, 2, 0, dtype=torch.bool), 4, return_positions=True
    )
    assert e_sel.shape == (1, 2, 0) and e_pos is not None and (e_pos == -1).all()


def test_kl_loss_finiteness_gradients_and_chunked_vs_unchunked_exactness() -> None:
    # 1. Edge rows: all-invalid, 1-valid, 4-valid
    logits = torch.randn(1, 3, 4, requires_grad=True)
    teacher = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.5, 0.25, 0.15, 0.10]]])
    mask = torch.tensor([[[False, False, False, False], [True, False, False, False], [True, True, True, True]]])
    kl, cnt = compute_indexer_kl_loss(logits, teacher, mask)
    assert cnt == 1 and torch.isfinite(kl)
    kl.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert torch.equal(logits.grad[0, :2], torch.zeros(2, 4))

    # 2. Exact zero when distributions match
    p = torch.tensor([[[0.2, 0.8, 0.0]]])
    q_logits = torch.log(torch.tensor([[[0.2, 0.8, 1e-12]]]))
    m2 = torch.tensor([[[True, True, False]]])
    kl0, cnt0 = compute_indexer_kl_loss(q_logits, p, m2)
    assert cnt0 == 1 and float(kl0.item()) < 1e-6

    # 3. Chunked k_leaf backward matches full unchunked autograd across every Indexer param
    model_a = _build_tiny_qwen3(seed=42)
    model_b = _build_tiny_qwen3(seed=42)
    bank_unchunked = _tiny_indexer_bank(model_a, seed=99)
    bank_chunked = copy.deepcopy(bank_unchunked)
    input_ids = torch.randint(0, 256, (1, 17), dtype=torch.long)

    be_unchunked = DenseDistillationBackend(bank_unchunked, grad_accum_steps=1, backward_enabled=True)
    ad_unchunked = Qwen3Adapter(query_chunk_size=None, attention_backend=be_unchunked)
    ad_unchunked.install(model_a)
    with torch.no_grad():
        _ = model_a.model(input_ids=input_ids, use_cache=False)

    be_chunked = DenseDistillationBackend(bank_chunked, grad_accum_steps=1, backward_enabled=True)
    ad_chunked = Qwen3Adapter(query_chunk_size=5, attention_backend=be_chunked)
    ad_chunked.install(model_b)
    with torch.no_grad():
        _ = model_b.model(input_ids=input_ids, use_cache=False)

    for (name, p_u), (_n2, p_c) in zip(bank_unchunked.named_parameters(), bank_chunked.named_parameters()):
        assert p_u.grad is not None and p_c.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p_c.grad).all(), f"Non-finite grad on {name}"
        assert p_c.grad.abs().sum().item() > 0.0, f"Zero grad on {name}"
        torch.testing.assert_close(p_c.grad, p_u.grad, atol=1e-5, rtol=1e-4, msg=f"Grad mismatch on {name}")


def test_distillation_backbone_invariance_and_kl_reduction() -> None:
    model = _build_tiny_qwen3(seed=7)
    sha_before = compute_backbone_fingerprint(model)
    bank = _tiny_indexer_bank(model, seed=13)
    bank.train()

    be = DenseDistillationBackend(bank, grad_accum_steps=1, backward_enabled=True)
    adapter = Qwen3Adapter(query_chunk_size=8, attention_backend=be)
    adapter.install(model)

    opt = torch.optim.AdamW(bank.parameters(), lr=3e-3)
    seq = torch.randint(0, 256, (1, 32), dtype=torch.long)

    kl_history: list[float] = []
    for _step in range(15):
        opt.zero_grad(set_to_none=True)
        be.reset_step_stats()
        with torch.no_grad():
            _ = model.model(input_ids=seq, use_cache=False)
        kl_history.append(sum(be.last_layer_kl.values()) / len(be.last_layer_kl))
        opt.step()

    adapter.uninstall(model)
    sha_after = compute_backbone_fingerprint(model)
    assert sha_before == sha_after
    for p in model.parameters():
        assert p.grad is None

    assert kl_history[-1] < kl_history[0] * 0.6


def test_indexer_prefill_vs_sequential_decode_and_cache_isolation() -> None:
    model = _build_tiny_qwen3(seed=42)
    bank = _tiny_indexer_bank(model, seed=21)
    bank.eval()

    backend = IndexedSparseAttentionBackend(
        bank, token_budget=6, return_selected_positions=True, record_last_scores=True
    )
    adapter = Qwen3Adapter(query_chunk_size=4, attention_backend=backend)
    adapter.install(model)

    ids = torch.randint(0, 256, (1, 14), dtype=torch.long)
    full_logits = model(input_ids=ids, use_cache=False).logits

    cache_a = DynamicCache()
    _ = model(input_ids=ids[:, :9], cache=cache_a, use_cache=True)
    dec_logits: list[torch.Tensor] = []
    for step in range(9, 14):
        out_step = model(input_ids=ids[:, step : step + 1], cache=cache_a, use_cache=True)
        dec_logits.append(out_step.logits)
    seq_logits = torch.cat(dec_logits, dim=1)
    torch.testing.assert_close(seq_logits, full_logits[:, 9:, :], atol=1e-4, rtol=1e-4)

    # Independent cache B remains completely isolated from cache A
    ids_b = torch.randint(0, 256, (1, 10), dtype=torch.long)
    cache_b = DynamicCache()
    out_b1 = model(input_ids=ids_b, cache=cache_b, use_cache=True).logits
    out_b_ref = model(input_ids=ids_b, use_cache=False).logits
    torch.testing.assert_close(out_b1, out_b_ref, atol=1e-4, rtol=1e-4)
    assert len(adapter._indexer_caches) >= 1
    adapter.reset_state()
    assert len(adapter._indexer_caches) == 0


def test_indexer_checkpoint_roundtrip_and_diagnostics(tmp_path: Path) -> None:
    model = _build_tiny_qwen3(seed=3)
    bank = _tiny_indexer_bank(model, seed=5)
    ckpt = tmp_path / "idx.pt"
    bank.save_checkpoint(ckpt, metadata={"tokens_seen": 1234, "seed": 42})
    loaded, meta = IndexerBank.load_checkpoint(ckpt)
    assert meta["tokens_seen"] == 1234
    for (k1, v1), (k2, v2) in zip(bank.state_dict().items(), loaded.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)

    # Known exact Candidate Recall and Mass Recall check
    diag = SparseEvalDiagnostics(token_budget=2, collect_quantiles=True)
    idx_scores = torch.tensor([[[10.0, 5.0, 1.0, 0.0], [10.0, 0.0, 5.0, 1.0]]])
    teacher = torch.tensor([[[0.5, 0.3, 0.15, 0.05], [0.6, 0.3, 0.08, 0.02]]])
    eff = torch.ones((1, 2, 4), dtype=torch.bool)
    # Row 0 selects {0,1} (exact match with Oracle {0,1} -> CR=1.0, MR=0.80)
    # Row 1 selects {0,2} (Oracle={0,1} -> CR=0.5, MR=0.68)
    sel = torch.tensor([[[True, True, False, False], [True, False, True, False]]])
    diag.record_chunk(0, idx_scores, teacher, eff, sel)
    g = diag.summary()["global"]
    assert g is not None
    assert abs(g["candidate_recall_eligible_mean"] - 0.75) < 1e-6
    assert abs(g["mass_recall_eligible_mean"] - 0.74) < 1e-6
    assert g["effective_tokens_min"] == 2 and g["effective_tokens_max"] == 2


def test_indexer_xpu_smoke_if_available() -> None:
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("XPU not available")
    dev = torch.device("xpu", 0)
    model = _build_tiny_qwen3(seed=42).to(device=dev, dtype=torch.bfloat16)
    bank = _tiny_indexer_bank(model, seed=19).to(device=dev, dtype=torch.float32)

    seq = torch.randint(0, 256, (1, 16), dtype=torch.long, device=dev)
    be_train = DenseDistillationBackend(bank, grad_accum_steps=1, backward_enabled=True)
    adapter = Qwen3Adapter(query_chunk_size=6, attention_backend=be_train)
    adapter.install(model)
    with torch.no_grad():
        _ = model.model(input_ids=seq, use_cache=False)
    for p in bank.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    diag = SparseEvalDiagnostics(token_budget=6, collect_quantiles=True)
    be_eval = IndexedSparseAttentionBackend(bank, token_budget=6, diagnostics=diag)
    adapter.set_attention_backend(be_eval)
    with torch.no_grad():
        out = model(input_ids=seq, use_cache=False)
    assert torch.isfinite(out.logits).all()
    g = diag.summary()["global"]
    assert g is not None and g["query_count"] == 32


def test_train_corpus_disjoint_from_eval_if_present() -> None:
    train_path = Path("data/train_corpus_v1/train.jsonl")
    if not train_path.exists():
        pytest.skip("data/train_corpus_v1/train.jsonl not yet constructed")

    train_recs = load_corpus_split(Path("data/train_corpus_v1"), "train")
    dev_hashes = {r["text_sha256"] for r in load_corpus_split(Path("data/eval_corpus_v1"), "dev")}
    test_hashes = {r["text_sha256"] for r in load_corpus_split(Path("data/eval_corpus_v1"), "test")}
    train_hashes = {r["text_sha256"] for r in train_recs}

    assert len(train_hashes) == len(train_recs)
    assert len(train_hashes & dev_hashes) == 0
    assert len(train_hashes & test_hashes) == 0


def test_positive_head_weights_scale_invariance_under_large_outliers() -> None:
    set_seed(42)
    spec = ModelSpec(
        "tiny",
        num_layers=1,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=16,
        hidden_size=64,
        max_position_embeddings=64,
        rope_theta=10000.0,
        vocab_size=100,
    )
    cfg = IndexerConfig(head_dim=16, use_head_weights=True, positive_head_weights=True)
    bank = IndexerBank.from_model_spec(spec, cfg)
    layer = bank.get_layer(0)

    h = torch.randn(1, 8, 64)
    h_scaled = h * 100.0
    pos = torch.arange(8, dtype=torch.long).unsqueeze(0)

    w_base = layer.project_w(h)
    w_scaled = layer.project_w(h_scaled)
    assert w_base is not None and w_scaled is not None
    torch.testing.assert_close(w_base, w_scaled, atol=1e-5, rtol=1e-5)
    assert bool((w_scaled > 0.0).all().item())
    assert bool((w_scaled < 10.0).all().item())

    k_idx = layer.project_k(h_scaled, pos)
    scores = layer.score_chunk(h_scaled, pos, k_idx)
    assert bool((scores >= 0.0).all().item())

