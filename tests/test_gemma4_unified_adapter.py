from __future__ import annotations

from types import SimpleNamespace

import pytest

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.kernels.torch_reference import dense_attention_reference


def test_gemma4_unified_conditional_root_resolves_language_model():
    target = object()
    model = SimpleNamespace(config=SimpleNamespace(model_type="gemma4_unified"), model=SimpleNamespace(language_model=target))
    assert Gemma4Adapter()._decoder(model) is target  # type: ignore[arg-type]


def test_gemma4_unified_text_root_resolves_model():
    target = object()
    model = SimpleNamespace(config=SimpleNamespace(model_type="gemma4_unified_text"), model=target)
    assert Gemma4Adapter()._decoder(model) is target  # type: ignore[arg-type]


def test_gemma4_unified_num_kv_shared_layers_nonzero_does_not_change_native_slicing_contract():
    torch = pytest.importorskip("torch"); transformers = pytest.importorskip("transformers"); Gemma4UnifiedTextConfig = transformers.Gemma4UnifiedTextConfig; Gemma4UnifiedForCausalLM = transformers.Gemma4UnifiedForCausalLM
    cfg = Gemma4UnifiedTextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=1, layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"], num_kv_shared_layers=1, attn_implementation="eager")
    model = Gemma4UnifiedForCausalLM(cfg).eval(); model.config._attn_implementation = "eager"; model.model.config._attn_implementation = "eager"
    for p in model.parameters(): p.requires_grad_(False)
    adapter = Gemma4Adapter(); adapter.set_attention_backend(dense_attention_reference); adapter.install(model)
    try:
        with torch.inference_mode(): output = model(input_ids=torch.tensor([[1, 2, 3, 4]]), use_cache=False, logits_to_keep=1).logits
        assert output.shape[-1] == cfg.vocab_size and bool(torch.isfinite(output).all())
    finally: adapter.uninstall(model)


def test_tiny_gemma4_unified_all_candidate_no_quantization_dense_hhsa_numeric_match():
    torch = pytest.importorskip("torch")
    Gemma4UnifiedTextConfig = pytest.importorskip("transformers").Gemma4UnifiedTextConfig
    Gemma4UnifiedForCausalLM = pytest.importorskip("transformers").Gemma4UnifiedForCausalLM
    StaticCache = pytest.importorskip("transformers").StaticCache
    IndexerBank = pytest.importorskip("hhsa.core.indexer").IndexerBank
    IndexerConfig = pytest.importorskip("hhsa.core.indexer").IndexerConfig
    StaticFusedSparseBackend = pytest.importorskip("hhsa.cache.hybrid_static_graph").StaticFusedSparseBackend

    S = 8; K = S + 1
    cfg = Gemma4UnifiedTextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=1,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True, num_kv_shared_layers=0, max_position_embeddings=256,
        sliding_window=32, pad_token_id=0, eos_token_id=1, bos_token_id=2,
        tie_word_embeddings=False, attn_implementation="eager",
    )
    model = Gemma4UnifiedForCausalLM(cfg).eval()
    model.config._attn_implementation = "eager"; model.model.config._attn_implementation = "eager"
    for p in model.parameters():
        p.requires_grad_(False)

    adapter = Gemma4Adapter(); spec = adapter.get_model_spec(model); layers = adapter.full_attention_layers(model)
    actual_d = int(model.model.layers[layers[0]].self_attn.head_dim)
    ids = torch.tensor([list(range(1, S + 1))]); fixed = torch.tensor([[S + 1]])
    prefill_pos = torch.arange(S); decode_pos = torch.tensor([S]); max_cache_len = 32
    k_map = {lid: K for lid in layers}; c_map = {lid: K for lid in layers}

    def paired_run(cache: object) -> tuple[object, object]:
        with torch.inference_mode():
            prefill = model(
                input_ids=ids, cache_position=prefill_pos, cache=cache, use_cache=True, logits_to_keep=1
            ).logits
            decode = model(
                input_ids=fixed, cache_position=decode_pos, cache=cache, use_cache=True, logits_to_keep=1
            ).logits
        return prefill, decode

    dense_cache = StaticCache(config=model.config, max_cache_len=max_cache_len, dtype=torch.float32)
    dense_prefill, dense_decode = paired_run(dense_cache)

    idx_cfg = IndexerConfig(
        num_q_heads=int(spec.num_q_heads), num_k_heads=int(spec.num_kv_heads),
        head_dim=actual_d, block_size=1, rope_theta=float(spec.rope_theta or 1_000_000.0),
    )
    bank = IndexerBank.from_model_spec(spec, idx_cfg, sparse_layers=list(layers)).eval()
    for p in bank.parameters():
        p.requires_grad_(False)
    backend = StaticFusedSparseBackend(
        indexer_bank=bank, full_attention_layers=layers, follower_to_leader={}, max_cache_len=max_cache_len,
        token_budget=K, candidate_budget=K, mandatory_sink_blocks=1, dtype=torch.float32,
        device=torch.device("cpu"), enable_partial_graph=False, kivi_num_splits=1, bf16_num_splits=1,
        use_int8_indexer=False, num_q_heads=int(spec.num_q_heads), head_dim=actual_d,
        token_budget_per_layer=k_map, candidate_budget_per_leader=c_map,
    )
    adapter.install(model); adapter.set_attention_backend(backend)
    try:
        hhsa_cache = StaticCache(config=model.config, max_cache_len=max_cache_len, dtype=torch.float32)
        hhsa_prefill, hhsa_decode = paired_run(hhsa_cache)
    finally:
        adapter.uninstall(model)

    assert backend.token_budget_per_layer == k_map
    assert backend.candidate_budget_per_leader == c_map
    torch.testing.assert_close(hhsa_prefill, dense_prefill, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(hhsa_decode, dense_decode, atol=1e-4, rtol=1e-4)
    assert float((dense_decode - hhsa_decode).abs().max()) < 1e-5
    assert backend._audit_counts["silent_fallbacks"] == 0
    assert backend._audit_counts["kivi_decode_calls"] == 0
    assert backend._audit_counts["int8_leader_calls"] == 0
    assert backend._audit_counts["bf16_splitk_decode_calls"] == 0


def test_existing_gemma4_types_still_resolve_and_unknown_types_raise():
    target = object()
    assert Gemma4Adapter()._decoder(SimpleNamespace(config=SimpleNamespace(model_type="gemma4"), model=SimpleNamespace(language_model=target))) is target  # type: ignore[arg-type]
    assert Gemma4Adapter()._decoder(SimpleNamespace(config=SimpleNamespace(model_type="gemma4_text"), model=target)) is target  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Gemma4Adapter()._decoder(SimpleNamespace(config=SimpleNamespace(model_type="gemma4_unified_extra"), model=SimpleNamespace()))  # type: ignore[arg-type]
