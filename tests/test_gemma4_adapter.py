"""Phase 8D Gemma 4 E2B host onboarding: adapter contract and Wave 1 runtime.

These tests build a tiny but *real* ``Gemma4ForConditionalGeneration`` (``global_head_dim=512``,
``num_kv_shared_layers=2``, per-layer inputs / PLE) instead of mocking the architecture, so the
Gemma 4-specific behaviour is exercised end to end:

* ``Gemma4Adapter`` resolves ``model.model.language_model`` (multimodal ``gemma4``) and
  ``model.model`` (text-only ``gemma4_text``), reports the global-attention geometry
  (``head_dim=512``, MQA ``Hkv=1``) rather than the sliding-layer one, and accepts both
  ``eager`` and ``sdpa``.
* FP32 dense parity, causal suffix invariance, and cached Prefill + Decode equivalence with
  ``logits_to_keep=1`` on the native KV-shared layers.
* The KV-shared pass-through: Gemma 4 normally slices the prompt to the last token before the
  KV-shared layers when ``logits_to_keep=1``. HHSA must keep every prompt token so
  ``IndexerKVCache`` reaches the prompt length on those layers and Decode can select them.
* ``_unpadded_depth`` reports ``all_valid_mask=True`` for unpadded eager forwards, and the Wave 1
  ``Phase5ReuseBackend(fast_runtime=True, prefill_mode='dense_sdpa')`` dispatches dense Prefill
  plus fast Decode on an ``sdpa`` Gemma 4 host.
* ``triton_sparse_attention`` accepts ``D=Dv=512`` and still rejects a wider head dimension.
"""

from __future__ import annotations

import pytest
import torch
from transformers import (
    Gemma4Config,
    Gemma4ForCausalLM,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
)
from transformers.cache_utils import DynamicCache

from hhsa.adapters.base import BaseModelAdapter
from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.core.contracts import AttentionInputs, AttentionOutput, ModelSpec
from hhsa.core.indexer import IndexerBank, IndexerConfig, IndexerKVCache
from hhsa.core.phase5_reuse import Phase5Config, Phase5ReuseBackend
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.kernels.triton_sparse import (
    TRITON_AVAILABLE,
    triton_available,
    triton_sparse_attention,
)
from hhsa.utils.device import set_seed

VOCAB = 64
HIDDEN = 64
INTERMEDIATE = 128
NUM_LAYERS = 4
NUM_HEADS = 2
NUM_KV_HEADS = 1
SLIDING_HEAD_DIM = 16
GLOBAL_HEAD_DIM = 512
NUM_KV_SHARED_LAYERS = 2
PER_LAYER_INPUT_DIM = 8
MAX_POSITIONS = 1024
FULL_ATTENTION_LAYERS = (1, 2, 3)
KV_SHARED_FULL_ATTENTION_LAYERS = (2, 3)

PROMPT_LEN = 16
DECODE_STEPS = 3
BLOCK_SIZE = 4
TOKEN_BUDGET = 8
CANDIDATE_BUDGET = 16

# FP32 small-model tolerance from AGENTS.md Section 14 (the same value the hybrid tests use).
ATOL = 1e-5
RTOL = 1e-4


def _text_config(attn_implementation: str) -> Gemma4TextConfig:
    """Tiny Gemma 4 text config with E2B's full-attention geometry and trailing KV sharing."""

    return Gemma4TextConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=NUM_HEADS,
        # E2B is MQA for every mixer: one KV head, 512-wide global attention.
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=SLIDING_HEAD_DIM,
        global_head_dim=GLOBAL_HEAD_DIM,
        num_global_key_value_heads=NUM_KV_HEADS,
        attention_k_eq_v=False,
        layer_types=["sliding_attention", *(["full_attention"] * (NUM_LAYERS - 1))],
        num_kv_shared_layers=NUM_KV_SHARED_LAYERS,
        hidden_size_per_layer_input=PER_LAYER_INPUT_DIM,
        vocab_size_per_layer_input=VOCAB,
        max_position_embeddings=MAX_POSITIONS,
        final_logit_softcapping=30.0,
        tie_word_embeddings=True,
        attn_implementation=attn_implementation,
    )


def _conditional_model(attn_implementation: str = "sdpa") -> Gemma4ForConditionalGeneration:
    """Tiny real ``Gemma4ForConditionalGeneration`` (text path only, no vision/audio towers)."""

    set_seed(42)
    config = Gemma4Config(
        text_config=_text_config(attn_implementation),
        vision_config=None,
        audio_config=None,
        tie_word_embeddings=True,
    )
    model = Gemma4ForConditionalGeneration(config).eval()
    # `PreTrainedModel` resolves/overwrites the text attention implementation during
    # construction, so pin the requested in-tree implementation afterwards as well.
    model.config.text_config._attn_implementation = attn_implementation
    model.model.language_model.config._attn_implementation = attn_implementation
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _text_model(attn_implementation: str = "eager") -> Gemma4ForCausalLM:
    """Tiny real text-only ``Gemma4ForCausalLM`` (``gemma4_text`` branch of ``_decoder``)."""

    set_seed(42)
    model = Gemma4ForCausalLM(_text_config(attn_implementation)).eval()
    # Same construction-time override as the multimodal wrapper above.
    model.config._attn_implementation = attn_implementation
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _tokens(length: int) -> torch.LongTensor:
    return (torch.arange(1, length + 1, dtype=torch.long) % VOCAB).view(1, -1)


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)


def _indexer_bank(spec: ModelSpec) -> IndexerBank:
    """Build a small FP32 IndexerBank on the host's full-attention layers only."""

    config = IndexerConfig(
        num_q_heads=NUM_HEADS,
        num_k_heads=1,
        head_dim=16,
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        # `from_model_spec` replaces this with the host's full-attention RoPE theta (1e6).
        rope_theta=1.0,
        block_size=BLOCK_SIZE,
        teacher_pool="sum",
    )
    bank = IndexerBank.from_model_spec(
        spec, config, sparse_layers=list(FULL_ATTENTION_LAYERS)
    ).eval()
    for parameter in bank.parameters():
        parameter.requires_grad_(False)
    return bank


def _cached_token_length(state: IndexerKVCache, layer_idx: int) -> int:
    """Logical cached Indexer-key length for ``layer_idx`` (token buffer or block bookkeeping)."""

    keys = state._keys.get(layer_idx)
    if keys is not None:
        return int(keys.shape[2])
    seen = state._tokens_seen.get(layer_idx)
    assert seen is not None, f"layer {layer_idx} has no IndexerKVCache state"
    return int(seen)


def _slice_probe() -> tuple[torch.Tensor, torch.Tensor, dict, dict]:
    """Inputs shaped like the ones Gemma 4's native KV-shared slicing consumes."""

    hidden = torch.zeros(1, 4, HIDDEN)
    per_layer_inputs = torch.zeros(1, 4, NUM_LAYERS, PER_LAYER_INPUT_DIM)
    cos = torch.zeros(1, 4, 8)
    sin = torch.zeros(1, 4, 8)
    position_embeddings = {
        "full_attention": (cos, sin),
        "sliding_attention": (cos, sin),
    }
    causal_mask_mapping = {
        "full_attention": torch.zeros(1, 1, 4, 4),
        "sliding_attention": torch.zeros(1, 1, 4, 4),
    }
    return hidden, per_layer_inputs, position_embeddings, causal_mask_mapping


def _slice_probe_length(decoder: torch.nn.Module) -> int:
    """Run the decoder's KV-shared slicing hook on the probe and return the hidden seq length."""

    hidden, per_layer_inputs, position_embeddings, causal_mask_mapping = _slice_probe()
    sliced, _ple, _pos, _mask = decoder._maybe_slice_kv_shared_inputs(
        hidden,
        per_layer_inputs,
        position_embeddings,
        causal_mask_mapping,
        1,
        cache=None,
    )
    return int(sliced.shape[1])


class _RecordingDenseBackend:
    """Dense reference backend that records the adapter's ``all_valid_mask`` hint."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, bool, torch.Tensor]] = []

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: object | None = None,
    ) -> AttentionOutput:
        self.calls.append(
            (int(inputs.layer_idx), bool(inputs.all_valid_mask), inputs.valid_mask.clone())
        )
        return dense_attention_reference(
            inputs, query_chunk_size=query_chunk_size, observer=observer  # type: ignore[arg-type]
        )


def test_tiny_host_shape_and_model_spec() -> None:
    """The fixture is a real E2B-shaped host and the adapter reports its global geometry."""

    model = _conditional_model("sdpa")
    decoder = model.model.language_model

    assert model.config.model_type == "gemma4"
    assert model.config.text_config.kv_sharing_modes == ["store", "store", "reuse", "reuse"]
    assert decoder.hidden_size_per_layer_input == PER_LAYER_INPUT_DIM
    assert hasattr(decoder, "embed_tokens_per_layer")
    assert [layer.self_attn.head_dim for layer in decoder.layers] == [
        SLIDING_HEAD_DIM,
        GLOBAL_HEAD_DIM,
        GLOBAL_HEAD_DIM,
        GLOBAL_HEAD_DIM,
    ]
    assert [layer.self_attn.num_key_value_groups for layer in decoder.layers] == [2, 2, 2, 2]
    assert [layer.self_attn.is_kv_shared_layer for layer in decoder.layers] == [
        False,
        False,
        True,
        True,
    ]

    adapter = Gemma4Adapter()
    assert isinstance(adapter, BaseModelAdapter)
    assert adapter.model_family == "gemma4"
    assert adapter.full_attention_layers(model) == FULL_ATTENTION_LAYERS
    assert adapter._decoder(model) is decoder

    spec = adapter.get_model_spec(model)
    assert isinstance(spec, ModelSpec)
    assert spec.model_family == "gemma4"
    assert spec.num_layers == NUM_LAYERS
    assert spec.num_q_heads == NUM_HEADS
    assert spec.num_kv_heads == NUM_KV_HEADS
    # Global (full-attention) geometry, not the 16-wide sliding-layer head dimension.
    assert spec.head_dim == GLOBAL_HEAD_DIM
    assert spec.hidden_size == HIDDEN
    assert spec.max_position_embeddings == MAX_POSITIONS
    assert spec.rope_theta == pytest.approx(1_000_000.0)
    assert spec.vocab_size == VOCAB


def test_text_only_decoder_branch() -> None:
    """``gemma4_text`` resolves ``model.model`` and produces the same spec shape."""

    model = _text_model()
    assert model.config.model_type == "gemma4_text"
    adapter = Gemma4Adapter()
    assert adapter._decoder(model) is model.model
    spec = adapter.get_model_spec(model)
    assert spec.head_dim == GLOBAL_HEAD_DIM
    assert spec.num_kv_heads == NUM_KV_HEADS
    assert spec.num_layers == NUM_LAYERS
    assert spec.hidden_size == HIDDEN


@pytest.mark.parametrize("impl", ["eager", "sdpa"])
def test_fp32_dense_parity_and_clean_uninstall(impl: str) -> None:
    """Install accepts eager/sdpa, preserves dense outputs, and restores the native model."""

    model = _conditional_model(impl)
    decoder = model.model.language_model
    tokens = _tokens(PROMPT_LEN)
    with torch.inference_mode():
        native = model(tokens, use_cache=False).logits

    # Native behaviour before install: the KV-shared slicing optimization trims the prompt.
    assert _slice_probe_length(decoder) == 1

    adapter = Gemma4Adapter()
    model = adapter.install(model)
    try:
        # The pass-through keeps every token visible to the KV-shared full-attention layers.
        assert _slice_probe_length(decoder) == 4
        for layer_idx in FULL_ATTENTION_LAYERS:
            attention = decoder.layers[layer_idx].self_attn
            assert attention._hhsa_adapter is adapter
            assert attention.config._attn_implementation == "hhsa_full_attention"
        # The sliding layer is not hijacked.
        assert not hasattr(decoder.layers[0].self_attn, "_hhsa_adapter")

        with torch.inference_mode():
            actual = model(tokens, use_cache=False).logits
        _assert_close(actual, native)
        # Balanced context tracking: no unpadded depth leaks out of the guarded forward.
        assert adapter._unpadded_depth.get() == 0
    finally:
        model = adapter.uninstall(model)

    # Clean uninstall: native slicing, configs, hooks and per-cache state are all restored.
    assert _slice_probe_length(decoder) == 1
    for layer_idx in FULL_ATTENTION_LAYERS:
        attention = decoder.layers[layer_idx].self_attn
        assert not hasattr(attention, "_hhsa_adapter")
        assert attention.config._attn_implementation == impl
    assert len(adapter._indexer_caches) == 0
    with torch.inference_mode():
        restored = model(tokens, use_cache=False).logits
    _assert_close(restored, native)

    # The same adapter instance can be installed again after a clean uninstall.
    model = adapter.install(model)
    try:
        with torch.inference_mode():
            _assert_close(model(tokens, use_cache=False).logits, native)
    finally:
        adapter.uninstall(model)


def test_guard_failure_leaves_context_balanced() -> None:
    """A rejected padded/packed forward must not leak the unpadded-depth counter."""

    model = _conditional_model("sdpa")
    adapter = Gemma4Adapter()
    model = adapter.install(model)
    try:
        with pytest.raises(ValueError, match="unpadded"):
            with torch.inference_mode():
                model(_tokens(4), attention_mask=torch.ones((1, 4), dtype=torch.long))
        assert adapter._unpadded_depth.get() == 0
        assert adapter._forward_pools.get() == ()
        # The adapter still works after the rejected call.
        with torch.inference_mode():
            logits = model(_tokens(4), use_cache=False).logits
        assert torch.isfinite(logits).all()
    finally:
        adapter.uninstall(model)


def test_causal_suffix_invariance() -> None:
    """Changing the future suffix must not move the prefix logits."""

    model = _conditional_model("sdpa")
    tokens = _tokens(PROMPT_LEN)
    prefix = 9
    perturbed = tokens.clone()
    perturbed[:, prefix:] = (perturbed[:, prefix:] + 7) % VOCAB

    adapter = Gemma4Adapter()
    model = adapter.install(model)
    try:
        with torch.inference_mode():
            original = model(tokens, use_cache=False).logits
            changed = model(perturbed, use_cache=False).logits
    finally:
        adapter.uninstall(model)

    _assert_close(changed[:, :prefix], original[:, :prefix])


@pytest.mark.parametrize("impl", ["eager", "sdpa"])
def test_prefill_decode_equivalence_and_kv_shared_indexer_length(impl: str) -> None:
    """Cached Prefill+Decode with ``logits_to_keep=1`` matches the dense forward.

    A dense-limit Phase 5 backend (token budget >= sequence length) selects every token, so the
    sparse path is numerically equivalent to dense attention while still writing ``IndexerKVCache``.
    The native Gemma 4 slicing optimization would drop tokens 0..T-2 before the KV-shared layers;
    the adapter pass-through must keep ``_tokens_seen`` at the prompt length instead.
    """

    model = _conditional_model(impl)
    tokens = _tokens(PROMPT_LEN + DECODE_STEPS)
    with torch.inference_mode():
        reference = model(tokens, use_cache=False).logits

    adapter = Gemma4Adapter()
    model = adapter.install(model)
    try:
        spec = adapter.get_model_spec(model)
        backend = Phase5ReuseBackend(
            _indexer_bank(spec),
            Phase5Config(
                group_size=1,
                candidate_budget=PROMPT_LEN + DECODE_STEPS,
                token_budget=PROMPT_LEN + DECODE_STEPS,
                default_follower_mode="reindex",
                fast_runtime=False,
                strict_validation=True,
                prefill_mode="sparse",
                mandatory_sink_blocks=0,
            ),
        )
        adapter.set_attention_backend(backend)
        cache = DynamicCache(config=model.config.get_text_config())
        with torch.inference_mode():
            output = model(
                tokens[:, :PROMPT_LEN],
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            state = adapter._indexer_caches[cache]
            for layer_idx in KV_SHARED_FULL_ATTENTION_LAYERS:
                assert _cached_token_length(state, layer_idx) == PROMPT_LEN
            _assert_close(output.logits[:, -1], reference[:, PROMPT_LEN - 1])

            for position in range(PROMPT_LEN, PROMPT_LEN + DECODE_STEPS):
                output = model(
                    tokens[:, position : position + 1],
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                _assert_close(output.logits[:, -1], reference[:, position])
                for layer_idx in KV_SHARED_FULL_ATTENTION_LAYERS:
                    assert _cached_token_length(state, layer_idx) == position + 1
    finally:
        adapter.uninstall(model)


def test_eager_unpadded_forward_reports_all_valid_mask() -> None:
    """Eager builds a 4D causal mask, yet an unpadded forward is still marked all-valid."""

    model = _conditional_model("eager")
    adapter = Gemma4Adapter()
    backend = _RecordingDenseBackend()
    adapter.set_attention_backend(backend)
    model = adapter.install(model)
    try:
        with torch.inference_mode():
            model(_tokens(PROMPT_LEN), use_cache=False)
    finally:
        adapter.uninstall(model)

    assert {layer_idx for layer_idx, _, _ in backend.calls} == set(FULL_ATTENTION_LAYERS)
    # The eager interface really materialized a causal mask: the first query row cannot see
    # the future keys. `all_valid_mask` must nevertheless mean "no padding", not "dense causal".
    assert any(not bool(mask[0, 0].all()) for _, _, mask in backend.calls), "eager mask missing"
    assert all(all_valid for _, all_valid, _ in backend.calls), backend.calls


def test_wave1_fast_runtime_dispatches_dense_prefill_and_fast_decode_on_sdpa() -> None:
    """``fast_runtime=True`` + ``prefill_mode='dense_sdpa'`` reaches both Wave 1 counters."""

    model = _conditional_model("sdpa")
    adapter = Gemma4Adapter()
    model = adapter.install(model)
    try:
        spec = adapter.get_model_spec(model)
        backend = Phase5ReuseBackend(
            _indexer_bank(spec),
            Phase5Config(
                group_size=2,
                candidate_budget=CANDIDATE_BUDGET,
                token_budget=TOKEN_BUDGET,
                default_follower_mode="reuse",
                fast_runtime=True,
                strict_validation=False,
                prefill_mode="dense_sdpa",
                mandatory_sink_blocks=0,
            ),
        )
        adapter.set_attention_backend(backend)
        tokens = _tokens(PROMPT_LEN + DECODE_STEPS)
        cache = DynamicCache(config=model.config.get_text_config())
        with torch.inference_mode():
            output = model(
                tokens[:, :PROMPT_LEN],
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            assert torch.isfinite(output.logits).all()
            assert backend.runtime_stats["dense_prefill_calls"] == len(FULL_ATTENTION_LAYERS)
            assert backend.runtime_stats["fast_decode_calls"] == 0
            assert backend.runtime_stats["legacy_calls"] == 0

            for position in range(PROMPT_LEN, PROMPT_LEN + DECODE_STEPS):
                output = model(
                    tokens[:, position : position + 1],
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                assert torch.isfinite(output.logits).all()

            state = adapter._indexer_caches[cache]
            # Layer 3 is a group leader, so it keeps updating the shared Indexer cache.
            assert _cached_token_length(state, 3) == PROMPT_LEN + DECODE_STEPS
        stats = backend.runtime_stats
        assert stats["dense_prefill_calls"] > 0
        assert stats["fast_decode_calls"] > 0
        assert stats["fast_calls"] > 0
        assert stats["legacy_calls"] == 0
    finally:
        adapter.uninstall(model)


def test_install_rejects_unsupported_attention_implementation() -> None:
    """Only the in-tree eager/sdpa implementations may be replaced."""

    model = _conditional_model("eager")
    model.model.language_model.config._attn_implementation = "flex_attention"
    adapter = Gemma4Adapter()
    with pytest.raises(ValueError):
        adapter.install(model)
    assert adapter._model is None
    for layer_idx in FULL_ATTENTION_LAYERS:
        assert not hasattr(model.model.language_model.layers[layer_idx].self_attn, "_hhsa_adapter")


def test_install_lifecycle_errors() -> None:
    """Double install and uninstall-without-install keep the established error contract."""

    model = _conditional_model("eager")
    adapter = Gemma4Adapter()
    adapter.install(model)
    try:
        with pytest.raises(RuntimeError, match="Uninstall"):
            adapter.install(model)
    finally:
        adapter.uninstall(model)
    with pytest.raises(ValueError, match="not installed"):
        adapter.uninstall(model)


def test_triton_sparse_attention_head_dim_guard_accepts_512(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pure-Python head-dim guard must allow 512 and keep rejecting wider dims.

    CUDA is unavailable on the local runner; the guard runs before the kernel launch, so a
    fake ``is_cuda`` reaches it. A 512-wide input then proceeds to ``torch.cuda.device`` (the
    first device-dependent step) whereas a 513-wide input must fail with the guard message.
    """

    if not TRITON_AVAILABLE:
        pytest.skip("requires an importable Triton")

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    batch, hq, hkv, tq, tk = 1, 2, 1, 1, 2
    selected = torch.zeros((batch, tq, 1), dtype=torch.int64)

    q = torch.zeros((batch, hq, tq, GLOBAL_HEAD_DIM))
    kv = torch.zeros((batch, hkv, tk, GLOBAL_HEAD_DIM))
    with pytest.raises(ValueError, match="cuda device"):
        triton_sparse_attention(q, kv, kv, selected, GLOBAL_HEAD_DIM**-0.5)

    wider = GLOBAL_HEAD_DIM + 1
    q = torch.zeros((batch, hq, tq, wider))
    kv = torch.zeros((batch, hkv, tk, wider))
    with pytest.raises(ValueError, match=str(GLOBAL_HEAD_DIM)):
        triton_sparse_attention(q, kv, kv, selected, wider**-0.5)


@pytest.mark.skipif(not triton_available(), reason="requires CUDA and Triton")
def test_triton_sparse_attention_d512_matches_reference() -> None:
    """A 512-wide full-attention layer matches the dense-mask reference on CUDA."""

    device = torch.device("cuda")
    batch, hq, hkv, tq, tk = 1, 2, 1, 4, 48
    generator = torch.Generator(device=device).manual_seed(42)
    q = torch.randn((batch, hq, tq, GLOBAL_HEAD_DIM), generator=generator, device=device)
    k = torch.randn((batch, hkv, tk, GLOBAL_HEAD_DIM), generator=generator, device=device)
    v = torch.randn((batch, hkv, tk, GLOBAL_HEAD_DIM), generator=generator, device=device)
    key_positions = torch.arange(tk, device=device).expand(batch, -1)
    query_positions = torch.arange(tk - tq, tk, device=device).expand(batch, tq)
    valid = key_positions[:, None, :] <= query_positions[:, :, None]
    selected = torch.where(
        valid, torch.arange(tk, device=device).expand(batch, tq, tk), -1
    )
    inputs = AttentionInputs(
        query=q,
        key=k,
        value=v,
        query_positions=query_positions,
        key_positions=key_positions,
        valid_mask=valid,
        scaling=GLOBAL_HEAD_DIM**-0.5,
        layer_idx=0,
    )
    expected = dense_attention_reference(inputs).output
    actual = triton_sparse_attention(q, k, v, selected, inputs.scaling)
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
