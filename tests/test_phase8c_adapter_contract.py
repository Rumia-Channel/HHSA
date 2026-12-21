"""CPU contract tests for the Phase 8C adapter/runtime boundary.

Covers the contract gaps found in the Phase 8C whole-model runtime audit:
  * KIVI-backed caches (``AttentionInputs.kivi_cache``) are rejected fail-safe instead of
    silently consuming only the incoming key/value slice.
  * Chunked / multiple Prefill calls are rejected instead of overwriting the static Indexer
    block cache and pending-token state; ``reset_state`` restores a clean request.
  * D=512 Shared-Projection KV prefill consumes the raw ``shared_proj_p = k_proj(hidden)``
    (before ``k_norm``/``v_norm``/RoPE), never the post-norm/post-RoPE ``key``.
  * D=512 Shared-Projection KV decode is rejected fail-safe (the single-buffer cache has no
    incremental token-append path and the backend does not receive ``k_norm`` weights).
  * On a real tiny Gemma4 ``attention_k_eq_v=True`` host, ``Gemma4Adapter`` forwards the raw
    ``k_proj`` output only to backends that opt in with ``requires_shared_proj_p = True``.
"""

from __future__ import annotations

import importlib.util

import pytest
import torch

from hhsa.core.contracts import AttentionInputs, ModelSpec, validate_attention_inputs
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.core.phase8c_runtime import (
    Phase8CAdapterBackend,
    Phase8CHolisticRuntime,
    Phase8CModelTopology,
    Phase8CRuntimeConfig,
)
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.kernels.triton_block_sparse_prefill_2d import TritonPrefill2DConfig

_HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
ATOL = 1e-5
RTOL = 1e-4


def _single_layer_topology(head_dim: int, *, attention_k_eq_v: bool) -> Phase8CModelTopology:
    return Phase8CModelTopology(
        total_layers=4,
        full_attention_layers=(3,),
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=head_dim,
        d_idx=16,
        h_idx=2,
        max_seq_len=64,
        group_size=1,
        attention_k_eq_v=attention_k_eq_v,
        partial_rotary_factor=0.25,
        rerank_followers=(),
    )


def _make_runtime(top: Phase8CModelTopology) -> Phase8CHolisticRuntime:
    cfg = Phase8CRuntimeConfig(
        block_size=4,
        mandatory_sink_blocks=1,
        use_superblock=False,
        use_int8_indexer=True,
        prefill_2d_config=TritonPrefill2DConfig(hybrid_dense_threshold=64),
        use_triton=False,
    )
    return Phase8CHolisticRuntime(
        top,
        cfg,
        explicit_k_overrides={lid: 8 for lid in top.full_attention_layers},
        explicit_c_overrides={top.leader_layers[0]: 8},
        device="cpu",
        dtype=torch.float32,
    )


def _make_bank(top: Phase8CModelTopology) -> IndexerBank:
    spec = ModelSpec(
        model_family="qwen3_5",
        num_layers=top.total_layers,
        num_q_heads=top.num_attention_heads,
        num_kv_heads=top.num_key_value_heads,
        head_dim=top.head_dim,
        hidden_size=64,
        max_position_embeddings=top.max_seq_len,
        rope_theta=top.rope_theta,
        vocab_size=64,
    )
    idx_cfg = IndexerConfig(
        num_q_heads=top.h_idx,
        num_k_heads=1,
        head_dim=top.d_idx,
        block_size=4,
        rope_theta=top.rope_theta,
        use_qk_norm=True,
    )
    bank = IndexerBank.from_model_spec(
        spec, idx_cfg, sparse_layers=list(top.full_attention_layers)
    ).eval()
    for parameter in bank.parameters():
        parameter.requires_grad_(False)
    return bank


def _make_backend(
    top: Phase8CModelTopology,
) -> tuple[Phase8CAdapterBackend, Phase8CHolisticRuntime]:
    runtime = _make_runtime(top)
    return Phase8CAdapterBackend(runtime, _make_bank(top)), runtime


def _make_inputs(
    *,
    layer_idx: int,
    tq: int,
    head_dim: int,
    hidden_size: int = 64,
    hq: int = 2,
    hkv: int = 1,
    shared_proj_p: torch.Tensor | None = None,
    kivi_cache: object | None = None,
) -> AttentionInputs:
    q = torch.randn(1, hq, tq, head_dim)
    k = torch.randn(1, hkv, tq, head_dim)
    v = torch.randn(1, hkv, tq, head_dim)
    positions = torch.arange(tq, dtype=torch.long).view(1, tq)
    valid = torch.ones(1, tq, tq, dtype=torch.bool)
    return AttentionInputs(
        query=q,
        key=k,
        value=v,
        query_positions=positions,
        key_positions=positions,
        valid_mask=valid,
        scaling=head_dim ** -0.5,
        layer_idx=layer_idx,
        hidden_states=torch.randn(1, tq, hidden_size),
        kivi_cache=kivi_cache,
        total_kv_len=(tq if kivi_cache is not None else None),
        shared_proj_p=shared_proj_p,
    )


def test_attention_inputs_shared_proj_p_is_optional_and_shape_checked() -> None:
    legacy = _make_inputs(layer_idx=0, tq=4, head_dim=16, hidden_size=8)
    assert legacy.shared_proj_p is None
    validate_attention_inputs(legacy)

    raw = torch.randn(1, 1, 4, 16)
    ok = _make_inputs(layer_idx=0, tq=4, head_dim=16, hidden_size=8, shared_proj_p=raw)
    validate_attention_inputs(ok)

    bad = _make_inputs(
        layer_idx=0, tq=4, head_dim=16, hidden_size=8, shared_proj_p=torch.randn(1, 1, 4, 8)
    )
    with pytest.raises(ValueError, match="shared_proj_p"):
        validate_attention_inputs(bad)


@pytest.mark.parametrize("tq", [1, 8])
def test_backend_rejects_kivi_cache_fail_safe(tq: int) -> None:
    top = _single_layer_topology(64, attention_k_eq_v=False)
    backend, _runtime = _make_backend(top)
    inputs = _make_inputs(layer_idx=3, tq=tq, head_dim=64, kivi_cache=object())
    with pytest.raises(NotImplementedError, match="KIVI"):
        backend(inputs)
    assert backend.stats == {"prefill_calls": 0, "decode_calls": 0}


def test_backend_rejects_multiple_prefill_chunks_and_resets() -> None:
    top = _single_layer_topology(64, attention_k_eq_v=False)
    backend, _runtime = _make_backend(top)

    first = backend(_make_inputs(layer_idx=3, tq=6, head_dim=64))
    assert first.output.shape == (1, 2, 6, 64)
    assert torch.isfinite(first.output).all()
    assert backend.stats["prefill_calls"] == 1
    assert backend._n_blocks[3] == 1
    assert backend._pending_count[3] == 2

    # A second Prefill chunk (packed document or chunked prompt) must not overwrite state.
    with pytest.raises(NotImplementedError, match="prefill"):
        backend(_make_inputs(layer_idx=3, tq=8, head_dim=64))
    assert backend.stats["prefill_calls"] == 1
    assert backend._n_blocks[3] == 1
    assert backend._pending_count[3] == 2

    backend.reset_state()
    assert backend._prefill_started[3] is False
    assert backend._n_blocks[3] == 0
    assert backend._pending_count[3] == 0

    second = backend(_make_inputs(layer_idx=3, tq=8, head_dim=64))
    assert second.output.shape == (1, 2, 8, 64)
    assert torch.isfinite(second.output).all()
    assert backend._n_blocks[3] == 2
    assert backend._prefill_started[3] is True


def test_backend_d512_prefill_stores_raw_shared_proj_p() -> None:
    torch.manual_seed(303)
    top = _single_layer_topology(512, attention_k_eq_v=True)
    backend, runtime = _make_backend(top)
    assert backend.requires_shared_proj_p is True
    assert 3 in runtime.d512_caches

    tq = 16
    p = torch.randn(1, 1, tq, 512)
    inputs = _make_inputs(layer_idx=3, tq=tq, head_dim=512, shared_proj_p=p)
    # Deliberately make `key` a scaled version of p: reusing post-norm/post-RoPE key as the
    # shared projection would store 2*p in the cache and be caught below.
    inputs.key = p * 2.0

    out = backend(inputs)
    assert out.output.shape == (1, 2, tq, 512)
    assert torch.isfinite(out.output).all()

    cache = runtime.d512_caches[3]
    assert cache.total_len == tq
    gathered = cache.gather_dequantized_p(torch.arange(tq, dtype=torch.int64))
    assert gathered.shape == p.shape
    torch.testing.assert_close(gathered, p, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(gathered, inputs.key)


def test_backend_d512_prefill_requires_shared_proj_p() -> None:
    torch.manual_seed(304)
    top = _single_layer_topology(512, attention_k_eq_v=True)
    backend, runtime = _make_backend(top)

    with pytest.raises(ValueError, match="shared_proj_p"):
        backend(_make_inputs(layer_idx=3, tq=16, head_dim=512))
    assert runtime.d512_caches[3].total_len == 0
    assert backend._prefill_started[3] is False
    assert backend.stats["prefill_calls"] == 0

    # A mismatched projection shape is rejected before touching any cache or prefill state.
    wrong_shape = torch.randn(1, 1, 8, 512)
    with pytest.raises(ValueError, match="shape"):
        backend(
            _make_inputs(
                layer_idx=3, tq=16, head_dim=512, shared_proj_p=wrong_shape
            )
        )
    assert runtime.d512_caches[3].total_len == 0
    assert backend._prefill_started[3] is False

    ok = backend(
        _make_inputs(
            layer_idx=3, tq=16, head_dim=512, shared_proj_p=torch.randn(1, 1, 16, 512)
        )
    )
    assert torch.isfinite(ok.output).all()
    assert runtime.d512_caches[3].total_len == 16


def test_backend_d512_decode_fails_safe() -> None:
    torch.manual_seed(305)
    top = _single_layer_topology(512, attention_k_eq_v=True)
    backend, runtime = _make_backend(top)
    backend(
        _make_inputs(
            layer_idx=3, tq=16, head_dim=512, shared_proj_p=torch.randn(1, 1, 16, 512)
        )
    )
    # Missing shared_proj_p fails safe before mutating cache or decode stats.
    decode_no_p = _make_inputs(layer_idx=3, tq=1, head_dim=512)
    with pytest.raises(ValueError, match="shared_proj_p"):
        backend(decode_no_p)
    assert backend.stats["decode_calls"] == 0
    assert runtime.d512_caches[3].total_len == 16
    assert backend._pending_count[3] == 0

    # Missing k_norm_weight fails safe before mutating cache or decode stats.
    decode_no_knw = _make_inputs(
        layer_idx=3, tq=1, head_dim=512, shared_proj_p=torch.randn(1, 1, 1, 512)
    )
    with pytest.raises(ValueError, match="k_norm_weight"):
        backend(decode_no_knw)
    assert backend.stats["decode_calls"] == 0
    assert runtime.d512_caches[3].total_len == 16
    assert backend._pending_count[3] == 0


def test_kivi_shared_proj_incremental_append_matches_prefill_bit_exact() -> None:
    from hhsa.kernels.triton_d512_kivi_shared_kv import (
        KiviSharedKVConfig,
        KiviSharedProjectionKVCache,
    )

    torch.manual_seed(306)
    cfg = KiviSharedKVConfig(
        head_dim=512, h_kv=1, sink_tokens=4, recent_window=8, group_size=4, bits=8
    )
    total_len = 27
    p_full = torch.randn(1, 1, total_len, 512, dtype=torch.float32)

    ref = KiviSharedProjectionKVCache(
        batch_size=1, max_seq_len=64, config=cfg, device="cpu", dtype=torch.float32
    )
    ref.prefill_from_shared_proj(p_full)

    inc = KiviSharedProjectionKVCache(
        batch_size=1, max_seq_len=64, config=cfg, device="cpu", dtype=torch.float32
    )
    # Start before sink_tokens ends so append crosses sink -> ring -> quantized group boundaries
    inc.prefill_from_shared_proj(p_full[:, :, :2, :])
    for t in range(2, total_len):
        inc.append_shared_proj_token(p_full[:, :, t : t + 1, :])

    assert inc.total_len == ref.total_len == total_len
    assert inc.quant_len == ref.quant_len > 0
    assert int(inc.total_len_buf.item()) == total_len
    assert int(inc.quant_len_buf.item()) == ref.quant_len
    torch.testing.assert_close(inc.sink_p, ref.sink_p, atol=0.0, rtol=0.0)
    torch.testing.assert_close(inc.quant_p_q, ref.quant_p_q, atol=0.0, rtol=0.0)
    torch.testing.assert_close(inc.quant_p_scale, ref.quant_p_scale, atol=0.0, rtol=0.0)
    slots = torch.arange(total_len, dtype=torch.int64)
    torch.testing.assert_close(
        inc.gather_dequantized_p(slots), ref.gather_dequantized_p(slots), atol=0.0, rtol=0.0
    )

    ptrs_before = (inc.sink_p.data_ptr(), inc.quant_p_q.data_ptr(), inc.ring_p.data_ptr())
    inc.reset()
    assert inc.total_len == 0 and inc.quant_len == 0
    assert (inc.sink_p.data_ptr(), inc.quant_p_q.data_ptr(), inc.ring_p.data_ptr()) == ptrs_before


class _RecordingBackend:
    """Dense reference backend that records AttentionInputs and its shared-proj opt-in."""

    def __init__(self, *, requires_shared_proj_p: bool) -> None:
        self.requires_shared_proj_p = requires_shared_proj_p
        self.inputs: list[AttentionInputs] = []

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: object | None = None,
    ):
        self.inputs.append(inputs)
        return dense_attention_reference(inputs)


def _build_gemma4_keqv_model():
    if not _HAS_TRANSFORMERS:
        pytest.skip("requires transformers with Gemma4 support")
    try:
        from transformers import (
            Gemma4Config,
            Gemma4ForConditionalGeneration,
            Gemma4TextConfig,
        )
        from hhsa.adapters.hybrid import Gemma4Adapter
    except Exception as exc:  # pragma: no cover - older transformers
        pytest.skip(f"Gemma4 support unavailable in installed transformers: {exc}")

    text_cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=512,
        num_global_key_value_heads=1,
        attention_k_eq_v=True,
        layer_types=["sliding_attention", "full_attention", "full_attention", "full_attention"],
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=8,
        vocab_size_per_layer_input=64,
        max_position_embeddings=1024,
        final_logit_softcapping=30.0,
        tie_word_embeddings=True,
        attn_implementation="sdpa",
    )
    config = Gemma4Config(
        text_config=text_cfg,
        vision_config=None,
        audio_config=None,
        tie_word_embeddings=True,
    )
    model = Gemma4ForConditionalGeneration(config).eval()
    model.config.text_config._attn_implementation = "sdpa"
    model.model.language_model.config._attn_implementation = "sdpa"
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, Gemma4Adapter


def _capture_native_k_proj(model, fa_layers: tuple[int, ...]):
    outputs: dict[int, list[torch.Tensor]] = {lid: [] for lid in fa_layers}
    handles = []
    decoder = model.model.language_model
    for lid in fa_layers:
        k_proj = decoder.layers[lid].self_attn.k_proj

        def _hook(_module, _args, output, lid=lid):
            outputs[lid].append(output.detach().clone())

        handles.append(k_proj.register_forward_hook(_hook))
    return outputs, handles


def _gemma4_tokens(prompt_len: int) -> torch.LongTensor:
    return (torch.arange(1, prompt_len + 1, dtype=torch.long) % 64).view(1, -1)


def test_gemma4_keqv_adapter_forwards_raw_k_proj_only_on_opt_in() -> None:
    model, Gemma4Adapter = _build_gemma4_keqv_model()
    prompt_len = 16
    tokens = _gemma4_tokens(prompt_len)
    adapter = Gemma4Adapter()
    model = adapter.install(model)
    handles = []
    try:
        spec = adapter.get_model_spec(model)
        fa_layers = adapter.full_attention_layers(model)
        assert fa_layers == (1, 2, 3)
        decoder = model.model.language_model
        assert all(
            decoder.layers[lid].self_attn.v_proj is None for lid in fa_layers
        )

        kproj, handles = _capture_native_k_proj(model, fa_layers)
        opted_in = _RecordingBackend(requires_shared_proj_p=True)
        adapter.set_attention_backend(opted_in)
        with torch.inference_mode():
            logits = model(tokens, use_cache=False).logits
        assert torch.isfinite(logits).all()
        assert len(opted_in.inputs) == len(fa_layers)

        by_layer = {int(inp.layer_idx): inp for inp in opted_in.inputs}
        for lid in fa_layers:
            inp = by_layer[lid]
            assert inp.shared_proj_p is not None
            assert inp.shared_proj_p.shape == inp.key.shape
            assert kproj[lid], f"native k_proj did not run for layer {lid}"
            expected = (
                kproj[lid][0]
                .view(1, prompt_len, spec.num_kv_heads, spec.head_dim)
                .transpose(1, 2)
                .contiguous()
            )
            torch.testing.assert_close(inp.shared_proj_p, expected, atol=ATOL, rtol=RTOL)
            # key is post-k_norm + Proportional RoPE; p must be the raw pre-norm projection.
            assert not torch.allclose(inp.shared_proj_p, inp.key, atol=1e-4)

        opted_out = _RecordingBackend(requires_shared_proj_p=False)
        adapter.set_attention_backend(opted_out)
        with torch.inference_mode():
            logits = model(tokens, use_cache=False).logits
        assert torch.isfinite(logits).all()
        assert len(opted_out.inputs) == len(fa_layers)
        assert all(inp.shared_proj_p is None for inp in opted_out.inputs)
    finally:
        for handle in handles:
            handle.remove()
        adapter.uninstall(model)


def test_gemma4_keqv_phase8c_backend_prefills_d512_cache_from_raw_projection() -> None:
    model, Gemma4Adapter = _build_gemma4_keqv_model()
    prompt_len = 16
    tokens = _gemma4_tokens(prompt_len)
    adapter = Gemma4Adapter()
    model = adapter.install(model)
    handles = []
    try:
        spec = adapter.get_model_spec(model)
        fa_layers = adapter.full_attention_layers(model)
        idx_cfg = IndexerConfig(
            num_q_heads=2,
            num_k_heads=1,
            head_dim=16,
            block_size=4,
            rope_theta=float(spec.rope_theta or 1_000_000.0),
        )
        bank = IndexerBank.from_model_spec(
            spec, idx_cfg, sparse_layers=list(fa_layers)
        ).eval()
        for parameter in bank.parameters():
            parameter.requires_grad_(False)

        top = Phase8CModelTopology(
            total_layers=spec.num_layers,
            full_attention_layers=fa_layers,
            num_attention_heads=spec.num_q_heads,
            num_key_value_heads=spec.num_kv_heads,
            head_dim=spec.head_dim,
            d_idx=idx_cfg.head_dim,
            h_idx=idx_cfg.num_q_heads,
            max_seq_len=64,
            group_size=len(fa_layers),
            attention_k_eq_v=True,
            partial_rotary_factor=0.25,
            rerank_followers=(),
        )
        runtime = _make_runtime(top)
        assert all(lid in runtime.d512_caches for lid in fa_layers)
        backend = Phase8CAdapterBackend(runtime, bank)
        adapter.set_attention_backend(backend)

        kproj, handles = _capture_native_k_proj(model, fa_layers)
        with torch.inference_mode():
            logits = model(tokens, use_cache=False).logits
        assert torch.isfinite(logits).all()
        assert backend.stats["prefill_calls"] == len(fa_layers)
        assert backend.stats["decode_calls"] == 0

        slots = torch.arange(prompt_len, dtype=torch.int64)
        for lid in fa_layers:
            cache = runtime.d512_caches[lid]
            assert cache.total_len == prompt_len
            gathered = cache.gather_dequantized_p(slots)
            expected = (
                kproj[lid][0]
                .view(1, prompt_len, spec.num_kv_heads, spec.head_dim)
                .transpose(1, 2)
                .contiguous()
                .to(torch.float32)
            )
            torch.testing.assert_close(gathered, expected, atol=ATOL, rtol=RTOL)
    finally:
        for handle in handles:
            handle.remove()
        adapter.uninstall(model)


def test_gemma4_keqv_phase8c_backend_prefill_and_decode_e2e() -> None:
    from transformers import DynamicCache

    model, Gemma4Adapter = _build_gemma4_keqv_model()
    prompt_len = 12
    decode_steps = 5
    tokens = _gemma4_tokens(prompt_len + decode_steps)

    # Native dense reference logits over prompt + decode steps
    with torch.inference_mode():
        ref_cache = DynamicCache()
        ref_pre = model(tokens[:, :prompt_len], past_key_values=ref_cache, use_cache=True).logits
        ref_dec = []
        for step in range(decode_steps):
            tok = tokens[:, prompt_len + step : prompt_len + step + 1]
            ref_dec.append(model(tok, past_key_values=ref_cache, use_cache=True).logits)

    adapter = Gemma4Adapter()
    model = adapter.install(model)
    try:
        spec = adapter.get_model_spec(model)
        fa_layers = adapter.full_attention_layers(model)
        idx_cfg = IndexerConfig(
            num_q_heads=2,
            num_k_heads=1,
            head_dim=16,
            block_size=4,
            rope_theta=float(spec.rope_theta or 1_000_000.0),
        )
        bank = IndexerBank.from_model_spec(
            spec, idx_cfg, sparse_layers=list(fa_layers)
        ).eval()
        for parameter in bank.parameters():
            parameter.requires_grad_(False)

        top = Phase8CModelTopology(
            total_layers=spec.num_layers,
            full_attention_layers=fa_layers,
            num_attention_heads=spec.num_q_heads,
            num_key_value_heads=spec.num_kv_heads,
            head_dim=spec.head_dim,
            d_idx=idx_cfg.head_dim,
            h_idx=idx_cfg.num_q_heads,
            max_seq_len=64,
            group_size=len(fa_layers),
            attention_k_eq_v=True,
            partial_rotary_factor=0.25,
            rerank_followers=(),
        )
        # Dense-limit budget K=32 > prompt_len + decode_steps (17) so all tokens are attended
        cfg = Phase8CRuntimeConfig(
            block_size=4,
            mandatory_sink_blocks=1,
            use_superblock=False,
            use_int8_indexer=True,
            prefill_2d_config=TritonPrefill2DConfig(hybrid_dense_threshold=64),
            use_triton=False,
        )
        runtime = Phase8CHolisticRuntime(
            top,
            cfg,
            explicit_k_overrides={lid: 32 for lid in fa_layers},
            explicit_c_overrides={top.leader_layers[0]: 32},
            device="cpu",
            dtype=torch.float32,
        )
        backend = Phase8CAdapterBackend(runtime, bank)
        adapter.set_attention_backend(backend)

        with torch.inference_mode():
            cache = DynamicCache()
            pre_logits = model(tokens[:, :prompt_len], past_key_values=cache, use_cache=True).logits
            torch.testing.assert_close(pre_logits, ref_pre, atol=1e-4, rtol=1e-4)
            for step in range(decode_steps):
                tok = tokens[:, prompt_len + step : prompt_len + step + 1]
                dec_logits = model(tok, past_key_values=cache, use_cache=True).logits
                assert torch.isfinite(dec_logits).all()
                # Shared-Projection cache stays unquantized inside sink/ring at length <= 17
                # so dense-limit decode should closely match native dense logits!
                torch.testing.assert_close(dec_logits, ref_dec[step], atol=1e-3, rtol=1e-3)

        assert backend.stats["prefill_calls"] == len(fa_layers)
        assert backend.stats["decode_calls"] == len(fa_layers) * decode_steps
        for lid in fa_layers:
            assert runtime.d512_caches[lid].total_len == prompt_len + decode_steps
    finally:
        adapter.uninstall(model)
