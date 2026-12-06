"""Phase 6 tests: KIVI quantization (E2) and K/V-independent cross-layer sharing (E1).

Covers `docs/hhsa_optimization_roadmap.md` §8 Step 3a and `AGENTS.md` §11:
  * per-channel Key / per-token Value quantization (INT8, INT4, K8V4),
  * sink + recent-window full-precision protection and exact byte accounting,
  * strict causal chunked Prefill (suffix perturbations never change prefix outputs),
  * integration with `Phase5ReuseBackend` for uncached/cached Prefill and Decode,
  * V-only / K-only sharing composition and exact compression ratios,
  * `configs/phase6.yaml` arm wiring without changing the accepted Phase 5 baseline.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from hhsa.cache.candidate_cache import CandidateCache
from hhsa.cache.quantized_kv_cache import (
    QuantizedKVBackend,
    QuantizedKVCache,
    QuantizedKVConfig,
    dequantize_kv_per_channel,
    dequantize_kv_tensor,
    quantize_kv_per_channel,
    quantize_kv_tensor,
)
from hhsa.cache.shared_kv_cache import (
    SharedKVBackend,
    SharedKVCache,
    SharedKVConfig,
    build_kv_donor_map,
)
from hhsa.core.contracts import AttentionInputs
from hhsa.core.indexer import IndexerBank, IndexerConfig, IndexerKVCache
from hhsa.core.phase5_reuse import Phase5Config, Phase5ReuseBackend
from hhsa.kernels.torch_reference import dense_attention_reference

# ---------------------------------------------------------------------------
# Synthetic tensors and shared helpers
# ---------------------------------------------------------------------------


def _channel_outlier_tensor(
    *, seed: int = 7, b: int = 1, h: int = 2, t: int = 256, d: int = 64
) -> torch.Tensor:
    """Channels with magnitudes spanning ~40x plus two severe channel outliers.

    Per-token quantization must use one shared scale across all channels, so the small
    channels are destroyed by the outliers. Per-channel (KIVI) quantization keeps one scale
    per channel and therefore preserves every channel.
    """
    g = torch.Generator().manual_seed(seed)
    base = torch.logspace(-1.3, 0.3, d)
    base[10] *= 100.0
    base[30] *= 80.0
    noise = torch.randn((b, h, t, d), generator=g)
    return base[None, None, None, :] * (1.0 + 0.02 * noise)


def _dense_inputs(
    *,
    seed: int,
    b: int = 1,
    hq: int = 4,
    hkv: int = 2,
    tq: int = 96,
    tk: int = 96,
    d: int = 32,
    hidden_size: int = 64,
    layer_idx: int = 0,
    request_id: str = "kivi",
    q_offset: int = 0,
    dtype: torch.dtype = torch.float32,
) -> AttentionInputs:
    g = torch.Generator().manual_seed(seed)
    q = torch.randn((b, hq, tq, d), generator=g, dtype=dtype)
    k = torch.randn((b, hkv, tk, d), generator=g, dtype=dtype)
    v = torch.randn((b, hkv, tk, d), generator=g, dtype=dtype)
    h = torch.randn((b, tq, hidden_size), generator=g, dtype=dtype)
    q_pos = torch.arange(q_offset, q_offset + tq, dtype=torch.long).unsqueeze(0).expand(b, -1)
    k_pos = torch.arange(tk, dtype=torch.long).unsqueeze(0).expand(b, -1)
    valid = k_pos[:, None, :] <= q_pos[:, :, None]
    return AttentionInputs(
        query=q,
        key=k,
        value=v,
        query_positions=q_pos,
        key_positions=k_pos,
        valid_mask=valid,
        scaling=d**-0.5,
        layer_idx=layer_idx,
        hidden_states=h,
        request_id=request_id,
    )


def _phase5_cfg() -> Phase5Config:
    return Phase5Config(
        group_size=2,
        candidate_budget=32,
        token_budget=8,
        mandatory_sink_blocks=1,
        default_follower_mode="reindex",
    )


def _phase5_bank(*, layers: tuple[int, ...] = (0, 1), seed: int = 1234) -> IndexerBank:
    torch.manual_seed(seed)
    bank = IndexerBank(
        hidden_size=64,
        num_layers=max(layers) + 1,
        config=IndexerConfig(
            num_q_heads=4,
            num_k_heads=1,
            head_dim=16,
            block_size=4,
            use_qk_norm=True,
            positive_head_weights=True,
        ),
        sparse_layers=list(layers),
    )
    bank.eval()
    return bank


def _phase5_tensors(
    seed: int,
    *,
    length: int = 520,
    hq: int = 4,
    hkv: int = 2,
    d: int = 16,
    hidden_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn((1, hq, length, d), generator=g),
        torch.randn((1, hkv, length, d), generator=g),
        torch.randn((1, hkv, length, d), generator=g),
        torch.randn((1, length, hidden_size), generator=g),
    )


def _phase5_inputs(
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    tq: int,
    tk: int,
    q_start: int,
    layer_idx: int,
    candidate_state: CandidateCache | None = None,
    indexer_state: IndexerKVCache | None = None,
    request_id: str = "phase6-kivi",
) -> AttentionInputs:
    q, k, v, h = tensors
    q_pos = torch.arange(q_start, q_start + tq, dtype=torch.long).unsqueeze(0)
    k_pos = torch.arange(tk, dtype=torch.long).unsqueeze(0)
    return AttentionInputs(
        query=q[:, :, q_start : q_start + tq, :].clone(),
        key=k[:, :, :tk, :].clone(),
        value=v[:, :, :tk, :].clone(),
        query_positions=q_pos,
        key_positions=k_pos,
        valid_mask=k_pos[:, None, :] <= q_pos[:, :, None],
        scaling=16**-0.5,
        layer_idx=layer_idx,
        hidden_states=h[:, q_start : q_start + tq, :].clone(),
        candidate_state=candidate_state,
        indexer_state=indexer_state,
        request_id=request_id,
    )


# ---------------------------------------------------------------------------
# (a) KIVI per-channel Key quantization accuracy (INT8 and INT4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [8, 4])
def test_kivi_per_channel_key_mse_beats_per_token(bits: int) -> None:
    x = _channel_outlier_tensor()
    group_size = 64

    qt = quantize_kv_per_channel(x, bits=bits, group_size=group_size)
    rec = dequantize_kv_per_channel(qt)
    legacy_qt = quantize_kv_tensor(x, bits=bits, group_size=group_size)
    legacy_rec = dequantize_kv_tensor(legacy_qt)

    assert rec.shape == x.shape and rec.dtype == x.dtype
    assert torch.isfinite(rec).all()
    assert qt.quant_axis == "per_channel"
    assert qt.scale.shape == (1, 2, 4, 1, 64)
    assert qt.zero_point is not None
    assert qt.zero_point.shape == qt.scale.shape
    if bits == 8:
        assert qt.payload.shape == (1, 2, 4, 64, 64)
        assert qt.payload_bytes == 1 * 2 * 256 * 64
        assert qt.metadata_bytes == 2 * (1 * 2 * 4 * 64) * 2
    else:
        assert qt.payload.shape == (1, 2, 4, 32, 64)
        assert qt.payload_bytes == 1 * 2 * 256 * 64 // 2
        assert qt.metadata_bytes == 2 * (1 * 2 * 4 * 64) * 2
    assert torch.equal(rec, dequantize_kv_tensor(qt))

    mse_pc = ((rec.float() - x).square()).mean().item()
    mse_pt = ((legacy_rec.float() - x).square()).mean().item()
    if bits == 8:
        assert mse_pt / mse_pc > 1000.0
    else:
        assert mse_pt / mse_pc > 100.0


def test_per_channel_quantization_rejects_bad_alignment_and_configs() -> None:
    x = torch.randn(1, 2, 100, 64)
    with pytest.raises(ValueError, match="divisible"):
        quantize_kv_per_channel(x, bits=8, group_size=64)
    with pytest.raises(ValueError, match="Unsupported bits"):
        quantize_kv_per_channel(x[:, :, :64], bits=3, group_size=64)
    with pytest.raises(ValueError, match="even"):
        quantize_kv_per_channel(x[:, :, :64], bits=4, group_size=63)

    for kwargs in (
        {"bits": 3},
        {"bits": 8, "key_bits": 16},
        {"bits": 8, "value_bits": 5},
        {"bits": 4, "group_size": 63},
        {"bits": 8, "key_quant_axis": "per_head"},
        {"bits": 8, "sink_tokens": -1},
    ):
        with pytest.raises(ValueError):
            QuantizedKVConfig(**kwargs).validate()


# ---------------------------------------------------------------------------
# (b) Exact byte / compression accounting including sink + recent residual
# ---------------------------------------------------------------------------


def _expected_kivi_payload_and_metadata(
    *,
    batch: int,
    heads: int,
    tokens: int,
    dim: int,
    group_size: int,
    key_bits: int,
    value_bits: int,
    sink: int,
    window: int,
) -> tuple[int, int, int, int, int]:
    """Return `(quantized_end, payload_bytes, metadata_bytes, quantized_tokens, residual_tokens)`."""
    g = group_size
    bound = max(sink, (tokens - window))
    quantized_end = min(tokens, sink + ((bound - sink) // g) * g)
    q_len = quantized_end - sink
    n_groups = q_len // g
    dt_scale = 2  # float16 scale dtype

    key_payload = batch * heads * q_len * dim if key_bits == 8 else batch * heads * q_len * dim // 2
    key_metadata = 2 * batch * heads * n_groups * dim * dt_scale

    if value_bits == 8:
        value_payload = batch * heads * q_len * dim
        value_metadata = batch * heads * q_len * dt_scale
    else:
        value_payload = batch * heads * q_len * dim // 2
        value_metadata = 2 * batch * heads * q_len * (dim // g) * dt_scale

    residual = 2 * batch * heads * (tokens - q_len) * dim * 2  # K + V, original dtype (bf16)
    return (
        quantized_end,
        key_payload + value_payload + residual,
        key_metadata + value_metadata,
        batch * q_len,
        batch * (tokens - q_len),
    )


@pytest.mark.parametrize("key_bits,value_bits", [(8, 8), (8, 4), (4, 4)])
def test_quantized_cache_kivi_exact_byte_accounting(key_bits: int, value_bits: int) -> None:
    b, h, t, d, g = 1, 2, 192, 64, 64
    sink, window = 4, 32
    cfg = QuantizedKVConfig(
        bits=8,
        group_size=g,
        scale_dtype="float16",
        quantize_recent_window=window,
        key_bits=key_bits,
        value_bits=value_bits,
        key_quant_axis="per_channel",
        value_quant_axis="per_token",
        sink_tokens=sink,
    )
    cfg.validate()
    cache = QuantizedKVCache(cfg)

    generator = torch.Generator().manual_seed(11)
    key = torch.randn((b, h, t, d), generator=generator, dtype=torch.bfloat16)
    value = torch.randn((b, h, t, d), generator=generator, dtype=torch.bfloat16)

    expected_end, expected_payload, expected_meta, expected_qtok, expected_rtok = (
        _expected_kivi_payload_and_metadata(
            batch=b,
            heads=h,
            tokens=t,
            dim=d,
            group_size=g,
            key_bits=key_bits,
            value_bits=value_bits,
            sink=sink,
            window=window,
        )
    )
    quantized_end = cache.causal_quantized_end(t, t)
    assert quantized_end == expected_end == 132

    k_rec, v_rec = cache.store_and_dequantize_causal(0, key, value, quantized_end)
    assert torch.equal(k_rec[:, :, :sink, :], key[:, :, :sink, :])
    assert torch.equal(v_rec[:, :, :sink, :], value[:, :, :sink, :])
    assert torch.equal(k_rec[:, :, quantized_end:, :], key[:, :, quantized_end:, :])
    assert torch.equal(v_rec[:, :, quantized_end:, :], value[:, :, quantized_end:, :])
    assert torch.isfinite(k_rec).all() and torch.isfinite(v_rec).all()

    summary = cache.summary()
    assert summary["key_bits"] == key_bits
    assert summary["value_bits"] == value_bits
    assert summary["key_quant_axis"] == "per_channel"
    assert summary["value_quant_axis"] == "per_token"
    assert summary["sink_tokens"] == sink
    assert summary["quantized_tokens"] == expected_qtok == 128
    assert summary["residual_tokens"] == expected_rtok == 64
    assert summary["payload_bytes"] == expected_payload
    assert summary["metadata_bytes"] == expected_meta
    assert summary["total_bytes"] == expected_payload + expected_meta
    assert summary["quantized_payload_bytes"] + summary["residual_bytes"] == expected_payload
    assert summary["uncompressed_kv_bytes"] == b * h * t * (d + d) * 2
    assert summary["baseline_bytes"] == summary["uncompressed_kv_bytes"]
    assert summary["compression_ratio"] == pytest.approx(
        summary["uncompressed_kv_bytes"] / summary["total_bytes"]
    )
    assert summary["kv_bytes_per_token"] == pytest.approx(
        summary["total_bytes"] / (b * t)
    )
    assert summary["tokens_cached"] == b * t
    assert summary["compression_ratio"] > 1.0
    if (key_bits, value_bits) == (8, 8):
        # Explicit spot-check of scale + zero-point overhead: 1 KiB Key metadata,
        # 512 B Value per-token scale, 32 KiB sink/recent full-precision residual.
        assert summary["metadata_bytes"] == 1536
        assert summary["residual_bytes"] == 32768
        assert summary["payload_bytes"] == 65536
        assert summary["kv_mode"] == "quantized_kivi_k8v8"

    # Storing a second layer doubles bytes while per-sequence token counts stay fixed.
    cache.store_and_dequantize_causal(1, key, value, quantized_end)
    two_layer = cache.summary()
    assert two_layer["total_bytes"] == 2 * summary["total_bytes"]
    assert two_layer["quantized_tokens"] == expected_qtok
    assert two_layer["residual_tokens"] == expected_rtok
    assert two_layer["compression_ratio"] == pytest.approx(summary["compression_ratio"])

    # Causal end computation never exceeds sink when the reference is still recent.
    assert cache.causal_quantized_end(t, 64) == sink
    assert cache.causal_quantized_end(t, 0) == sink


def test_legacy_quantized_summary_reports_kivi_fields_unchanged() -> None:
    b, h, t, d, w = 1, 2, 192, 64, 32
    cfg = QuantizedKVConfig(bits=8, group_size=64, quantize_recent_window=w)
    cache = QuantizedKVCache(cfg)
    g = torch.Generator().manual_seed(12)
    key = torch.randn((b, h, t, d), generator=g, dtype=torch.bfloat16)
    value = torch.randn((b, h, t, d), generator=g, dtype=torch.bfloat16)
    k_rec, v_rec = cache.store_and_dequantize(0, key, value)
    assert torch.equal(k_rec[:, :, t - w :, :], key[:, :, t - w :, :])
    assert torch.equal(v_rec[:, :, t - w :, :], value[:, :, t - w :, :])

    summary = cache.summary()
    assert summary["key_bits"] == 8 and summary["value_bits"] == 8
    assert summary["key_quant_axis"] == "per_token"
    assert summary["quantized_tokens"] == t - w
    assert summary["residual_tokens"] == w
    assert summary["bits"] == 8
    assert summary["kv_mode"] == "quantized_int8"
    # Legacy path must remain strictly below BF16 with exact payload+metadata identity.
    assert summary["total_bytes"] == summary["payload_bytes"] + summary["metadata_bytes"]
    assert summary["uncompressed_kv_bytes"] == b * h * t * (d + d) * 2
    assert summary["compression_ratio"] > 1.5


# ---------------------------------------------------------------------------
# (c) Strict causality: suffix perturbations must leave prefix outputs bit-exact
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [8, 4])
def test_kivi_strict_causality_suffix_perturbation_bit_exact(bits: int) -> None:
    cfg = QuantizedKVConfig(
        bits=bits,
        group_size=16,
        key_bits=bits,
        value_bits=bits,
        key_quant_axis="per_channel",
        quantize_recent_window=8,
        sink_tokens=2,
    )
    original = _dense_inputs(seed=31, tq=96, tk=96, d=32)
    baseline = QuantizedKVBackend(dense_attention_reference, cfg)
    out_ref = baseline(original).output

    for prefix_len in (50, 64):
        mutated = _dense_inputs(seed=31, tq=96, tk=96, d=32)
        gen = torch.Generator().manual_seed(900 + prefix_len)
        mutated.key[:, :, prefix_len:, :] = (
            torch.randn(mutated.key[:, :, prefix_len:, :].shape, generator=gen) * 10.0
        )
        mutated.value[:, :, prefix_len:, :] = (
            torch.randn(mutated.value[:, :, prefix_len:, :].shape, generator=gen) * 10.0
        )
        out_mut = QuantizedKVBackend(dense_attention_reference, cfg)(mutated).output
        assert torch.equal(
            out_ref[:, :, :prefix_len, :], out_mut[:, :, :prefix_len, :]
        )
        # The suffix really was perturbed (test is not vacuous).
        assert not torch.equal(
            out_ref[:, :, prefix_len:, :], out_mut[:, :, prefix_len:, :]
        )

    summary = baseline.kv_cache.summary()
    assert summary["quantized_tokens"] > 0
    assert summary["residual_tokens"] > 0
    assert summary["key_quant_axis"] == "per_channel"


# ---------------------------------------------------------------------------
# (d) Phase5ReuseBackend integration: uncached Prefill, cached Prefill, Decode
# ---------------------------------------------------------------------------


def test_kivi_backend_wraps_phase5_prefill_and_multi_step_decode() -> None:
    bank = _phase5_bank()
    cfg = QuantizedKVConfig(
        bits=8,
        group_size=64,
        key_bits=8,
        value_bits=8,
        key_quant_axis="per_channel",
        quantize_recent_window=64,
        sink_tokens=4,
    )
    tensors = {lid: _phase5_tensors(100 + lid) for lid in (0, 1)}

    backend = QuantizedKVBackend(Phase5ReuseBackend(bank, _phase5_cfg()), cfg)
    candidates = CandidateCache()
    for lid in (0, 1):
        out = backend(
            _phase5_inputs(tensors[lid], tq=512, tk=512, q_start=0, layer_idx=lid,
                           candidate_state=candidates),
            query_chunk_size=256,
        ).output
        assert out.shape == (1, 4, 512, 16)
        assert torch.isfinite(out).all()
    summary = backend.kv_cache.summary()
    assert summary["quantized_tokens"] == 384
    assert summary["residual_tokens"] == 128
    assert summary["compression_ratio"] > 1.0
    assert summary["total_bytes"] == summary["payload_bytes"] + summary["metadata_bytes"]
    assert candidates.memory_bytes() == 0

    # Cached prefill must close its opt-in chunked Indexer scope, then decode incrementally.
    cached = QuantizedKVBackend(Phase5ReuseBackend(bank, _phase5_cfg()), cfg)
    state = IndexerKVCache()
    cached_candidates = CandidateCache()
    for lid in (0, 1):
        out = cached(
            _phase5_inputs(tensors[lid], tq=512, tk=512, q_start=0, layer_idx=lid,
                           candidate_state=cached_candidates, indexer_state=state),
            query_chunk_size=256,
        ).output
        assert torch.isfinite(out).all()
    assert state.is_chunked_prefill_active(0) is False
    assert state.is_chunked_prefill_active(1) is False

    for q in (512, 513, 514, 515):
        for lid in (0, 1):
            out = cached(
                _phase5_inputs(tensors[lid], tq=1, tk=q + 1, q_start=q, layer_idx=lid,
                               candidate_state=cached_candidates, indexer_state=state),
                query_chunk_size=256,
            ).output
            assert torch.isfinite(out).all()
    final = cached.kv_cache.summary()
    assert final["quantized_tokens"] == 448
    assert final["residual_tokens"] == 68
    assert final["compression_ratio"] > 1.0
    assert cached_candidates.memory_bytes() == 0


def test_kivi_single_query_does_not_leak_future_tokens_from_long_key_list() -> None:
    """A tq=1 evaluation at an earlier position must not quantize groups containing its future."""
    cfg = QuantizedKVConfig(
        bits=8,
        group_size=16,
        key_bits=8,
        value_bits=8,
        key_quant_axis="per_channel",
        quantize_recent_window=8,
        sink_tokens=2,
    )
    full = _dense_inputs(seed=51, tq=96, tk=96, d=32)

    def single_query(source: AttentionInputs, pos: int) -> AttentionInputs:
        return AttentionInputs(
            query=source.query[:, :, pos : pos + 1, :],
            key=source.key,
            value=source.value,
            query_positions=torch.tensor([[pos]], dtype=torch.long),
            key_positions=source.key_positions,
            valid_mask=torch.arange(96).unsqueeze(0).unsqueeze(0) <= pos,
            scaling=source.scaling,
            layer_idx=0,
        )

    backend = QuantizedKVBackend(dense_attention_reference, cfg)
    out_ref = backend(single_query(full, 20)).output
    assert backend.kv_cache.summary()["quantized_tokens"] == 0

    mutated = _dense_inputs(seed=51, tq=96, tk=96, d=32)
    gen = torch.Generator().manual_seed(77)
    mutated.key[:, :, 21:, :] = torch.randn(mutated.key[:, :, 21:, :].shape, generator=gen)
    mutated.value[:, :, 21:, :] = torch.randn(mutated.value[:, :, 21:, :].shape, generator=gen)
    out_mut = QuantizedKVBackend(dense_attention_reference, cfg)(
        single_query(mutated, 20)
    ).output
    assert torch.equal(out_ref, out_mut)

    # A standard final-token decode still uses the full `tk - w` boundary.
    decode_backend = QuantizedKVBackend(dense_attention_reference, cfg)
    decode_backend(single_query(full, 95))
    assert decode_backend.kv_cache.summary()["quantized_tokens"] == 80


def test_kivi_phase5_chunked_prefill_prefix_bit_exact_under_suffix_mutation() -> None:
    """KIVI chunking + IndexerKVCache scope must not leak suffix tokens into prefix outputs."""
    bank = _phase5_bank()
    cfg = QuantizedKVConfig(
        bits=8,
        group_size=64,
        key_bits=8,
        value_bits=8,
        key_quant_axis="per_channel",
        quantize_recent_window=64,
        sink_tokens=4,
    )
    tensors = {lid: _phase5_tensors(300 + lid, length=512) for lid in (0, 1)}

    ref_backend = QuantizedKVBackend(Phase5ReuseBackend(bank, _phase5_cfg()), cfg)
    ref_candidates = CandidateCache()
    reference: dict[int, torch.Tensor] = {}
    for lid in (0, 1):
        reference[lid] = ref_backend(
            _phase5_inputs(tensors[lid], tq=512, tk=512, q_start=0, layer_idx=lid,
                           candidate_state=ref_candidates),
            query_chunk_size=256,
        ).output

    mutated = {lid: tuple(t.clone() for t in tensors[lid]) for lid in (0, 1)}
    for lid in (0, 1):
        _, key, value, hidden = mutated[lid]
        gen = torch.Generator().manual_seed(900 + lid)
        key[:, :, 300:, :] = torch.randn(key[:, :, 300:, :].shape, generator=gen)
        value[:, :, 300:, :] = torch.randn(value[:, :, 300:, :].shape, generator=gen)
        hidden[:, 300:, :] = torch.randn(hidden[:, 300:, :].shape, generator=gen)
    mut_backend = QuantizedKVBackend(Phase5ReuseBackend(bank, _phase5_cfg()), cfg)
    mut_candidates = CandidateCache()
    for lid in (0, 1):
        out_mut = mut_backend(
            _phase5_inputs(mutated[lid], tq=512, tk=512, q_start=0, layer_idx=lid,
                           candidate_state=mut_candidates),
            query_chunk_size=256,
        ).output
        assert torch.equal(reference[lid][:, :, :300, :], out_mut[:, :, :300, :])


def test_vonly_shared_kv_wraps_phase5_prefill_and_decode() -> None:
    bank = _phase5_bank()
    cfg = SharedKVConfig(
        share_group_size=2,
        warmup_independent_layers=0,
        share_keys=False,
        share_values=True,
    )
    tensors = {lid: _phase5_tensors(200 + lid) for lid in (0, 1)}
    backend = SharedKVBackend(Phase5ReuseBackend(bank, _phase5_cfg()), [0, 1], cfg)
    candidates = CandidateCache()
    for lid in (0, 1):
        out = backend(
            _phase5_inputs(tensors[lid], tq=512, tk=512, q_start=0, layer_idx=lid,
                           candidate_state=candidates),
            query_chunk_size=256,
        ).output
        assert torch.isfinite(out).all()

    summary = backend.kv_cache.summary()
    key_bytes = 1 * 2 * 512 * 16 * tensors[0][1].element_size()
    assert summary["kv_share_mode"] == "v_only"
    assert summary["share_keys"] is False and summary["share_values"] is True
    assert summary["num_stored_key_layers"] == 2
    assert summary["num_stored_value_layers"] == 1
    assert summary["total_bytes"] == 3 * key_bytes
    assert summary["baseline_bytes"] == 4 * key_bytes
    assert summary["compression_ratio"] == pytest.approx(4.0 / 3.0)
    assert summary["kv_bytes_per_token"] == pytest.approx(3 * key_bytes / 512)
    assert candidates.memory_bytes() == 0

    cached = SharedKVBackend(Phase5ReuseBackend(bank, _phase5_cfg()), [0, 1], cfg)
    state = IndexerKVCache()
    cached_candidates = CandidateCache()
    for lid in (0, 1):
        cached(
            _phase5_inputs(tensors[lid], tq=512, tk=512, q_start=0, layer_idx=lid,
                           candidate_state=cached_candidates, indexer_state=state),
            query_chunk_size=256,
        )
    for q in (512, 513, 514):
        for lid in (0, 1):
            out = cached(
                _phase5_inputs(tensors[lid], tq=1, tk=q + 1, q_start=q, layer_idx=lid,
                               candidate_state=cached_candidates, indexer_state=state),
                query_chunk_size=256,
            ).output
            assert torch.isfinite(out).all()
    assert cached.kv_cache.summary()["compression_ratio"] == pytest.approx(4.0 / 3.0)


# ---------------------------------------------------------------------------
# (e) Exact V-only vs K-only vs KV sharing bytes and composition
# ---------------------------------------------------------------------------


def _shared_bytes_for_inputs(inputs: AttentionInputs) -> tuple[int, int]:
    b, hkv, tk, dk = inputs.key.shape
    dv = inputs.value.shape[-1]
    elem = inputs.key.element_size()
    key_bytes = b * hkv * tk * dk * elem
    value_bytes = b * hkv * tk * dv * elem
    return key_bytes, value_bytes


@pytest.mark.parametrize(
    "share_keys,share_values,expected_ratio,expected_k_layers,expected_v_layers",
    [
        (False, True, 4.0 / 3.0, 4, 2),
        (True, False, 4.0 / 3.0, 2, 4),
        (True, True, 2.0, 2, 2),
    ],
)
def test_shared_kv_partial_mode_exact_ratio_and_composition(
    share_keys: bool,
    share_values: bool,
    expected_ratio: float,
    expected_k_layers: int,
    expected_v_layers: int,
) -> None:
    layers = [0, 1, 2, 3]
    cfg = SharedKVConfig(
        share_group_size=2,
        warmup_independent_layers=0,
        share_keys=share_keys,
        share_values=share_values,
    )
    assert build_kv_donor_map(layers, cfg) == {0: 0, 1: 0, 2: 2, 3: 2}
    backend = SharedKVBackend(dense_attention_reference, layers, cfg)

    for lid in layers:
        out = backend(
            _dense_inputs(seed=400 + lid, tq=32, tk=32, d=16, layer_idx=lid,
                          request_id="ratio")
        ).output
        assert torch.isfinite(out).all()

    summary = backend.kv_cache.summary()
    key_bytes, value_bytes = _shared_bytes_for_inputs(
        _dense_inputs(seed=400, tq=32, tk=32, d=16)
    )
    assert summary["num_stored_key_layers"] == expected_k_layers
    assert summary["num_stored_value_layers"] == expected_v_layers
    assert summary["total_bytes"] == (
        expected_k_layers * key_bytes + expected_v_layers * value_bytes
    )
    assert summary["baseline_bytes"] == len(layers) * (key_bytes + value_bytes)
    assert summary["compression_ratio"] == pytest.approx(expected_ratio)
    assert summary["tokens_cached"] == 32
    assert summary["kv_bytes_per_token"] == pytest.approx(
        summary["total_bytes"] / summary["tokens_cached"]
    )

    # Composition: follower output must attend with exactly the shared/unshared mixture.
    donor_inp = _dense_inputs(seed=700, tq=32, tk=32, d=16, layer_idx=0, request_id="mix")
    follower_inp = _dense_inputs(
        seed=701, tq=32, tk=32, d=16, layer_idx=1, request_id="mix"
    )
    mix_backend = SharedKVBackend(dense_attention_reference, layers, cfg)
    mix_backend(donor_inp)
    shared_out = mix_backend(follower_inp).output

    expected_key = donor_inp.key if share_keys else follower_inp.key
    expected_value = donor_inp.value if share_values else follower_inp.value
    manual = AttentionInputs(
        query=follower_inp.query,
        key=expected_key,
        value=expected_value,
        query_positions=follower_inp.query_positions,
        key_positions=follower_inp.key_positions,
        valid_mask=follower_inp.valid_mask,
        scaling=follower_inp.scaling,
        layer_idx=1,
    )
    expected_out = dense_attention_reference(manual).output
    assert torch.allclose(shared_out, expected_out, atol=1e-6, rtol=1e-5)

    # Request isolation: a follower cannot borrow another request's donor.
    with pytest.raises(KeyError, match="missing donor"):
        mix_backend(
            _dense_inputs(seed=702, tq=32, tk=32, d=16, layer_idx=1, request_id="other")
        )


def test_shared_kv_requires_at_least_one_shared_component() -> None:
    with pytest.raises(ValueError, match="At least one"):
        SharedKVConfig(share_keys=False, share_values=False).validate()
    with pytest.raises(ValueError, match="At least one"):
        SharedKVCache({0: 0}, share_keys=False, share_values=False)
    with pytest.raises(ValueError, match="At least one"):
        SharedKVBackend(
            dense_attention_reference,
            [0, 1],
            SharedKVConfig(share_keys=False, share_values=False),
        )


# ---------------------------------------------------------------------------
# (f) configs/phase6.yaml arms and exact Phase 5 baseline preservation
# ---------------------------------------------------------------------------

_EXISTING_ARMS = {
    "p6c_int8": {
        "family": "6c_quantized",
        "bits": 8,
        "group_size": 128,
        "scale_dtype": "float16",
        "quantize_recent_window": 0,
    },
    "p6c_int4_g64": {
        "family": "6c_quantized",
        "bits": 4,
        "group_size": 64,
        "scale_dtype": "float16",
        "quantize_recent_window": 0,
    },
    "p6c_int4_g32": {
        "family": "6c_quantized",
        "bits": 4,
        "group_size": 32,
        "scale_dtype": "float16",
        "quantize_recent_window": 0,
    },
    "p6c_int4_g32_w64": {
        "family": "6c_quantized",
        "bits": 4,
        "group_size": 32,
        "scale_dtype": "float16",
        "quantize_recent_window": 64,
    },
    "p6b_compress_r2_w512": {
        "family": "6b_compressed",
        "compress_block_size": 2,
        "recent_window": 512,
        "sink_tokens": 4,
    },
    "p6b_compress_r4_w512": {
        "family": "6b_compressed",
        "compress_block_size": 4,
        "recent_window": 512,
        "sink_tokens": 4,
    },
    "p6b_compress_r4_w256": {
        "family": "6b_compressed",
        "compress_block_size": 4,
        "recent_window": 256,
        "sink_tokens": 4,
    },
    "p6a_shared_g2": {
        "family": "6a_shared",
        "share_group_size": 2,
        "warmup_independent_layers": 0,
    },
    "p6a_shared_w12_g2": {
        "family": "6a_shared",
        "share_group_size": 2,
        "warmup_independent_layers": 12,
    },
}

_NEW_ARMS = {
    "p6c_kivi_k8v8_g64_w128": {
        "family": "6c_quantized",
        "key_bits": 8,
        "value_bits": 8,
        "key_quant_axis": "per_channel",
        "group_size": 64,
        "quantize_recent_window": 128,
        "sink_tokens": 4,
    },
    "p6c_kivi_k8v4_g64_w128": {
        "family": "6c_quantized",
        "key_bits": 8,
        "value_bits": 4,
        "key_quant_axis": "per_channel",
        "group_size": 64,
        "quantize_recent_window": 128,
        "sink_tokens": 4,
    },
    "p6c_kivi_k4v4_g64_w128": {
        "family": "6c_quantized",
        "key_bits": 4,
        "value_bits": 4,
        "key_quant_axis": "per_channel",
        "group_size": 64,
        "quantize_recent_window": 128,
        "sink_tokens": 4,
    },
    "p6a_vonly_g2": {
        "family": "6a_shared",
        "share_group_size": 2,
        "warmup_independent_layers": 0,
        "share_keys": False,
        "share_values": True,
    },
    "p6a_vonly_w12_g2": {
        "family": "6a_shared",
        "share_group_size": 2,
        "warmup_independent_layers": 12,
        "share_keys": False,
        "share_values": True,
    },
}

_ACCEPTED_PHASE5_REUSE_LAYERS = [1, 5, 7, 9, 10, 13, 14, 15, 17, 19, 21, 22, 23, 27]


def test_phase6_config_new_arms_and_phase5_baseline_preserved() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs" / "phase6.yaml").read_text(encoding="utf-8"))

    overrides = {
        int(k): str(v)
        for k, v in (cfg["baseline_phase5"].get("layer_mode_overrides") or {}).items()
    }
    assert sorted(overrides) == _ACCEPTED_PHASE5_REUSE_LAYERS
    assert set(overrides.values()) == {"reuse"}

    arms = cfg["arms"]
    assert set(arms) == set(_EXISTING_ARMS) | set(_NEW_ARMS)
    for name, expected in {**_EXISTING_ARMS, **_NEW_ARMS}.items():
        assert arms[name] == expected, f"arm {name} drifted from its accepted definition"

    # New arms must construct cleanly through the evaluation wrapper.
    from hhsa.eval.phase6_eval import _build_phase6_backend

    for name in ("p6c_kivi_k8v8_g64_w128", "p6c_kivi_k8v4_g64_w128", "p6c_kivi_k4v4_g64_w128"):
        backend, tracker = _build_phase6_backend(
            arms[name], dense_attention_reference, list(range(28))
        )
        assert isinstance(backend, QuantizedKVBackend)
        assert tracker is backend.kv_cache
        assert backend.config.key_quant_axis == "per_channel"
        assert backend.config.value_quant_axis == "per_token"
        assert backend.config.key_bits == arms[name]["key_bits"]
        assert backend.config.value_bits == arms[name]["value_bits"]
        assert backend.config.group_size == 64
        assert backend.config.quantize_recent_window == 128
        assert backend.config.sink_tokens == 4

    v_only = _build_phase6_backend(
        arms["p6a_vonly_g2"], dense_attention_reference, list(range(28))
    )[0]
    assert isinstance(v_only, SharedKVBackend)
    assert v_only.config.share_keys is False and v_only.config.share_values is True
    assert v_only.donor_map[0] == 0 and v_only.donor_map[1] == 0
    assert v_only.donor_map[27] == 26
    assert v_only.kv_cache.share_keys is False and v_only.kv_cache.share_values is True

    v_only_w12 = _build_phase6_backend(
        arms["p6a_vonly_w12_g2"], dense_attention_reference, list(range(28))
    )[0]
    assert isinstance(v_only_w12, SharedKVBackend)
    assert v_only_w12.donor_map[11] == 11
    assert v_only_w12.donor_map[12] == 12
    assert v_only_w12.donor_map[13] == 12
    assert v_only_w12.donor_map[27] == 26
