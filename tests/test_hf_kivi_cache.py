"""Tests for `hhsa.cache.hf_kivi_cache` (Phase 6 Step 3a/3b: C-2 fix + Candidate E3).

Covers `docs/hhsa_optimization_roadmap.md` §7 C-2 / §8 Step 3a-3b and `AGENTS.md` §11/§14:

* a standalone KIVI cache (per-channel Key groups, per-token Values) that owns the only copy
  of the history -- no duplicate full-length BF16 K/V buffer (contradiction C-2),
* Candidate E3 on-demand selected-slot dequantization, bit-identical to indexing the dense
  `dequantize_full` reference for K8V8, K8V4 and K4V4 (including INT4 odd/even nibble lanes,
  sink, quantized-group, residual and `-1` padded slots),
* GQA sparse attention over the gathered slots matching dense-mask attention,
* exact live-byte accounting, compression ratios and the absence of any full-length BF16 buffer,
* incremental Prefill + single-token Decode equivalence with single-shot append, strict
  causality (future mutations leave prior quantized groups bit-exact), and residual bounds.
"""

from __future__ import annotations

import pytest
import torch

import hhsa.cache.hf_kivi_cache as hf_kivi_module
from hhsa.cache.hf_kivi_cache import HHSAKiviCache, sparse_attention_from_kivi_slots
from hhsa.cache.quantized_kv_cache import QuantizedKVConfig
from hhsa.core.contracts import AttentionInputs
from hhsa.kernels.torch_reference import dense_attention_reference

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _kivi_config(
    key_bits: int = 8,
    value_bits: int = 8,
    *,
    group_size: int = 16,
    recent_window: int = 8,
    sink_tokens: int = 4,
    scale_dtype: str = "float16",
) -> QuantizedKVConfig:
    return QuantizedKVConfig(
        bits=8,
        group_size=group_size,
        scale_dtype=scale_dtype,
        quantize_recent_window=recent_window,
        key_bits=key_bits,
        value_bits=value_bits,
        key_quant_axis="per_channel",
        value_quant_axis="per_token",
        sink_tokens=sink_tokens,
    )


def _tensors(
    *,
    seed: int,
    batch: int = 2,
    heads: int = 2,
    tokens: int = 160,
    dim_k: int = 64,
    dim_v: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """KV tensors with channel-magnitude spread so per-channel scales are exercised."""
    dim_v = dim_k if dim_v is None else dim_v
    gen = torch.Generator().manual_seed(seed)
    channel_scale = torch.logspace(-1.0, 0.5, dim_k)
    channel_scale[5 % dim_k] = channel_scale[5 % dim_k] * 50.0
    key = (
        channel_scale[None, None, None, :]
        * torch.randn((batch, heads, tokens, dim_k), generator=gen)
    ).to(dtype)
    value = torch.randn((batch, heads, tokens, dim_v), generator=gen).to(dtype)
    return key, value


def _reference_gather(
    full_k: torch.Tensor, full_v: torch.Tensor, sel_slots: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Index the dense reconstruction per selected slot (the E3 numerical reference)."""
    b, h, _t, dk = full_k.shape
    _b, _h, _t2, dv = full_v.shape
    tq, ksel = int(sel_slots.shape[1]), int(sel_slots.shape[2])
    ref_k = torch.zeros((b, h, tq, ksel, dk), dtype=full_k.dtype)
    ref_v = torch.zeros((b, _h, tq, ksel, dv), dtype=full_v.dtype)
    for bi in range(b):
        for qi in range(tq):
            for ki in range(ksel):
                slot = int(sel_slots[bi, qi, ki])
                if slot >= 0:
                    ref_k[bi, :, qi, ki] = full_k[bi, :, slot]
                    ref_v[bi, :, qi, ki] = full_v[bi, :, slot]
    return ref_k, ref_v


def _must_cover_slots(cache: HHSAKiviCache, layer_idx: int = 0) -> list[int]:
    """Slots spanning sink, even/odd INT4 lanes, group boundaries and both residual ends."""
    sink = cache.sink_tokens(layer_idx)
    nq = cache.quantized_tokens(layer_idx)
    total = cache.tokens(layer_idx)
    g = cache.group_size
    assert sink > 0 and nq >= 2 * g and total > sink + nq
    slots = [
        0,  # first sink token
        sink - 1,  # last sink token
        sink,  # group 0, offset 0 (INT4 low nibble)
        sink + 1,  # group 0, offset 1 (INT4 high nibble)
        sink + g - 2,  # group 0, offset g-2 (low nibble)
        sink + g - 1,  # group 0, offset g-1 (high nibble)
        sink + g,  # group 1, offset 0
        sink + nq - 2,  # last group, even offset
        sink + nq - 1,  # last group, odd offset
        sink + nq,  # first residual token
        total - 1,  # last residual token
    ]
    assert len(slots) == len(set(slots))
    return slots


def _slot_matrix(
    cache: HHSAKiviCache, *, batch: int = 2, tq: int = 3, ksel: int = 12
) -> torch.Tensor:
    """Deterministic slot matrix covering every region, with `-1` padding in row (0, 0)."""
    must = _must_cover_slots(cache)
    total = cache.tokens(0)
    rows: list[list[int]] = []
    for bi in range(batch):
        for qi in range(tq):
            row = list(must)
            extra = (cache.sink_tokens(0) + 2 * cache.group_size + qi) % total
            while extra in row:
                extra = (extra + 1) % total
            row.append(extra)
            assert len(row) == ksel
            if bi == 0 and qi == 0:
                row[2] = -1
                row[-1] = -1
            rows.append(row)
    return torch.tensor(rows, dtype=torch.int64).reshape(batch, tq, ksel)


def _causal_attention_slots(
    cache: HHSAKiviCache, query_positions: torch.Tensor, *, ksel: int = 8
) -> torch.Tensor:
    """Per-query causal selections including sink, quantized and residual slots."""
    sink = cache.sink_tokens(0)
    nq = cache.quantized_tokens(0)
    total = cache.tokens(0)
    g = cache.group_size
    pool = [
        0,
        sink - 1,
        sink,
        sink + 1,
        sink + g - 1,
        sink + g,
        sink + nq - 2,
        sink + nq,
        total - 2,
    ]
    batch, tq = int(query_positions.shape[0]), int(query_positions.shape[1])
    rows: list[list[int]] = []
    for bi in range(batch):
        for qi in range(tq):
            limit = int(query_positions[bi, qi])
            row = [slot for slot in pool if slot <= limit]
            for slot in range(limit, max(-1, limit - ksel - 2), -1):
                if len(row) >= ksel:
                    break
                if slot not in row:
                    row.append(slot)
            row = row[:ksel]
            row.extend([-1] * (ksel - len(row)))
            rows.append(row)
    sel = torch.tensor(rows, dtype=torch.int64).reshape(batch, tq, ksel)
    # Duplicates must follow dense set semantics (counted once), not double-counted.
    sel[1, 1, 1] = sel[1, 1, 0]
    return sel


def _selection_mask(sel_slots: torch.Tensor, total: int) -> torch.Tensor:
    batch, tq, _ksel = sel_slots.shape
    mask = torch.zeros((batch, tq, total), dtype=torch.bool)
    for bi in range(batch):
        for qi in range(tq):
            for slot in sel_slots[bi, qi].tolist():
                if slot >= 0:
                    mask[bi, qi, slot] = True
    return mask


# ---------------------------------------------------------------------------
# (a) E3 selected-slot dequantization is bit-exact against `dequantize_full`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key_bits,value_bits", [(8, 8), (8, 4), (4, 4)])
def test_gather_dequantize_slots_is_bit_exact(key_bits: int, value_bits: int) -> None:
    batch, heads, tokens, dim = 2, 2, 160, 64
    cfg = _kivi_config(key_bits, value_bits)
    key, value = _tensors(seed=100 + 10 * key_bits + value_bits, batch=batch, heads=heads,
                          tokens=tokens, dim_k=dim)
    cache = HHSAKiviCache(cfg)
    cache.append(0, key, value)

    # Layout: S=4 sink, 9 complete groups of 16 = 144 quantized, 12 residual.
    assert cache.tokens(0) == tokens
    assert cache.sink_tokens(0) == 4
    assert cache.quantized_tokens(0) == 144
    assert cache.residual_tokens(0) == 12
    assert cache.num_groups(0) == 9

    tensors = cache.live_tensors(0)
    if key_bits == 8:
        assert tensors["layer0.k_quant.payload"].shape == (batch, heads, 9, 16, dim)
    else:
        assert tensors["layer0.k_quant.payload"].shape == (batch, heads, 9, 8, dim)
    assert tensors["layer0.k_quant.scale"].shape == (batch, heads, 9, 1, dim)
    assert tensors["layer0.k_quant.zero_point"].shape == (batch, heads, 9, 1, dim)
    if value_bits == 8:
        assert tensors["layer0.v_quant.payload"].shape == (batch, heads, 144, dim)
        assert tensors["layer0.v_quant.scale"].shape == (batch, heads, 144, 1)
        assert "layer0.v_quant.zero_point" not in tensors
    else:
        assert tensors["layer0.v_quant.payload"].shape == (
            batch,
            heads,
            144,
            dim // 16,
            8,
        )
        assert tensors["layer0.v_quant.scale"].shape == (batch, heads, 144, dim // 16)
        assert tensors["layer0.v_quant.zero_point"].shape == (
            batch,
            heads,
            144,
            dim // 16,
        )

    full_k, full_v = cache.dequantize_full(0)
    assert full_k.shape == (batch, heads, tokens, dim)
    assert full_v.shape == (batch, heads, tokens, dim)
    # Sink and residual are stored verbatim.
    assert torch.equal(full_k[:, :, :4], key[:, :, :4])
    assert torch.equal(full_v[:, :, :4], value[:, :, :4])
    assert torch.equal(full_k[:, :, 148:], key[:, :, 148:])
    assert torch.equal(full_v[:, :, 148:], value[:, :, 148:])

    sel = _slot_matrix(cache, batch=batch, tq=3, ksel=12)
    flat = sel[sel >= 0]
    # Coverage: sink, quantized groups, residual and padding.
    assert bool((flat < 4).any())
    assert bool(((flat >= 4) & (flat < 148)).any())
    assert bool((flat >= 148).any())
    assert int((sel < 0).sum()) > 0
    offsets = {(int(slot) - 4) % 16 for slot in flat.tolist() if 4 <= slot < 148}
    assert {0, 1, 14, 15}.issubset(offsets), "both INT4 nibble lanes must be covered"

    gathered_k, gathered_v = cache.gather_dequantize_slots(0, sel)
    ref_k, ref_v = _reference_gather(full_k, full_v, sel)
    assert gathered_k.shape == (batch, heads, 3, 12, dim)
    assert gathered_v.shape == (batch, heads, 3, 12, dim)
    assert gathered_k.dtype == key.dtype and gathered_v.dtype == value.dtype

    # Bit-exact: the E3 path performs the same elementwise fp32 dequantization as the
    # canonical quantizers before casting to the stored dtype.
    assert torch.equal(gathered_k, ref_k)
    assert torch.equal(gathered_v, ref_v)
    torch.testing.assert_close(gathered_k, ref_k, atol=1e-6, rtol=0)
    torch.testing.assert_close(gathered_v, ref_v, atol=1e-6, rtol=0)

    padded = (sel < 0)[:, None, :, :, None].expand_as(gathered_k)
    assert torch.count_nonzero(gathered_k.masked_select(padded)) == 0
    padded_v = (sel < 0)[:, None, :, :, None].expand_as(gathered_v)
    assert torch.count_nonzero(gathered_v.masked_select(padded_v)) == 0

    # int32 slot indices are accepted and produce identical results.
    gathered_k32, gathered_v32 = cache.gather_dequantize_slots(0, sel.to(torch.int32))
    assert torch.equal(gathered_k32, gathered_k)
    assert torch.equal(gathered_v32, gathered_v)


def test_gather_edge_cases_and_validation() -> None:
    cfg = _kivi_config(8, 8)
    with pytest.raises(KeyError, match="no KIVI state"):
        HHSAKiviCache(cfg).tokens(0)

    key, value = _tensors(seed=7)
    cache = HHSAKiviCache(cfg)
    cache.append(0, key, value)

    with pytest.raises(ValueError, match=r"\[B, Tq, Ksel\]"):
        cache.gather_dequantize_slots(0, torch.zeros((2, 8), dtype=torch.long))
    with pytest.raises(ValueError, match="int32 or int64"):
        cache.gather_dequantize_slots(0, torch.zeros((2, 2, 4)))
    with pytest.raises(ValueError, match="batch"):
        cache.gather_dequantize_slots(0, torch.zeros((3, 2, 4), dtype=torch.long))
    with pytest.raises(ValueError, match=">= num_tokens"):
        cache.gather_dequantize_slots(0, torch.full((2, 2, 1), 160, dtype=torch.long))
    with pytest.raises(TypeError, match="torch.Tensor"):
        cache.gather_dequantize_slots(0, [[0, 1]])  # type: ignore[arg-type]

    empty_k, empty_v = cache.gather_dequantize_slots(
        0, torch.zeros((2, 2, 0), dtype=torch.long)
    )
    assert empty_k.shape == (2, 2, 2, 0, 64)
    assert empty_v.shape == (2, 2, 2, 0, 64)

    no_queries_k, no_queries_v = cache.gather_dequantize_slots(
        0, torch.zeros((2, 0, 4), dtype=torch.long)
    )
    assert no_queries_k.shape == (2, 2, 0, 4, 64)
    assert no_queries_v.shape == (2, 2, 0, 4, 64)

    # Any negative entry is a padding sentinel, not just -1.
    padded = torch.full((2, 2, 4), -5, dtype=torch.long)
    padded_k, padded_v = cache.gather_dequantize_slots(0, padded)
    assert torch.count_nonzero(padded_k) == 0
    assert torch.count_nonzero(padded_v) == 0


def test_gather_never_calls_the_dense_dequantizer(monkeypatch: pytest.MonkeyPatch) -> None:
    key, value = _tensors(seed=11)
    cache = HHSAKiviCache(_kivi_config(8, 4))
    cache.append(0, key, value)
    before = cache.dequantize_full(0)
    sel = _slot_matrix(cache, batch=2, tq=2, ksel=12)

    with monkeypatch.context() as scoped:

        def _explode(_qt: object) -> torch.Tensor:
            raise AssertionError("E3 gather must not invoke the dense dequantizer")

        scoped.setattr(hf_kivi_module, "dequantize_kv_per_channel", _explode)
        scoped.setattr(hf_kivi_module, "dequantize_kv_tensor", _explode)
        gathered_k, gathered_v = cache.gather_dequantize_slots(0, sel)
        assert torch.isfinite(gathered_k).all()
        assert torch.isfinite(gathered_v).all()

    # The reference path still works after the patch scope and did not mutate state.
    after = cache.dequantize_full(0)
    assert torch.equal(before[0], after[0])
    assert torch.equal(before[1], after[1])


# ---------------------------------------------------------------------------
# (b) GQA sparse attention over E3 slots matches dense-mask attention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key_bits,value_bits", [(8, 8), (8, 4), (4, 4)])
def test_sparse_attention_matches_dense_mask_gqa(key_bits: int, value_bits: int) -> None:
    batch, heads, tokens, dim = 2, 2, 160, 64
    hq, tq = 6, 6  # GQA: Hq != Hkv, Hq % Hkv == 0
    cfg = _kivi_config(key_bits, value_bits)
    key, value = _tensors(seed=200 + 10 * key_bits + value_bits, batch=batch, heads=heads,
                          tokens=tokens, dim_k=dim)
    cache = HHSAKiviCache(cfg)
    cache.append(0, key, value)

    gen = torch.Generator().manual_seed(777)
    query = torch.randn((batch, hq, tq, dim), generator=gen)
    scaling = dim**-0.5
    query_positions = torch.arange(tokens - tq, tokens).unsqueeze(0).expand(batch, -1)
    sel = _causal_attention_slots(cache, query_positions)
    assert int((sel < 0).sum()) == 0
    assert int((sel[1, 1, 1] == sel[1, 1, 0]).item()) == 1  # duplicate deliberately injected

    full_k, full_v = cache.dequantize_full(0)
    mask = _selection_mask(sel, tokens)
    assert bool(mask.any(dim=-1).all())

    dense_inputs = AttentionInputs(
        query=query,
        key=full_k.float(),
        value=full_v.float(),
        query_positions=query_positions,
        key_positions=torch.arange(tokens).unsqueeze(0).expand(batch, -1),
        valid_mask=mask,
        scaling=scaling,
        layer_idx=0,
    )
    reference = dense_attention_reference(dense_inputs).output
    out = sparse_attention_from_kivi_slots(query, cache, 0, sel, scaling)

    assert out.shape == (batch, hq, tq, dim)
    torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-4)

    # No valid slots -> zeros, never NaN.
    no_slots = torch.full((batch, tq, 4), -1, dtype=torch.long)
    zero_out = sparse_attention_from_kivi_slots(query, cache, 0, no_slots, scaling)
    assert torch.count_nonzero(zero_out) == 0

    # An empty candidate set is also defined and returns zeros.
    empty_sel = torch.zeros((batch, tq, 0), dtype=torch.long)
    empty_out = sparse_attention_from_kivi_slots(query, cache, 0, empty_sel, scaling)
    assert empty_out.shape == (batch, hq, tq, dim)
    assert torch.count_nonzero(empty_out) == 0

    # A 0-dim tensor scaling is accepted with the same semantics as the float.
    tensor_scaled = sparse_attention_from_kivi_slots(
        query, cache, 0, sel, torch.tensor(scaling)
    )
    assert torch.equal(tensor_scaled, out)

    # The helper rejects mismatched GQA head counts and query/cache head dims.
    with pytest.raises(ValueError, match="multiple"):
        sparse_attention_from_kivi_slots(query[:, :5], cache, 0, sel, scaling)
    with pytest.raises(ValueError, match="head_dim"):
        sparse_attention_from_kivi_slots(
            torch.randn(batch, hq, tq, dim + 8), cache, 0, sel, scaling
        )
    with pytest.raises(ValueError, match="incompatible"):
        sparse_attention_from_kivi_slots(query, cache, 0, sel[:, :2], scaling)


# ---------------------------------------------------------------------------
# (c) Exact live bytes, compression thresholds and zero duplicate BF16 storage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key_bits,value_bits,min_ratio",
    [(8, 8, 1.5), (8, 4, 2.0), (4, 4, 2.5)],
)
def test_live_bytes_exact_and_no_duplicate_bf16(
    key_bits: int, value_bits: int, min_ratio: float
) -> None:
    batch, heads = 1, 2
    tokens, group_size, window, sink, dim = 2048, 64, 128, 4, 64
    cfg = _kivi_config(
        key_bits,
        value_bits,
        group_size=group_size,
        recent_window=window,
        sink_tokens=sink,
    )
    key, value = _tensors(seed=31, batch=batch, heads=heads, tokens=tokens, dim_k=dim)
    cache = HHSAKiviCache(cfg)
    cache.append(0, key, value)

    nq = cache.quantized_tokens(0)
    residual = cache.residual_tokens(0)
    ng = cache.num_groups(0)
    assert nq == 1856
    assert ng == 29
    assert residual == 188
    assert residual < window + group_size
    assert cache.sink_tokens(0) == sink
    assert nq + residual + sink == tokens

    scale_bytes = 2  # float16 scales / zero points
    k_payload = batch * heads * (
        ng * group_size * dim if key_bits == 8 else ng * (group_size // 2) * dim
    )
    k_metadata = 2 * (batch * heads * ng * dim) * scale_bytes
    if value_bits == 8:
        v_payload = batch * heads * nq * dim
        v_metadata = batch * heads * nq * scale_bytes
    else:
        v_payload = batch * heads * nq * (dim // 2)
        v_metadata = 2 * (batch * heads * nq * (dim // group_size)) * scale_bytes
    full_precision = 2 * (batch * heads * (sink + residual) * dim) * 2  # K + V, BF16
    expected = k_payload + k_metadata + v_payload + v_metadata + full_precision
    baseline = batch * heads * tokens * (dim + dim) * 2

    assert cache.live_bytes() == expected
    assert cache.uncompressed_equivalent_bytes() == baseline
    assert cache.live_bytes() < cache.uncompressed_equivalent_bytes()
    assert cache.compression_ratio() == pytest.approx(baseline / expected)
    assert cache.compression_ratio() > min_ratio
    assert cache.kv_bytes_per_token() == pytest.approx(expected / tokens)

    tensors = cache.live_tensors(0)
    expected_names = {
        "layer0.sink_k",
        "layer0.sink_v",
        "layer0.k_quant.payload",
        "layer0.k_quant.scale",
        "layer0.k_quant.zero_point",
        "layer0.v_quant.payload",
        "layer0.v_quant.scale",
        "layer0.residual_k",
        "layer0.residual_v",
    }
    if value_bits == 4:
        expected_names.add("layer0.v_quant.zero_point")
    assert set(tensors) == expected_names
    assert sum(t.numel() * t.element_size() for t in tensors.values()) == expected

    # C-2: zero duplicate full-length BF16 K/V storage. Every full-precision tensor is short
    # and no tensor is even close to the uncompressed K+V element count.
    for name, tensor in tensors.items():
        if name.endswith(("sink_k", "sink_v", "residual_k", "residual_v")):
            assert tensor.dtype == torch.bfloat16
            assert int(tensor.shape[2]) < window + group_size
        assert tensor.numel() < batch * heads * tokens * (dim + dim), name
    assert max(t.shape[2] for t in tensors.values()) < tokens

    summary = cache.summary()
    assert summary["kv_mode"] == f"kivi_e3_k{key_bits}v{value_bits}"
    assert summary["num_layers"] == 1
    assert summary["tokens_cached"] == tokens
    assert summary["sink_tokens_cached"] == sink
    assert summary["quantized_tokens"] == nq
    assert summary["residual_tokens"] == residual
    assert summary["num_quantized_groups"] == ng
    assert summary["payload_bytes"] == k_payload + v_payload + full_precision
    assert summary["quantized_payload_bytes"] == k_payload + v_payload
    assert summary["full_precision_bytes"] == full_precision
    assert summary["residual_bytes"] == full_precision
    assert summary["metadata_bytes"] == k_metadata + v_metadata
    assert summary["total_bytes"] == expected
    assert summary["live_bytes"] == expected
    assert summary["uncompressed_kv_bytes"] == baseline
    assert summary["baseline_bytes"] == baseline
    assert summary["kv_bytes_per_token"] == pytest.approx(expected / tokens)
    assert summary["baseline_kv_bytes_per_token"] == pytest.approx(baseline / tokens)
    assert summary["compression_ratio"] == pytest.approx(baseline / expected)
    assert summary["hires_tokens"] == sink + residual
    assert summary["full_length_bf16_retained"] is False
    assert summary["peak_live_bytes"] >= expected


def test_incremental_append_releases_flushed_bf16() -> None:
    group_size, window, sink = 16, 8, 4
    cfg = _kivi_config(8, 8, group_size=group_size, recent_window=window, sink_tokens=sink)
    key, value = _tensors(seed=41, batch=1, heads=2, tokens=120, dim_k=32)
    cache = HHSAKiviCache(cfg)

    sizes: list[int] = []
    for i in range(120):
        cache.append(0, key[:, :, i : i + 1, :], value[:, :, i : i + 1, :])
        sizes.append(cache.live_bytes())
        assert cache.residual_tokens(0) < window + group_size
        assert cache.tokens(0) == i + 1

    # Flush steps release BF16 residual slices, so live bytes actually fall even while tokens
    # are being appended.
    decreases = sum(1 for prev, cur in zip(sizes, sizes[1:]) if cur < prev)
    assert decreases >= 1
    assert cache.quantized_tokens(0) == (120 - window - sink) // group_size * group_size
    assert cache.live_bytes() < cache.uncompressed_equivalent_bytes()
    assert cache.live_bytes() == sizes[-1]


# ---------------------------------------------------------------------------
# (d) Streaming Prefill/Decode equivalence and strict causality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key_bits,value_bits", [(8, 8), (8, 4), (4, 4)])
def test_streaming_prefill_plus_decode_matches_single_shot(
    key_bits: int, value_bits: int
) -> None:
    batch, heads, tokens, dim = 1, 2, 500, 32
    group_size, window, sink = 32, 24, 4
    prefill = 300
    cfg = _kivi_config(
        key_bits,
        value_bits,
        group_size=group_size,
        recent_window=window,
        sink_tokens=sink,
    )
    key, value = _tensors(
        seed=500 + 10 * key_bits + value_bits,
        batch=batch,
        heads=heads,
        tokens=tokens,
        dim_k=dim,
    )

    single = HHSAKiviCache(cfg)
    single.append(0, key, value)
    assert single.num_groups(0) == 14  # crosses many group_size boundaries

    stream = HHSAKiviCache(cfg)
    stream.append(0, key[:, :, :prefill, :], value[:, :, :prefill, :])
    for i in range(prefill, tokens):
        stream.append(0, key[:, :, i : i + 1, :], value[:, :, i : i + 1, :])

    single_tensors = single.live_tensors(0)
    stream_tensors = stream.live_tensors(0)
    assert set(single_tensors) == set(stream_tensors)
    for name in single_tensors:
        assert torch.equal(single_tensors[name], stream_tensors[name]), name
    assert single.live_bytes() == stream.live_bytes()
    assert single.tokens(0) == stream.tokens(0) == tokens
    assert single.quantized_tokens(0) == stream.quantized_tokens(0)
    assert single.residual_tokens(0) == stream.residual_tokens(0)

    single_k, single_v = single.dequantize_full(0)
    stream_k, stream_v = stream.dequantize_full(0)
    assert torch.equal(single_k, stream_k)
    assert torch.equal(single_v, stream_v)

    # Irregular chunk sizes (including single-token and multi-group chunks) are also exact.
    irregular = HHSAKiviCache(cfg)
    schedule = [1, 7, 61, 3, 128, 5, 33, 17, 64, 45, 100, 36]
    offset = 0
    for chunk in schedule:
        end = min(tokens, offset + chunk)
        irregular.append(0, key[:, :, offset:end, :], value[:, :, offset:end, :])
        offset = end
    assert offset == tokens
    for name, tensor in irregular.live_tensors(0).items():
        assert torch.equal(tensor, single_tensors[name]), name
    assert torch.equal(irregular.dequantize_full(0)[0], single_k)


@pytest.mark.parametrize("key_bits,value_bits", [(8, 8), (4, 4)])
def test_future_token_mutation_preserves_prior_quantized_groups(
    key_bits: int, value_bits: int
) -> None:
    batch, heads, tokens, dim = 1, 2, 500, 32
    group_size, window, sink = 32, 24, 4
    mutation_start = 200
    cfg = _kivi_config(
        key_bits,
        value_bits,
        group_size=group_size,
        recent_window=window,
        sink_tokens=sink,
    )
    key, value = _tensors(
        seed=900 + 10 * key_bits + value_bits,
        batch=batch,
        heads=heads,
        tokens=tokens,
        dim_k=dim,
    )
    reference = HHSAKiviCache(cfg)
    reference.append(0, key, value)

    mutated_key = key.clone()
    mutated_value = value.clone()
    gen = torch.Generator().manual_seed(4242)
    mutated_key[:, :, mutation_start:, :] = (
        torch.randn(
            (batch, heads, tokens - mutation_start, dim), generator=gen
        ).to(torch.bfloat16)
        * 10.0
    )
    mutated_value[:, :, mutation_start:, :] = (
        torch.randn(
            (batch, heads, tokens - mutation_start, dim), generator=gen
        ).to(torch.bfloat16)
        * 10.0
    )
    mutated = HHSAKiviCache(cfg)
    mutated.append(0, mutated_key, mutated_value)

    safe_groups = (mutation_start - sink) // group_size  # groups fully before the mutation
    safe_quantized = safe_groups * group_size
    assert safe_groups == 6

    ref_tensors = reference.live_tensors(0)
    mut_tensors = mutated.live_tensors(0)
    # Sink and every completed group strictly before the mutation point are bit-exact.
    assert torch.equal(ref_tensors["layer0.sink_k"], mut_tensors["layer0.sink_k"])
    assert torch.equal(ref_tensors["layer0.sink_v"], mut_tensors["layer0.sink_v"])
    assert torch.equal(
        ref_tensors["layer0.k_quant.payload"][:, :, :safe_groups],
        mut_tensors["layer0.k_quant.payload"][:, :, :safe_groups],
    )
    assert torch.equal(
        ref_tensors["layer0.k_quant.scale"][:, :, :safe_groups],
        mut_tensors["layer0.k_quant.scale"][:, :, :safe_groups],
    )
    assert torch.equal(
        ref_tensors["layer0.k_quant.zero_point"][:, :, :safe_groups],
        mut_tensors["layer0.k_quant.zero_point"][:, :, :safe_groups],
    )
    assert torch.equal(
        ref_tensors["layer0.v_quant.payload"][:, :, :safe_quantized],
        mut_tensors["layer0.v_quant.payload"][:, :, :safe_quantized],
    )
    assert torch.equal(
        ref_tensors["layer0.v_quant.scale"][:, :, :safe_quantized],
        mut_tensors["layer0.v_quant.scale"][:, :, :safe_quantized],
    )

    ref_full_k, ref_full_v = reference.dequantize_full(0)
    mut_full_k, mut_full_v = mutated.dequantize_full(0)
    prefix = sink + safe_quantized
    assert torch.equal(ref_full_k[:, :, :prefix], mut_full_k[:, :, :prefix])
    assert torch.equal(ref_full_v[:, :, :prefix], mut_full_v[:, :, :prefix])
    # The mutation is real (test is not vacuous).
    assert not torch.equal(ref_full_k, mut_full_k)
    assert not torch.equal(ref_full_v, mut_full_v)

    # Gather over unaffected slots still matches the reference cache.
    sel = torch.zeros((batch, 2, safe_groups + 2), dtype=torch.long)
    sel[0, 0, :] = torch.arange(0, safe_groups + 2)
    sel[0, 1, :] = torch.arange(tokens - (safe_groups + 2), tokens)
    ref_gathered = reference.gather_dequantize_slots(0, sel)
    mut_gathered = mutated.gather_dequantize_slots(0, sel)
    assert torch.equal(
        ref_gathered[0][:, :, 0, :safe_groups], mut_gathered[0][:, :, 0, :safe_groups]
    )
    assert torch.equal(
        ref_gathered[1][:, :, 0, :safe_groups], mut_gathered[1][:, :, 0, :safe_groups]
    )
    # The last residual slots were mutated, so the comparison is not vacuous.
    assert not torch.equal(ref_gathered[0][:, :, 1, -2:], mut_gathered[0][:, :, 1, -2:])


def test_sink_fills_across_single_token_appends() -> None:
    group_size, window, sink = 8, 4, 4
    cfg = _kivi_config(8, 8, group_size=group_size, recent_window=window, sink_tokens=sink)
    key, value = _tensors(seed=61, batch=1, heads=2, tokens=40, dim_k=32)

    single = HHSAKiviCache(cfg)
    single.append(0, key, value)

    stream = HHSAKiviCache(cfg)
    for i in range(40):
        stream.append(0, key[:, :, i : i + 1, :], value[:, :, i : i + 1, :])
        assert stream.tokens(0) == i + 1
        assert stream.sink_tokens(0) == min(i + 1, sink)
        if i + 1 <= sink:
            assert stream.quantized_tokens(0) == 0
            assert stream.residual_tokens(0) == 0

    assert stream.sink_tokens(0) == sink
    for name, tensor in single.live_tensors(0).items():
        assert torch.equal(tensor, stream.live_tensors(0)[name]), name
    assert torch.equal(single.dequantize_full(0)[0], stream.dequantize_full(0)[0])


# ---------------------------------------------------------------------------
# Configuration, validation, ownership and multi-layer accounting
# ---------------------------------------------------------------------------


def test_config_and_append_validation() -> None:
    with pytest.raises(TypeError, match="QuantizedKVConfig"):
        HHSAKiviCache({"group_size": 16})  # type: ignore[arg-type]

    per_token_key = QuantizedKVConfig(
        bits=8,
        group_size=16,
        key_bits=8,
        value_bits=8,
        key_quant_axis="per_token",
        value_quant_axis="per_token",
        sink_tokens=4,
    )
    with pytest.raises(ValueError, match="per_channel"):
        HHSAKiviCache(per_token_key)

    per_channel_value = QuantizedKVConfig(
        bits=8,
        group_size=16,
        key_bits=8,
        value_bits=8,
        key_quant_axis="per_channel",
        value_quant_axis="per_channel",
        sink_tokens=4,
    )
    with pytest.raises(ValueError, match="per_token"):
        HHSAKiviCache(per_channel_value)

    # INT4 per-token Values need head_dim_v divisible by group_size.
    cfg = _kivi_config(4, 4, group_size=16)
    cache = HHSAKiviCache(cfg)
    bad_k = torch.randn((1, 1, 20, 32), dtype=torch.bfloat16)
    bad_v = torch.randn((1, 1, 20, 40), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="divisible"):
        cache.append(0, bad_k, bad_v)

    key, value = _tensors(seed=71)
    cache = HHSAKiviCache(_kivi_config(8, 8))
    with pytest.raises(ValueError, match="4D"):
        cache.append(0, torch.zeros((2, 160), dtype=torch.bfloat16), torch.zeros((2, 160)))
    with pytest.raises(ValueError, match="at least one"):
        cache.append(
            0,
            torch.zeros((2, 2, 0, 64), dtype=torch.bfloat16),
            torch.zeros((2, 2, 0, 64), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="dtype"):
        cache.append(0, key, value.float())
    with pytest.raises(ValueError, match=r"\[B, Hkv, T\]"):
        cache.append(0, key, value[:, :1])

    cache.append(0, key, value)
    with pytest.raises(ValueError, match="shape changed"):
        cache.append(0, key[:, :, :, :32], value[:, :, :, :32])
    with pytest.raises(ValueError, match="shape changed"):
        cache.append(0, key[:1], value[:1])
    with pytest.raises(ValueError, match="dtype changed"):
        cache.append(0, key.float(), value.float())


def test_cache_owns_its_storage_after_append() -> None:
    cfg = _kivi_config(8, 4)
    key, value = _tensors(seed=81)
    cache = HHSAKiviCache(cfg)
    cache.append(0, key, value)
    reference_k, reference_v = cache.dequantize_full(0)
    sel = _slot_matrix(cache, batch=2, tq=2, ksel=12)
    reference_gather = cache.gather_dequantize_slots(0, sel)

    # Mutating the caller's tensors must not corrupt sink/residual storage.
    key.mul_(0.0)
    value.mul_(0.0)
    after_k, after_v = cache.dequantize_full(0)
    assert torch.equal(reference_k, after_k)
    assert torch.equal(reference_v, after_v)
    after_gather = cache.gather_dequantize_slots(0, sel)
    assert torch.equal(reference_gather[0], after_gather[0])
    assert torch.equal(reference_gather[1], after_gather[1])


def test_multilayer_accounting_and_clear() -> None:
    cfg = _kivi_config(8, 8)
    key0, value0 = _tensors(seed=91, batch=1, heads=2, tokens=160, dim_k=64)
    key1, value1 = _tensors(seed=92, batch=1, heads=2, tokens=100, dim_k=64)

    cache = HHSAKiviCache(cfg)
    cache.append(0, key0, value0)
    cache.append(1, key1, value1)
    assert cache.layers == (0, 1)
    assert cache.tokens(0) == 160 and cache.tokens(1) == 100

    layer0 = HHSAKiviCache(cfg)
    layer0.append(0, key0, value0)
    layer1 = HHSAKiviCache(cfg)
    layer1.append(0, key1, value1)

    assert cache.live_bytes() == layer0.live_bytes() + layer1.live_bytes()
    assert cache.uncompressed_equivalent_bytes() == (
        layer0.uncompressed_equivalent_bytes() + layer1.uncompressed_equivalent_bytes()
    )
    # Per-sequence token denominator follows the deepest tracked layer, like QuantizedKVCache.
    assert cache.kv_bytes_per_token() == pytest.approx(cache.live_bytes() / 160)
    summary = cache.summary()
    assert summary["num_layers"] == 2
    assert summary["tokens_cached"] == 160
    assert summary["total_bytes"] == cache.live_bytes()

    cache.clear()
    assert cache.layers == ()
    assert cache.live_bytes() == 0
    assert cache.uncompressed_equivalent_bytes() == 0
    assert cache.compression_ratio() == 0.0
    assert cache.kv_bytes_per_token() is None
    cleared = cache.summary()
    assert cleared["num_layers"] == 0
    assert cleared["tokens_cached"] == 0
    assert cleared["total_bytes"] == 0
    assert cleared["compression_ratio"] is None
    assert cleared["kv_bytes_per_token"] is None


def test_zero_sink_zero_window_is_fully_quantized() -> None:
    batch, heads, tokens, dim = 1, 2, 32, 32
    group_size = 8
    cfg = _kivi_config(
        8,
        8,
        group_size=group_size,
        recent_window=0,
        sink_tokens=0,
    )
    key, value = _tensors(seed=101, batch=batch, heads=heads, tokens=tokens, dim_k=dim)
    cache = HHSAKiviCache(cfg)
    cache.append(0, key, value)

    assert cache.sink_tokens(0) == 0
    assert cache.quantized_tokens(0) == tokens
    assert cache.residual_tokens(0) == 0
    assert cache.num_groups(0) == tokens // group_size
    assert "layer0.sink_k" not in cache.live_tensors(0)
    assert "layer0.residual_k" not in cache.live_tensors(0)

    sel = torch.arange(tokens, dtype=torch.long).reshape(1, tokens // group_size, group_size)
    gathered_k, gathered_v = cache.gather_dequantize_slots(0, sel)
    full_k, full_v = cache.dequantize_full(0)
    ref_k, ref_v = _reference_gather(full_k, full_v, sel)
    assert torch.equal(gathered_k, ref_k)
    assert torch.equal(gathered_v, ref_v)

    summary = cache.summary()
    assert summary["sink_tokens_cached"] == 0
    assert summary["residual_tokens"] == 0
    assert summary["quantized_tokens"] == tokens
    assert summary["kv_mode"] == "kivi_e3_k8v8"
