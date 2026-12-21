"""Unit and regression tests for HybridKiviDynamicCache (Phase 8A Priority 4).

Covers all 15 required invariants on CPU without GPU:
  1. GDN (linear_attention) conv & recurrent state parity with native DynamicCache
  2. Prefill + decode consistency (full_attention KIVI + GDN native states)
  3. Multi-step autoregressive decode state & sequence-length progression
  4. Chunked prefill (multi-chunk append) equivalence with single-shot prefill
  5. Sequence length & mask-size consistency across full and linear layers
  6. Cache reset clears KIVI + GDN states cleanly for reuse
  7. Batch separation (batch=2 independent sequences, no cross-batch bleed)
  8. Request isolation (two independent HybridKiviDynamicCache instances)
  9. Recent-window -> quantized group transition (exact flushing & zero duplicate BF16)
 10. Sink token retention in original dtype
 11. Quantization group boundaries (exact multiples and remainder tails)
 12. Fused / E3 sparse_attention_from_kivi_slots decode compatibility
 13. Pure-attention Qwen3 HFKiviDynamicCache regression (untouched behavior)
 14. IndexerKVCache independence (WeakKeyDictionary keyed by HybridKiviDynamicCache)
 15. Explicit rejection of unsupported ops (crop, reorder, batch_select, offload) &
     is_compileable=False (StaticCache / CUDA Graph contract)
"""

from __future__ import annotations

from types import SimpleNamespace
from weakref import WeakKeyDictionary

import pytest
import torch
from transformers.cache_utils import DynamicCache, LinearAttentionLayer

from hhsa.cache.hf_kivi_cache import (
    HFKiviDynamicCache,
    make_kivi_cache_for_mode,
    sparse_attention_from_kivi_slots,
)
from hhsa.cache.hybrid_kivi_cache import (
    HybridKiviDynamicCache,
    KiviCacheLayer,
    make_hybrid_kivi_cache_for_mode,
)
from hhsa.core.indexer import IndexerKVCache


def _qwen35_like_config(num_layers: int = 8):
    """Minimal Qwen3.5-style hybrid config: 3 linear_attention + 1 full_attention per block."""
    from transformers import PreTrainedConfig

    layer_types = [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
        for i in range(num_layers)
    ]
    return PreTrainedConfig(
        num_hidden_layers=num_layers,
        layer_types=layer_types,
    )


def _make_kv(b: int, h: int, t: int, d: int, *, seed: int = 0, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn((b, h, t, d), generator=g, dtype=torch.float32).to(dtype)
    v = torch.randn((b, h, t, d), generator=g, dtype=torch.float32).to(dtype)
    return k, v


# 1. GDN state parity with native DynamicCache
def test_01_gdn_state_parity_with_native_dynamic_cache() -> None:
    cfg = _qwen35_like_config(8)  # full: [3, 7], linear: [0, 1, 2, 4, 5, 6]
    native = DynamicCache(config=cfg)
    hybrid = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=8, sink_tokens=2)

    assert isinstance(hybrid, DynamicCache)
    assert hybrid.full_attention_layers == (3, 7)
    assert hybrid.linear_attention_layers == (0, 1, 2, 4, 5, 6)
    for lid in hybrid.full_attention_layers:
        assert isinstance(hybrid.layers[lid], KiviCacheLayer)
    for lid in hybrid.linear_attention_layers:
        assert isinstance(hybrid.layers[lid], LinearAttentionLayer)

    conv_in = torch.randn(1, 16, 6, dtype=torch.bfloat16)
    rec_in = torch.randn(1, 4, 8, 8, dtype=torch.float32)
    for lid in hybrid.linear_attention_layers:
        out_n = native.update_conv_state(conv_in.clone(), lid, conv_kernel_size=4)
        out_h = hybrid.update_conv_state(conv_in.clone(), lid, conv_kernel_size=4)
        assert torch.equal(out_n, out_h)
        r_n = native.update_recurrent_state(rec_in.clone(), lid)
        r_h = hybrid.update_recurrent_state(rec_in.clone(), lid)
        assert torch.equal(r_n, r_h)
        assert torch.equal(native.get_conv_state(lid), hybrid.get_conv_state(lid))
        assert torch.equal(native.get_recurrent_state(lid), hybrid.get_recurrent_state(lid))
    assert hybrid.gdn_state_bytes() > 0


# 2. Prefill + decode consistency
def test_02_prefill_and_decode_consistency() -> None:
    cfg = _qwen35_like_config(8)
    cache = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=2)
    k_pre, v_pre = _make_kv(1, 2, 14, 16, seed=1)
    for lid in cache.full_attention_layers:
        k_ret, v_ret = cache.update(k_pre, v_pre, lid)
        # Returns incoming slice directly without retaining dense history on layer
        assert k_ret.shape == k_pre.shape and v_ret.shape == v_pre.shape
        assert cache.layers[lid].keys is None and cache.layers[lid].values is None

    k_dec, v_dec = _make_kv(1, 2, 1, 16, seed=2)
    for lid in cache.full_attention_layers:
        k_ret, v_ret = cache.update(k_dec, v_dec, lid)
        assert k_ret.shape == (1, 2, 1, 16)
        assert cache.get_seq_length(lid) == 15
    assert cache.get_seq_length() == 15


# 3. Multi-step decode progression
def test_03_multistep_decode_progression() -> None:
    cfg = _qwen35_like_config(8)
    cache = make_hybrid_kivi_cache_for_mode("kivi_k4v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=2)
    k_pre, v_pre = _make_kv(1, 2, 10, 16, seed=10)
    for lid in cache.full_attention_layers:
        cache.update(k_pre, v_pre, lid)
    for step in range(1, 13):
        k_step, v_step = _make_kv(1, 2, 1, 16, seed=100 + step)
        for lid in cache.full_attention_layers:
            cache.update(k_step, v_step, lid)
        assert cache.get_seq_length() == 10 + step
    # After 22 tokens with sink=2, recent=4, group=4: quantized tokens >= 16
    assert cache.kivi.quantized_tokens(3) == 16
    assert cache.kivi.sink_tokens(3) == 2
    assert cache.kivi.residual_tokens(3) == 4


# 4. Chunked prefill matches single-shot prefill bit-identically
def test_04_chunked_prefill_matches_single_shot() -> None:
    cfg = _qwen35_like_config(4)
    c_single = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=2)
    c_chunked = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=2)
    k_all, v_all = _make_kv(1, 2, 24, 16, seed=7)
    c_single.update(k_all, v_all, 3)
    for start in range(0, 24, 6):
        c_chunked.update(k_all[:, :, start : start + 6, :], v_all[:, :, start : start + 6, :], 3)

    k1, v1 = c_single.kivi.dequantize_full(3)
    k2, v2 = c_chunked.kivi.dequantize_full(3)
    assert torch.equal(k1, k2)
    assert torch.equal(v1, v2)


# 5. Sequence length & mask-size consistency across full and linear layers
def test_05_seq_length_and_mask_sizes_consistency() -> None:
    cfg = _qwen35_like_config(8)
    cache = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=2)
    assert cache.get_seq_length() == 0
    assert cache.get_seq_length(0) == 0
    assert cache.get_mask_sizes(torch.arange(5), layer_idx=3) == (5, 0)
    k, v = _make_kv(1, 2, 12, 16, seed=3)
    for lid in cache.full_attention_layers:
        cache.update(k, v, lid)
    assert cache.get_seq_length() == 12
    assert cache.get_seq_length(0) == 12  # linear layer delegates to first full layer
    assert cache.get_seq_length(3) == 12
    assert cache.get_mask_sizes(1, layer_idx=3) == (13, 0)
    assert cache.get_mask_sizes(torch.tensor([12]), layer_idx=7) == (13, 0)


# 6. Cache reset clears KIVI + GDN states cleanly
def test_06_reset_clears_all_states() -> None:
    cfg = _qwen35_like_config(4)
    cache = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=2)
    k, v = _make_kv(1, 2, 16, 16, seed=4)
    cache.update(k, v, 3)
    cache.update_conv_state(torch.randn(1, 8, 4), 0, conv_kernel_size=4)
    cache.update_recurrent_state(torch.randn(1, 2, 4, 4), 0)
    assert cache.get_seq_length() == 16
    assert cache.live_bytes() > 0

    cache.reset()
    assert cache.get_seq_length() == 0
    assert cache.live_bytes() == 0
    assert cache.get_conv_state(0) is None
    assert cache.get_recurrent_state(0) is None


# 7. Batch separation (batch=2 independent sequences)
def test_07_batch_separation() -> None:
    cfg = _qwen35_like_config(4)
    cache = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=2)
    k, v = _make_kv(2, 2, 16, 16, seed=5)
    k[1] = k[1] * 3.0 + 1.5
    cache.update(k, v, 3)

    c0 = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=2)
    c1 = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=2)
    c0.update(k[0:1], v[0:1], 3)
    c1.update(k[1:2], v[1:2], 3)

    kb, vb = cache.kivi.dequantize_full(3)
    k0, v0 = c0.kivi.dequantize_full(3)
    k1, v1 = c1.kivi.dequantize_full(3)
    assert torch.equal(kb[0:1], k0)
    assert torch.equal(kb[1:2], k1)
    assert torch.equal(vb[0:1], v0)
    assert torch.equal(vb[1:2], v1)


# 8. Request isolation (independent instances)
def test_08_request_isolation() -> None:
    cfg = _qwen35_like_config(4)
    req_a = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=2)
    req_b = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=2)
    ka, va = _make_kv(1, 2, 12, 16, seed=8)
    kb, vb = _make_kv(1, 2, 20, 16, seed=9)
    req_a.update(ka, va, 3)
    req_b.update(kb, vb, 3)
    assert req_a.get_seq_length() == 12
    assert req_b.get_seq_length() == 20
    req_a.reset()
    assert req_a.get_seq_length() == 0
    assert req_b.get_seq_length() == 20


# 9. Recent window -> quantized group transition & zero duplicate BF16
def test_09_recent_to_quant_transition_and_no_duplicate_bf16() -> None:
    cfg = _qwen35_like_config(4)
    cache = make_hybrid_kivi_cache_for_mode("kivi_k4v4", model_config=cfg, group_size=8, recent_window=8, sink_tokens=4)
    # 12 tokens = 4 sink + 8 residual, 0 quantized
    k1, v1 = _make_kv(1, 4, 12, 32, seed=11)
    cache.update(k1, v1, 3)
    assert cache.kivi.quantized_tokens(3) == 0
    assert cache.kivi.residual_tokens(3) == 8

    # Append 8 more -> 20 tokens = 4 sink + 8 quantized + 8 residual
    k2, v2 = _make_kv(1, 4, 8, 32, seed=12)
    cache.update(k2, v2, 3)
    assert cache.kivi.quantized_tokens(3) == 8
    assert cache.kivi.residual_tokens(3) == 8

    # Long sequence strictly shrinks vs uncompressed BF16 (proving no duplicate BF16 history)
    k3, v3 = _make_kv(1, 4, 256, 32, seed=13)
    cache.update(k3, v3, 3)
    assert cache.live_bytes() < cache.uncompressed_equivalent_bytes() * 0.6
    # Production group_size=64 achieves >2.5x compression (< 0.40x of BF16 at T=1024)
    cache_g64 = make_hybrid_kivi_cache_for_mode("kivi_k4v4", model_config=cfg, group_size=64, recent_window=64, sink_tokens=4)
    k_long, v_long = _make_kv(1, 4, 1024, 64, seed=14)
    cache_g64.update(k_long, v_long, 3)
    assert cache_g64.live_bytes() < cache_g64.uncompressed_equivalent_bytes() * 0.40
    assert cache.layers[3].keys is None and cache.layers[3].values is None


# 10. Sink token retention in original dtype
def test_10_sink_token_exact_retention() -> None:
    cfg = _qwen35_like_config(4)
    cache = make_hybrid_kivi_cache_for_mode("kivi_k4v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=4)
    k, v = _make_kv(1, 2, 32, 16, seed=14)
    cache.update(k, v, 3)
    k_dq, v_dq = cache.kivi.dequantize_full(3)
    assert torch.equal(k_dq[:, :, :4, :], k[:, :, :4, :])
    assert torch.equal(v_dq[:, :, :4, :], v[:, :, :4, :])


# 11. Group boundary exact multiples and remainder tails
@pytest.mark.parametrize("seq_len", [1, 4, 11, 12, 15, 16, 17, 23, 24, 25])
def test_11_group_boundaries(seq_len: int) -> None:
    cfg = _qwen35_like_config(4)
    cache = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=8, sink_tokens=4)
    k, v = _make_kv(1, 2, seq_len, 16, seed=seq_len)
    cache.update(k, v, 3)
    assert cache.get_seq_length(3) == seq_len
    s = cache.kivi.sink_tokens(3)
    q = cache.kivi.quantized_tokens(3)
    r = cache.kivi.residual_tokens(3)
    assert s + q + r == seq_len
    assert q % 4 == 0


# 12. E3 / Fused decode compatibility via sparse_attention_from_kivi_slots
def test_12_e3_sparse_decode_compatibility() -> None:
    cfg = _qwen35_like_config(4)
    cache = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=2)
    k, v = _make_kv(1, 2, 24, 32, seed=21)
    cache.update(k, v, 3)
    q = torch.randn(1, 8, 1, 32, dtype=torch.bfloat16)  # GQA: Hq=8, Hkv=2
    slots = torch.tensor([[[0, 1, 5, 10, 18, 22, 23, -1]]], dtype=torch.long)
    out = sparse_attention_from_kivi_slots(q, cache.kivi, 3, slots, scaling=32 ** -0.5, unique_slots=True)
    assert out.shape == (1, 8, 1, 32)
    assert torch.isfinite(out).all()


# 13. Qwen3 pure-attention HFKiviDynamicCache regression
def test_13_qwen3_hfkivi_regression() -> None:
    c = make_kivi_cache_for_mode("kivi_k8v4", group_size=4, recent_window=4, sink_tokens=2)
    assert isinstance(c, HFKiviDynamicCache)
    k, v = _make_kv(1, 2, 20, 16, seed=31)
    kr, vr = c.update(k, v, 0)
    assert kr.shape == k.shape and vr.shape == v.shape
    assert c.get_seq_length(0) == 20
    assert c.live_bytes() < c.uncompressed_equivalent_bytes()


# 14. IndexerKVCache independence keyed by HybridKiviDynamicCache
def test_14_indexer_kv_cache_independence() -> None:
    cfg = _qwen35_like_config(4)
    cache = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=2)
    idx_map: WeakKeyDictionary[DynamicCache, IndexerKVCache] = WeakKeyDictionary()
    idx_cache = IndexerKVCache()
    idx_map[cache] = idx_cache
    raw_k = torch.randn(1, 1, 12, 16, dtype=torch.bfloat16)
    pos = torch.arange(12).unsqueeze(0)
    valid = torch.ones((1, 12), dtype=torch.bool)
    idx_cache.update_blocks(3, raw_k, pos, valid, block_size=4, k_norm=None, rope_theta=1e6, expected_tk=12)
    assert idx_map[cache].used_bytes() == 3 * 16 * 2
    # Resetting Main KV cache does not silently mutate IndexerKVCache
    cache.reset()
    assert idx_map[cache].used_bytes() == 3 * 16 * 2


# 15. Unsupported ops explicitly rejected + StaticCache/CUDA Graph contract
def test_15_unsupported_ops_and_compileable_contract() -> None:
    cfg = _qwen35_like_config(4)
    cache = make_hybrid_kivi_cache_for_mode("kivi_k8v4", model_config=cfg, group_size=4, recent_window=4, sink_tokens=2)
    assert cache.is_compileable is False
    assert cache.layers[3].is_compileable is False
    with pytest.raises(NotImplementedError):
        cache.crop(2)
    with pytest.raises(NotImplementedError):
        cache.reorder_cache(torch.tensor([0]))
    with pytest.raises(NotImplementedError):
        cache.batch_repeat_interleave(2)
    with pytest.raises(NotImplementedError):
        cache.batch_select_indices(torch.tensor([0]))
    with pytest.raises(NotImplementedError):
        cache.offload(3)
    with pytest.raises(NotImplementedError):
        cache.prefetch(3)


def test_kivi_fp16_quantization_scale_underflow_zero_tiny_large_stays_finite():
    from hhsa.cache.quantized_kv_cache import (
        dequantize_kv_per_channel,
        dequantize_kv_tensor,
        quantize_kv_per_channel,
        quantize_kv_tensor,
    )

    tiny = torch.zeros(1, 1, 64, 4); tiny[:, :, :, 0] = torch.linspace(0, 5e-6, 64)
    for fn, dequant, bits in ((quantize_kv_per_channel, dequantize_kv_per_channel, 4), (quantize_kv_tensor, dequantize_kv_tensor, 4)):
        kwargs = {"bits": bits, "group_size": 64 if fn is quantize_kv_per_channel else 4, "scale_dtype": torch.float16}
        quantized = fn(tiny, **kwargs); restored = dequant(quantized); assert bool(torch.isfinite(quantized.scale).all()); assert bool(torch.isfinite(restored).all()); assert quantized.scale.to(torch.float32).min() > 0
        if quantized.zero_point is not None: assert bool(torch.isfinite(quantized.zero_point).all())
    zero = torch.zeros(1, 1, 64, 4); quantized_zero = quantize_kv_tensor(zero, bits=4, group_size=4, scale_dtype=torch.float16); restored_zero = dequantize_kv_tensor(quantized_zero); assert bool(torch.isfinite(restored_zero).all())
    large = torch.full((1, 1, 64, 4), 70000.0); quantized_large = quantize_kv_tensor(large, bits=4, group_size=4, scale_dtype=torch.float16); restored_large = dequantize_kv_tensor(quantized_large); assert bool(torch.isfinite(restored_large).all())
    assert bool(torch.isfinite(quantized_large.zero_point).all()) if quantized_large.zero_point is not None else True
