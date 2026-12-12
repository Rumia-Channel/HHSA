"""CPU unit tests for CUDA-Graph-safe HybridKiviStaticCache (K8V4 / K4V4)."""

from __future__ import annotations

import pytest
import torch
from transformers import PretrainedConfig

from hhsa.cache.hf_kivi_cache import HHSAKiviCache, sparse_attention_from_kivi_slots
from hhsa.cache.hybrid_kivi_static_cache import (
    HybridKiviStaticCache,
    KiviStaticCacheLayer,
    make_hybrid_kivi_static_cache_for_mode,
)
from hhsa.cache.quantized_kv_cache import QuantizedKVConfig
from hhsa.kernels.triton_kivi_static_graph import (
    compute_ring_capacity,
    triton_kivi_static_sparse_attention,
)


def _make_mock_hybrid_config(num_layers: int = 8):
    # Mimics Qwen3.5 3:1 linear_attention : full_attention ratio
    layer_types = [
        "full_attention" if (i % 4 == 3) else "linear_attention" for i in range(num_layers)
    ]
    return PretrainedConfig(
        num_hidden_layers=num_layers,
        layer_types=layer_types,
        sliding_window=None,
    )


@pytest.mark.parametrize("mode", ["kivi_k8v4", "kivi_k4v4"])
def test_kivi_static_multi_boundary_parity_vs_dynamic_reference(mode: str) -> None:
    """Verify exact bit-for-bit parity across 2+ quantization group boundaries vs HHSAKiviCache."""
    torch.manual_seed(42)
    hkv, hq, d = 4, 16, 128
    g, w, s = 64, 128, 4
    prefill_len = 189  # S=4, W=128, G=64 -> 1st boundary at total=196 (step 6), 2nd at 260 (step 70), 3rd at 324 (step 134)
    decode_steps = 140
    max_cache_len = prefill_len + decode_steps + 16

    key_bits = 8 if mode == "kivi_k8v4" else 4
    cfg = QuantizedKVConfig(
        bits=8,
        group_size=g,
        key_bits=key_bits,
        value_bits=4,
        key_quant_axis="per_channel",
        value_quant_axis="per_token",
        quantize_recent_window=w,
        sink_tokens=s,
    )
    ref_kivi = HHSAKiviCache(cfg)
    stat_layer = KiviStaticCacheLayer(kivi_config=cfg, layer_idx=3, max_cache_len=max_cache_len)

    # Prefill
    k_pre = torch.randn((1, hkv, prefill_len, d), dtype=torch.bfloat16)
    v_pre = torch.randn((1, hkv, prefill_len, d), dtype=torch.bfloat16)
    ref_kivi.append(3, k_pre, v_pre)
    stat_layer.update(k_pre, v_pre)

    # Zero dual-retention invariant
    assert stat_layer.keys is None and stat_layer.values is None
    assert stat_layer.get_seq_length() == prefill_len
    assert int(stat_layer.quant_len_buf.item()) == 0

    boundary_steps = [5, 6, 7, 69, 70, 71, 133, 134, 135, 139]
    scaling = d ** -0.5

    for step in range(decode_steps):
        k_tok = torch.randn((1, hkv, 1, d), dtype=torch.bfloat16)
        v_tok = torch.randn((1, hkv, 1, d), dtype=torch.bfloat16)
        ref_kivi.append(3, k_tok, v_tok)
        stat_layer.update(k_tok, v_tok)

        assert stat_layer.keys is None and stat_layer.values is None
        cur_total = prefill_len + step + 1
        assert int(stat_layer.total_len_buf.item()) == cur_total

        if step in boundary_steps:
            # Verify quantized prefix length matches reference exactly
            ref_st = ref_kivi._layers[3]
            assert int(stat_layer.quant_len_buf.item()) == ref_st.num_quantized

            # Verify quantized payloads & scales match bit-for-bit
            if ref_st.num_quantized > 0:
                ng = ref_st.num_quantized // g
                assert torch.equal(stat_layer.kq_p[:, :, :ng], ref_st.k_quant.payload)
                assert torch.equal(stat_layer.kq_s[:, :, :ng], ref_st.k_quant.scale)
                assert torch.equal(stat_layer.kq_z[:, :, :ng], ref_st.k_quant.zero_point)
                assert torch.equal(stat_layer.vq_p[:, :, : ref_st.num_quantized], ref_st.v_quant.payload)
                assert torch.equal(stat_layer.vq_s[:, :, : ref_st.num_quantized], ref_st.v_quant.scale)
                assert torch.equal(stat_layer.vq_z[:, :, : ref_st.num_quantized], ref_st.v_quant.zero_point)

            # Verify sparse decode attention over slots spanning sink + quantized + recent window
            q = torch.randn((1, hq, 1, d), dtype=torch.bfloat16)
            # Pick 64 slots covering sink, early quantized, boundary quantized, and recent window + padding
            slot_list = [0, 1, 2, 3]
            if ref_st.num_quantized > 0:
                slot_list.extend(list(range(s, min(s + ref_st.num_quantized, s + 24))))
                slot_list.extend(list(range(max(s, s + ref_st.num_quantized - 8), s + ref_st.num_quantized)))
            slot_list.extend(list(range(max(s, cur_total - 20), cur_total)))
            # Deduplicate while preserving order, pad to 64 with -1
            uniq = list(dict.fromkeys(slot_list))[:64]
            uniq += [-1] * (64 - len(uniq))
            slots = torch.tensor(uniq, dtype=torch.long).view(1, 1, 64)

            out_stat = triton_kivi_static_sparse_attention(q, stat_layer, slots, scaling=scaling)
            out_ref = sparse_attention_from_kivi_slots(q, ref_kivi, 3, slots, scaling=scaling)
            max_diff = float((out_stat.float() - out_ref.float()).abs().max().item())
            assert max_diff <= 2e-2, f"mode={mode} step={step} max_diff={max_diff}"

    # After 140 steps from 189 -> total=329 -> rem=325 -> (325-128)//64 = 3 groups flushed!
    assert int(stat_layer.quant_len_buf.item()) == 3 * g


@pytest.mark.parametrize("mode,min_ratio", [("kivi_k8v4", 2.0), ("kivi_k4v4", 2.8)])
def test_hybrid_kivi_static_cache_vram_and_inplace_rollback(mode: str, min_ratio: float) -> None:
    """Verify HybridKiviStaticCache compression ratio, pointer stability, and rollback."""
    cfg = _make_mock_hybrid_config(num_layers=8)
    max_cache_len = 4096 + 128
    cache = make_hybrid_kivi_static_cache_for_mode(
        mode, model_config=cfg, max_cache_len=max_cache_len
    )
    assert isinstance(cache, HybridKiviStaticCache)
    assert cache.is_static_kivi is True
    assert cache.full_attention_layers == (3, 7)
    assert cache.linear_attention_layers == (0, 1, 2, 4, 5, 6)

    # Prefill full-attention layers
    k_pre = torch.randn((1, 4, 256, 256), dtype=torch.bfloat16)
    v_pre = torch.randn((1, 4, 256, 256), dtype=torch.bfloat16)
    for lid in cache.full_attention_layers:
        cache.update(k_pre, v_pre, lid)

    # Check VRAM compression vs BF16 StaticCache
    ratio = cache.compression_ratio()
    assert ratio >= min_ratio, f"{mode}: expected compression >= {min_ratio}x, got {ratio}x"
    assert cache.get_mask_sizes(torch.tensor([256]), layer_idx=3) == (max_cache_len, 0)

    # Capture GPU/CPU tensor addresses before warmup + rollback
    l3 = cache.get_kivi_layer(3)
    ptrs_before = (
        l3.kq_p.data_ptr(),
        l3.vq_p.data_ptr(),
        l3.res_k.data_ptr(),
        l3.total_len_buf.data_ptr(),
        l3.quant_len_buf.data_ptr(),
    )
    snap = cache.snapshot_kivi_states()

    # Simulate 5 warmup decode steps crossing a quantization boundary
    for _ in range(5):
        cache.update(
            torch.randn((1, 4, 1, 256), dtype=torch.bfloat16),
            torch.randn((1, 4, 1, 256), dtype=torch.bfloat16),
            3,
        )
    assert l3.get_seq_length() == 261

    # Restore in-place and confirm zero reallocation (identical data_ptr)
    restored = cache.restore_kivi_states_inplace(snap)
    assert restored == 2
    assert l3.get_seq_length() == 256
    ptrs_after = (
        l3.kq_p.data_ptr(),
        l3.vq_p.data_ptr(),
        l3.res_k.data_ptr(),
        l3.total_len_buf.data_ptr(),
        l3.quant_len_buf.data_ptr(),
    )
    assert ptrs_before == ptrs_after
    assert compute_ring_capacity(128, 64) == 192
