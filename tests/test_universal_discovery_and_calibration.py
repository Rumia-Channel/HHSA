"""Tests for Priority 2 (Universal Architecture Discovery & Capability Matrix),
Priority 3 (Model-Agnostic UniversalCalibrator + Metamorphic Tests), and
Priority 4/8 (Universal Shape-Aware Attention Dispatch across D=64/128/256/512 + MQA/GQA/MHA).
"""

from __future__ import annotations

import pytest
import torch
from torch import nn
from transformers import (
    Gemma4ForCausalLM,
    Gemma4TextConfig,
    Gemma4UnifiedForCausalLM,
    Gemma4UnifiedTextConfig,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.universal_calibrator import LayerCalibrationEvidence, calibrate_universal_policy
from hhsa.kernels.universal_attention_dispatch import select_universal_attention_route


def _tiny_gemma4_e2b() -> Gemma4ForCausalLM:
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        global_head_dim=512,
        num_global_key_value_heads=1,
        sliding_window=32,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=False,
        num_kv_shared_layers=2,
        hidden_size_per_layer_input=32,
        max_position_embeddings=131072,
    )
    return Gemma4ForCausalLM(cfg).eval()


def _tiny_gemma4_12b_unified() -> Gemma4UnifiedForCausalLM:
    cfg = Gemma4UnifiedTextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        global_head_dim=512,
        num_global_key_value_heads=1,
        sliding_window=32,
        layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        use_bidirectional_attention="vision",
        max_position_embeddings=262144,
    )
    return Gemma4UnifiedForCausalLM(cfg).eval()


def _tiny_gemma4_26b_moe() -> Gemma4ForCausalLM:
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        global_head_dim=512,
        num_global_key_value_heads=2,
        sliding_window=32,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "full_attention", "full_attention"],
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=128,
        max_position_embeddings=262144,
    )
    return Gemma4ForCausalLM(cfg).eval()


def test_universal_discovery_across_four_real_hf_architectures_and_unknown_rejection() -> None:
    """Discover real Qwen3, Gemma 4 E2B, Gemma 4 12B Unified, and Gemma 4 26B MoE without guessing unknown models."""
    # 1. Pure Transformer (Qwen3)
    qwen = Qwen3ForCausalLM(Qwen3Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16)).eval()
    pq = discover_architecture(qwen)
    assert pq.full_attention_layers == (0, 1, 2, 3)
    assert pq.unique_full_attn_head_dims == (16,)
    assert pq.is_moe is False
    assert pq.attention_k_eq_v is False
    assert pq.capabilities.dense_adapter_parity == "supported"

    # 2. Gemma 4 E2B geometry (D=512, MQA Hkv=1, num_kv_shared_layers=2, k_eq_v=False)
    e2b = _tiny_gemma4_e2b()
    pe = discover_architecture(e2b)
    assert pe.full_attention_layers == (1, 3, 5)
    assert pe.sliding_window_layers == (0, 2, 4)
    assert pe.has_heterogeneous_head_dims is True
    assert pe.unique_full_attn_head_dims == (512,)
    assert pe.unique_full_attn_kv_heads == (1,)
    assert pe.attention_k_eq_v is False
    assert pe.num_native_kv_shared_layers == 2
    assert pe.capabilities.d512_sparse_kernel == "experimental"
    assert pe.capabilities.real_low_bit_qat_runtime == "unsupported"

    # 3. Gemma 4 12B Unified geometry (D=512, MQA Hkv=1, k_eq_v=True, scaling=1.0, vision bidir, 256K)
    u12 = _tiny_gemma4_12b_unified()
    pu = discover_architecture(u12)
    assert pu.full_attention_layers == (2, 5)
    assert pu.unique_full_attn_head_dims == (512,)
    assert pu.unique_full_attn_kv_heads == (1,)
    assert pu.attention_k_eq_v is True
    assert pu.bidirectional_attention_mode == "vision"
    assert pu.max_position_embeddings == 262144
    assert pu.capabilities.shared_projection_kv_cache == "experimental"
    assert pu.capabilities.context_256k_ready == "experimental"
    # Verify actual live layer inspection detected k_norm, v_norm (no scale!), scaling=1.0
    g_layer = next(lg for lg in pu.layers if lg.layer_idx == 2)
    assert g_layer.k_eq_v_shared_proj is True
    assert g_layer.has_k_norm is True
    assert g_layer.has_v_norm is True
    assert g_layer.v_norm_has_scale is False
    assert g_layer.attention_scaling == 1.0

    # 4. Gemma 4 26B A4B MoE geometry (D=512, GQA Hkv=2, k_eq_v=True, MoE experts=8 top-2)
    m26 = _tiny_gemma4_26b_moe()
    pm = discover_architecture(m26)
    assert pm.is_moe is True
    assert pm.num_experts == 8
    assert pm.top_k_experts == 2
    assert len(pm.moe_layers) == 6
    assert pm.unique_full_attn_kv_heads == (2,)
    assert pm.capabilities.moe_router_preservation == "experimental"

    # 5. Unknown architecture MUST be conservatively flagged unsupported (never guessed!)
    class _UnknownDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"model_type": "alien_transformer_v9", "hidden_size": 64, "vocab_size": 100})()
            self.layers = nn.ModuleList([nn.Identity(), nn.Identity()])
        def forward(self, x, past_key_values=None):
            return x
    pa = discover_architecture(_UnknownDecoder())
    assert pa.capabilities.dense_adapter_parity == "unsupported"
    assert pa.capabilities.block_sparse_attention == "unsupported"
    assert len(pa.inspection_warnings) >= 1


def test_metamorphic_model_agnostic_calibration_zero_hardcoded_layers() -> None:
    """Metamorphic invariance: permuting layer indices, layer counts (5 vs 8 vs 12), and sensitivity/stability
    distributions must yield correspondingly transformed policies with ZERO hardcoded L3/L11/L31 logic!"""
    # Architecture A: 5 Global layers like Gemma 4 26B [5, 11, 17, 23, 29] -> must choose INDEPENDENT selection!
    ev_26b = [
        LayerCalibrationEvidence(5,  gradient_weight=0.4, output_error_by_k={16384: 0.08, 32768: 0.04}, cliff_margin_drop=0.05, temporal_stability_rate=0.72),
        LayerCalibrationEvidence(11, gradient_weight=0.3, output_error_by_k={16384: 0.05, 32768: 0.04}, cliff_margin_drop=0.01, temporal_stability_rate=0.15),
        LayerCalibrationEvidence(17, gradient_weight=0.9, output_error_by_k={16384: 0.14, 32768: 0.03}, cliff_margin_drop=0.45, temporal_stability_rate=0.10, sharp_needle_value_sensitivity=0.9),
        LayerCalibrationEvidence(23, gradient_weight=0.2, output_error_by_k={16384: 0.04, 32768: 0.03}, cliff_margin_drop=0.02, temporal_stability_rate=0.20),
        LayerCalibrationEvidence(29, gradient_weight=0.8, output_error_by_k={16384: 0.11, 32768: 0.03}, cliff_margin_drop=0.10, temporal_stability_rate=0.25),
    ]
    pol_26b = calibrate_universal_policy(
        ev_26b, total_k_budget=114688, candidate_k_grid=[16384, 32768], attention_k_eq_v=True
    )
    assert pol_26b.follower_to_leader == {}  # 5 global layers -> strictly independent!
    assert pol_26b.k_per_layer[17] == 32768 and pol_26b.k_per_layer[29] == 32768
    assert pol_26b.temporal_reuse_eligible_layers == (5,)  # auto-discovered L5 (NOT L3!)
    assert pol_26b.kv_precision_by_layer[17] == "shared_proj_int8"
    assert pol_26b.kv_precision_by_layer[23] == "shared_proj_int4"

    # Metamorphic check: relabel layer IDs arbitrarily (+100, reversed order) -> exact isomorphic transformation!
    remap = {5: 109, 11: 101, 17: 142, 23: 118, 29: 105}
    ev_perm = [
        LayerCalibrationEvidence(
            remap[e.layer_idx], e.gradient_weight, e.output_error_by_k, e.cliff_margin_drop, e.temporal_stability_rate, e.sharp_needle_value_sensitivity
        )
        for e in ev_26b
    ]
    pol_perm = calibrate_universal_policy(
        ev_perm, total_k_budget=114688, candidate_k_grid=[16384, 32768], attention_k_eq_v=True
    )
    for orig_l, new_l in remap.items():
        assert pol_perm.k_per_layer[new_l] == pol_26b.k_per_layer[orig_l]
        assert (new_l in pol_perm.temporal_reuse_eligible_layers) == (orig_l in pol_26b.temporal_reuse_eligible_layers)
        assert (new_l in pol_perm.protected_layers) == (orig_l in pol_26b.protected_layers)

    # Architecture B: 8 Global layers with high cross-layer Jaccard -> auto-discovers Leader/Follower sharing!
    ev_8l = [
        LayerCalibrationEvidence(l, gradient_weight=0.5, output_error_by_k={8192: 0.08, 16384: 0.04}, temporal_stability_rate=(0.75 if l == 41 else 0.10))
        for l in [5, 11, 17, 23, 29, 35, 41, 47]
    ]
    jacc = {(5, 11): 0.85, (17, 23): 0.82, (29, 35): 0.40}
    pol_8l = calibrate_universal_policy(
        ev_8l, total_k_budget=81920, candidate_k_grid=[8192, 16384], cross_layer_jaccard=jacc, attention_k_eq_v=False
    )
    assert pol_8l.follower_to_leader.get(23) == 17  # high Jaccard shared automatically!
    assert 35 not in pol_8l.follower_to_leader     # low Jaccard kept independent!
    # Verify EVERY precision string emitted by calibrate_universal_policy (incl. kivi_k8v8!) is accepted by dispatcher!
    for l_id, prec in pol_8l.kv_precision_by_layer.items():
        dec = select_universal_attention_route(head_dim=256, num_q_heads=16, num_kv_heads=4, kv_mode=prec, attention_k_eq_v=False, use_cuda=True)
        assert dec.kv_mode == prec
    for l_id, prec in pol_26b.kv_precision_by_layer.items():
        dec = select_universal_attention_route(head_dim=512, num_q_heads=16, num_kv_heads=2, kv_mode=prec, attention_k_eq_v=True, use_cuda=True)
        assert dec.route == "d512_shared_proj_kivi"


def test_universal_attention_dispatch_covers_d64_d128_d256_d512_mqa_gqa_mha_and_shared_proj() -> None:
    """Shape-aware kernel routing must cleanly handle every Target A/B and legacy shape without D=256 hardcoding."""
    # Gemma 4 12B Shared-Projection D=512 MQA (H_kv=1, H_q=16)
    r_12b = select_universal_attention_route(head_dim=512, num_q_heads=16, num_kv_heads=1, kv_mode="shared_proj_int4", attention_k_eq_v=True, use_cuda=True)
    assert r_12b.route == "d512_shared_proj_kivi" and r_12b.grouping == "MQA"

    # Gemma 4 26B Shared-Projection D=512 GQA-8 (H_kv=2, H_q=16)
    r_26b = select_universal_attention_route(head_dim=512, num_q_heads=16, num_kv_heads=2, kv_mode="shared_proj_int8", attention_k_eq_v=True, use_cuda=True)
    assert r_26b.route == "d512_shared_proj_kivi" and r_26b.grouping == "GQA-8"

    # Gemma 4 E2B Dual KIVI D=512 MQA (attention_k_eq_v=False) -> MUST NOT route to D=256 opt_v2!
    r_e2b = select_universal_attention_route(head_dim=512, num_q_heads=8, num_kv_heads=1, kv_mode="kivi_k8v4", attention_k_eq_v=False, use_cuda=True)
    assert r_e2b.route == "general_triton_kivi_ref" and r_e2b.grouping == "MQA"

    # Qwen3.5-9B D=256 GQA-4 -> opt_v2 or r25_gqa4
    r_q9 = select_universal_attention_route(head_dim=256, num_q_heads=16, num_kv_heads=4, kv_mode="kivi_k8v4", use_cuda=True, prefer_opt_d256="r25_gqa4_d128")
    assert r_q9.route == "d256_r25_gqa4_k8v4"

    # D=64 MHA & D=128 GQA-2 -> general routes
    r_64 = select_universal_attention_route(head_dim=64, num_q_heads=8, num_kv_heads=8, kv_mode="kivi_k8v4", use_cuda=True)
    assert r_64.route == "general_triton_kivi_ref" and r_64.grouping == "MHA"
    r_128 = select_universal_attention_route(head_dim=128, num_q_heads=16, num_kv_heads=8, kv_mode="bf16", use_cuda=True)
    assert r_128.route == "general_bf16_sparse_splitk" and r_128.grouping == "GQA-2"
