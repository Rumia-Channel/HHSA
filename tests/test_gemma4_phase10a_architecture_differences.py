from __future__ import annotations

import pytest


def test_e2b_architecture_contract_is_not_12b_unified():
    transformers = pytest.importorskip("transformers")
    Gemma4Config = transformers.Gemma4Config
    Gemma4TextConfig = transformers.Gemma4TextConfig
    # Pinned official E2B QAT revision uses gemma4 + per-layer `attention_k_eq_v=false`.
    full_attention_ids = [4, 9, 14, 19, 24, 29, 34]
    text = Gemma4TextConfig(
        num_hidden_layers=35,
        num_attention_heads=8,
        num_key_value_heads=1,
        global_head_dim=512,
        num_global_key_value_heads=1,
        attention_k_eq_v=False,
        num_kv_shared_layers=20,
        max_position_embeddings=131072,
        sliding_window=512,
        layer_types=["full_attention" if i in full_attention_ids else "sliding_attention" for i in range(35)],
    )
    assert text.model_type == "gemma4_text"
    assert text.num_hidden_layers == 35
    assert text.num_attention_heads == 8
    assert text.attention_k_eq_v is False
    assert text.num_kv_shared_layers == 20
    assert text.max_position_embeddings == 131072
    full_attention = [i for i, t in enumerate(text.layer_types) if t == "full_attention"]
    assert full_attention == [4, 9, 14, 19, 24, 29, 34]
    per_full = [text.per_layer_config[i] for i in full_attention]
    assert all(p.head_dim == 512 for p in per_full)
    assert all(p.num_key_value_heads == 1 for p in per_full)
    _ = Gemma4Config(text_config=text.to_dict(), vision_config=None, audio_config=None)


def test_12b_unified_architecture_contract_differs_from_e2b():
    transformers = pytest.importorskip("transformers")
    Gemma4UnifiedConfig = transformers.Gemma4UnifiedConfig
    Gemma4UnifiedTextConfig = transformers.Gemma4UnifiedTextConfig
    full_attention_ids = [5, 11, 17, 23, 29, 35, 41, 47]
    text = Gemma4UnifiedTextConfig.from_dict(
        {
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 1,
            "global_head_dim": 512,
            "head_dim": 256,
            "attention_k_eq_v": True,
            "num_kv_shared_layers": 0,
            "max_position_embeddings": 262144,
            "sliding_window": 1024,
            "layer_types": ["full_attention" if i in full_attention_ids else "sliding_attention" for i in range(48)],
        }
    )
    # Pinned official 12B has num_global_key_value_heads=1 in `__post_init__`
    # per-layer full attention; do not invent an unsupported constructor field.
    assert text.model_type == "gemma4_unified_text"
    assert text.num_hidden_layers == 48
    assert text.num_attention_heads == 16
    assert text.attention_k_eq_v is True
    assert text.num_kv_shared_layers == 0
    assert text.max_position_embeddings == 262144
    full_attention = [i for i, t in enumerate(text.layer_types) if t == "full_attention"]
    assert full_attention == [5, 11, 17, 23, 29, 35, 41, 47]
    per_full = [text.per_layer_config[i] for i in full_attention]
    assert all(p.head_dim == 512 for p in per_full)
    assert all(p.num_key_value_heads == 1 for p in per_full)
    root = Gemma4UnifiedConfig(text_config=text.to_dict(), vision_config=None, audio_config=None)
    assert root.model_type == "gemma4_unified"


def test_d512_proportional_rope_and_shared_projection_references():
    pytest.importorskip("torch")
    from hhsa.kernels.triton_d512_kivi_shared_kv import (
        KiviSharedProjectionKVCache,
        KiviSharedKVConfig,
        apply_proportional_rope,
        compute_proportional_rope_inv_freq,
        d512_kivi_shared_kv_sparse_decode,
    )
    assert KiviSharedProjectionKVCache
    assert KiviSharedKVConfig(head_dim=512, h_kv=1).head_dim == 512
    assert compute_proportional_rope_inv_freq(512, partial_rotary_factor=0.25).shape[-1] == 256
    assert apply_proportional_rope
    assert d512_kivi_shared_kv_sparse_decode
    # `k_norm`+Proportional RoPE produces K; `v_norm` (with_scale=False, no RoPE)
    # produces V; raw shared p=k_proj(x); scaling=1.0. Native Gemma4Unified test
    # checks p; KIVI D512 numerical checks are separate from BF16 matching.

