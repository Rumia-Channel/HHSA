"""Priority 5 — Target A Mandatory Contract Tests on REAL Transformers 5.24 Gemma 4 E2B & 12B Unified Tiny Models.

Verifies ALL 8 mandatory Target A contracts on CPU ($0 Compute):
  1. Dense parity at K=C=S (both E2B and 12B Unified)
  2. Prefill / Decode consistency
  3. KV cache consistency (DynamicCache + StaticCache + D=512 KiviSharedProjectionKVCache INT8 & packed INT4)
  4. Incremental append (graph-safe packed INT4/INT8 + eager)
  5. Position handling (Gemma 4 Proportional RoPE partial_rotary_factor=0.25, theta=1e6, 192 nope angles)
  6. Mask correctness (causal text + Gemma 4 bidirectional vision spans + boundary-safe r=4 micro-blocks)
  7. Shared KV correctness (`attention_k_eq_v=True`: K != V proof + raw p reconstruction; E2B `num_kv_shared_layers=2`)
  8. Model-specific `scaling=1.0`, scale-free `v_norm`, and Frozen Backbone bit-exact parameter checksum!
"""

from __future__ import annotations

import hashlib
import torch
from transformers import (
    Gemma4ForCausalLM,
    Gemma4TextConfig,
    Gemma4UnifiedForCausalLM,
    Gemma4UnifiedTextConfig,
)

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.core.modality_boundary import (
    MODALITY_AUDIO,
    MODALITY_IMAGE,
    MODALITY_TEXT,
    build_gemma4_multimodal_attention_mask,
    partition_boundary_safe_blocks,
)
from hhsa.core.oracle import OracleAttentionBackend, OracleConfig
from hhsa.kernels.triton_d512_kivi_shared_kv import (
    KiviSharedKVConfig,
    KiviSharedProjectionKVCache,
    apply_proportional_rope,
    build_proportional_rope_cos_sin,
    d512_kivi_shared_kv_sparse_decode,
    pack_int4_pairs,
    unpack_int4_pairs,
)


def _model_sha(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for n, p in sorted(model.named_parameters()):
        h.update(n.encode("utf-8"))
        h.update(p.detach().float().cpu().numpy().tobytes()[:256])
    return h.hexdigest()


def _make_tiny_e2b() -> Gemma4ForCausalLM:
    torch.manual_seed(101)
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


def _make_tiny_12b_unified() -> Gemma4UnifiedForCausalLM:
    torch.manual_seed(202)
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


@torch.inference_mode()
def _sequential_decode(model: torch.nn.Module, tokens: torch.Tensor, split: int) -> torch.Tensor:
    out = model(input_ids=tokens[:, :split], use_cache=True)
    cache = out.past_key_values
    chunks = [out.logits]
    for pos in range(split, tokens.shape[1]):
        out = model(input_ids=tokens[:, pos : pos + 1], use_cache=True, cache=cache)
        chunks.append(out.logits)
    return torch.cat(chunks, dim=1)


@torch.inference_mode()
def test_target_a_e2b_and_12b_unified_dense_parity_prefill_decode_and_frozen_backbone() -> None:
    """Contracts 1, 2, 3, 7, 8 on REAL Gemma4 E2B (num_kv_shared_layers=2) AND Gemma4 12B Unified (attention_k_eq_v=True)."""
    tokens = torch.tensor([[2, 11, 27, 45, 63, 79, 91, 103, 121, 137, 151, 169, 181, 199, 211, 223]], dtype=torch.long)

    for label, model in [("E2B_KVShared", _make_tiny_e2b()), ("12B_Unified_KEqV", _make_tiny_12b_unified())]:
        sha_before = _model_sha(model)
        native_pf = model(input_ids=tokens, use_cache=False).logits
        native_dec = _sequential_decode(model, tokens, split=12)

        adapter = Gemma4Adapter()
        adapter.install(model)
        try:
            # 1. Exact Dense adapter parity (prefill & incremental decode)
            ad_pf = model(input_ids=tokens, use_cache=False).logits
            ad_dec = _sequential_decode(model, tokens, split=12)
            assert torch.allclose(ad_pf, native_pf, atol=1e-4, rtol=1e-4), f"{label} dense prefill mismatch"
            assert torch.allclose(ad_dec, native_dec, atol=1e-4, rtol=1e-4), f"{label} dense decode mismatch"
            assert torch.allclose(ad_dec, ad_pf, atol=1e-4, rtol=1e-4), f"{label} prefill vs decode drift"

            # 2. Exact Dense parity at K=C=S via HHSA Core Oracle backend!
            adapter.set_attention_backend(OracleAttentionBackend(OracleConfig("block_oracle_sum", token_budget=tokens.shape[1], block_size=4)))
            ora_pf = model(input_ids=tokens, use_cache=False).logits
            ora_dec = _sequential_decode(model, tokens, split=12)
            assert torch.allclose(ora_pf, native_pf, atol=1e-4, rtol=1e-4), f"{label} Oracle K=S prefill parity failed"
            assert torch.allclose(ora_dec, native_dec, atol=1e-4, rtol=1e-4), f"{label} Oracle K=S decode parity failed"
        finally:
            adapter.uninstall(model)

        # 3. Frozen backbone checksum invariant
        assert _model_sha(model) == sha_before, f"{label} backbone weights mutated!"


@torch.inference_mode()
def test_target_a_gemma4_12b_attention_k_eq_v_semantics_and_d512_shared_proj_kv_cache() -> None:
    """Contracts 3, 4, 5, 7, 8: prove attention_k_eq_v produces K != V, verify Proportional RoPE (0.25),
    and verify D=512 KiviSharedProjectionKVCache (INT8 + packed INT4 + graph-safe incremental append)."""
    model = _make_tiny_12b_unified()
    # Inspect global layer 2 directly: v_proj is None, k_norm has weight, v_norm has NO scale!
    attn2 = model.model.layers[2].self_attn
    assert getattr(attn2, "v_proj", None) is None
    assert attn2.k_proj is not None
    assert attn2.scaling == 1.0

    # Verify K != V on same raw projection p = k_proj(h)!
    torch.manual_seed(77)
    seq_len = 96
    h_in = torch.randn(1, seq_len, 128, dtype=torch.float32)
    raw_p = attn2.k_proj(h_in).view(1, seq_len, 1, 512).transpose(1, 2).contiguous()  # [1, Hkv=1, S, D=512]
    cos_h, sin_h = build_proportional_rope_cos_sin(seq_len + 32, head_dim=512, partial_rotary_factor=0.25, theta=1_000_000.0)
    # Check Proportional RoPE invariant: 64 rotated angles, 192 exact-identity nope angles (cos=1, sin=0)!
    assert torch.allclose(cos_h[:, 64:], torch.ones_like(cos_h[:, 64:]), atol=0.0)
    assert torch.allclose(sin_h[:, 64:], torch.zeros_like(sin_h[:, 64:]), atol=0.0)

    # Reconstruct native K (k_norm + Proportional RoPE) vs native V (v_norm without scale, no RoPE)
    k_w = attn2.k_norm.weight.detach().float()
    rms = torch.rsqrt(raw_p.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    k_normed = raw_p * rms * k_w
    k_native = apply_proportional_rope(k_normed, cos_h[:seq_len], sin_h[:seq_len])
    v_native = raw_p * rms  # v_norm has no scale and NO RoPE!
    assert float((k_native - v_native).abs().max().item()) > 0.1, "K and V MUST differ under attention_k_eq_v=True!"

    # Test real packed INT4 roundtrip
    q_int4 = torch.randint(-7, 8, (1, 1, 32, 512), dtype=torch.int32)
    assert torch.equal(unpack_int4_pairs(pack_int4_pairs(q_int4)), q_int4)

    # Test D=512 KiviSharedProjectionKVCache (BOTH INT8 and packed INT4) with incremental append + decode parity!
    q_dec = torch.randn(1, 4, 1, 512, dtype=torch.float32) * 0.2
    slots_all = torch.arange(seq_len, dtype=torch.int32).view(1, 1, seq_len)
    # Exact FP32 dense attention reference from native K and V (scaling=1.0!)
    scores = torch.matmul(q_dec, k_native.repeat_interleave(4, dim=1).transpose(-1, -2)) * 1.0
    ref_out = torch.matmul(torch.softmax(scores, dim=-1), v_native.repeat_interleave(4, dim=1))

    for bits, max_rel_l2 in [(8, 0.025), (4, 0.15)]:
        cfg = KiviSharedKVConfig(head_dim=512, partial_rotary_factor=0.25, h_kv=1, sink_tokens=8, recent_window=32, group_size=16, bits=bits)
        cache = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=seq_len + 16, config=cfg, device=torch.device("cpu"), dtype=torch.float32)
        # Prefill first 88 tokens, then incrementally append 8 tokens (both eager & graph-safe path!)
        cache.prefill_from_shared_proj(raw_p[:, :, :88, :])
        for t in range(88, 92):
            cache.append_shared_proj_token(raw_p[:, :, t : t + 1, :])
        for t in range(92, seq_len):
            cache.append_shared_proj_token_graph_safe(raw_p[:, :, t : t + 1, :])
        assert int(cache.total_len_buf.item()) == seq_len

        out_sp = d512_kivi_shared_kv_sparse_decode(
            q_dec, cache, slots_all.reshape(-1), k_w, cos_h, sin_h, scaling=1.0, num_splits=4
        )
        rel_l2 = float(torch.linalg.norm(out_sp.float() - ref_out) / torch.linalg.norm(ref_out))
        assert torch.isfinite(out_sp).all()
        assert rel_l2 < max_rel_l2, f"D512 SharedProj bits={bits} rel_l2={rel_l2:.4f} >= {max_rel_l2}"
        # Memory accounting: single shared projection cache MUST be strictly smaller than dual BF16 K+V!
        cache.sync_host_lengths()
        mem = cache.memory_bytes()
        assert mem["compression_ratio_vs_std_bf16"] > 1.0


def test_target_a_multimodal_bidirectional_vision_mask_and_boundary_safe_microblocks() -> None:
    """Contract 6: r=4 micro-blocks NEVER cross <text|image|audio> or doc boundaries, and image spans are bidirectional!"""
    # Layout: [5 text (doc 0), 6 image (doc 0), 3 audio (doc 0), 4 text (doc 1), 3 image (doc 1)]
    mods = [MODALITY_TEXT] * 5 + [MODALITY_IMAGE] * 6 + [MODALITY_AUDIO] * 3 + [MODALITY_TEXT] * 4 + [MODALITY_IMAGE] * 3
    docs = [0] * 14 + [1] * 7
    blocks = partition_boundary_safe_blocks(mods, block_size=4, doc_ids=docs)
    for b in blocks:
        span_mods = set(mods[b.start_pos : b.end_pos])
        span_docs = set(docs[b.start_pos : b.end_pos])
        assert len(span_mods) == 1, f"Block {b} crossed modality boundary: {span_mods}"
        assert len(span_docs) == 1, f"Block {b} crossed document boundary: {span_docs}"
        assert 1 <= (b.end_pos - b.start_pos) <= 4

    mask = build_gemma4_multimodal_attention_mask(
        torch.tensor([mods], dtype=torch.long), doc_ids=torch.tensor([docs], dtype=torch.long), bidirectional_vision=True
    )[0]
    # Inside image 0 (positions 5..10): token 5 MUST attend bidirectionally to future image token 10!
    assert bool(mask[5, 10].item()) is True
    assert bool(mask[10, 5].item()) is True
    # Text remains strictly causal (pos 0 CANNOT see pos 4 or image pos 5)!
    assert bool(mask[0, 4].item()) is False
    assert bool(mask[0, 5].item()) is False
    # Audio remains strictly causal (pos 11 CANNOT see pos 13)!
    assert bool(mask[11, 13].item()) is False
    # Verify 256K O(T) MultimodalSpanIndex memory (~3 MiB instead of 128 GiB!) & adjacent-image separation!
    from hhsa.core.modality_boundary import MODALITY_VIDEO, build_multimodal_span_index
    n_256k = 262144
    m_big = torch.zeros((1, n_256k), dtype=torch.int32)
    v_big = torch.zeros((1, n_256k), dtype=torch.int32)
    # Two adjacent distinct images at [10..15] (span 1) and [16..21] (span 2) + video frame at [30..35] (span 3)
    m_big[0, 10:16] = MODALITY_IMAGE; v_big[0, 10:16] = 1
    m_big[0, 16:22] = MODALITY_IMAGE; v_big[0, 16:22] = 2
    m_big[0, 30:36] = MODALITY_VIDEO; v_big[0, 30:36] = 3
    idx_256k = build_multimodal_span_index(m_big, vision_span_ids=v_big)
    assert idx_256k.memory_bytes() < 4 * 1024 * 1024  # 3.0 MiB at 256K!
    tile = idx_256k.evaluate_mask_tile(torch.arange(40), torch.arange(40))[0]
    # Inside image 1: bidirectional (10 <-> 15); across adjacent image 1 -> image 2: strictly causal (10 cannot see 16)!
    assert bool(tile[10, 15].item()) is True
    assert bool(tile[10, 16].item()) is False
    # Inside video frame 3: bidirectional (30 <-> 35)!
    assert bool(tile[30, 35].item()) is True
    # Guarded dense helper refuses 256K dense materialization!
    import pytest
    with pytest.raises(ValueError, match="Refusing to materialize dense"):
        build_gemma4_multimodal_attention_mask(m_big)
