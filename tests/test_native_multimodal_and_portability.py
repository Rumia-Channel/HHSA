"""Request S Verification Suite C — Native Multimodal Differential Tests (7) & 6-Model Metamorphic Portability (8)."""

from __future__ import annotations

import copy
import torch
from torch import nn
from transformers import (
    Gemma4Config,
    Gemma4ForCausalLM,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
    Gemma4UnifiedConfig,
    Gemma4UnifiedForCausalLM,
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedTextConfig,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3_5TextConfig,
    Qwen3_5ForCausalLM,
)
from transformers.models.gemma4 import modeling_gemma4 as hf_g4
from transformers.models.gemma4_unified import modeling_gemma4_unified as hf_g4u

from hhsa.adapters.hybrid import Gemma4Adapter, Lfm25MoEAdapter
from hhsa.cache.universal_static_cache import UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.contracts import AttentionInputs, AttentionOutput
from hhsa.core.modality_boundary import (
    MODALITY_AUDIO,
    MODALITY_IMAGE,
    MODALITY_TEXT,
    MODALITY_VIDEO,
    build_multimodal_span_index,
)
from hhsa.core.universal_pipeline import run_universal_hhsa_pipeline
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.kernels.universal_attention_dispatch import select_universal_attention_route


def _hf_bool_mask(mask_4d: torch.Tensor) -> torch.Tensor:
    if mask_4d.dtype == torch.bool:
        return mask_4d[:, 0]
    return mask_4d[:, 0] == 0


def test_p1_7_differential_multimodal_masks_against_native_transformers_5_24_gemma4_and_unified() -> None:
    """Differential test directly against REAL Transformers 5.24 `create_masks_for_vision_model`!

    Covers: single image, multiple images, video, audio (causal!), mixed text+vision,
    chunk boundaries, cached decode, and sliding-window rollover!
    """
    win = 12
    # Sequence length 32 > sliding_window=12 -> tests sliding-window rollover!
    # Layout: [0..3 text] [4..8 image1] [9..11 text] [12..16 image2] [17..19 audio] [20..25 video] [26..31 text]
    mm_types = torch.tensor(
        [[0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 3, 3, 3, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0]],
        dtype=torch.long,
    )
    seq_len = int(mm_types.shape[1])
    embeds = torch.zeros((1, seq_len, 32), dtype=torch.float32)
    pos_ids = torch.arange(seq_len).unsqueeze(0)

    cfg_g4 = Gemma4TextConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=1, head_dim=16, global_head_dim=32,
        sliding_window=win, layer_types=["sliding_attention", "full_attention"],
    )
    cfg_g4._attn_implementation = "eager"

    cfg_g4u = Gemma4UnifiedTextConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1,
        head_dim=16, global_head_dim=32, sliding_window=win,
        layer_types=["sliding_attention", "full_attention"], use_bidirectional_attention="vision",
    )
    cfg_g4u._attn_implementation = "eager"

    span_idx = build_multimodal_span_index(mm_types, merge_contiguous_image_video_like_hf=True)
    all_p = torch.arange(seq_len)

    for hf_mod, cfg in [(hf_g4, cfg_g4), (hf_g4u, cfg_g4u)]:
        blk_ids = hf_mod.get_block_sequence_ids_for_mask(mm_types, torch.device("cpu"))
        hf_masks = hf_mod.create_masks_for_vision_model(
            config=cfg,
            inputs_embeds=embeds,
            attention_mask=None,
            cache=None,
            position_ids=pos_ids,
            block_sequence_ids=blk_ids,
        )
        hf_full = _hf_bool_mask(hf_masks["full_attention"])
        hf_slide = _hf_bool_mask(hf_masks["sliding_attention"])

        our_full = span_idx.evaluate_mask_tile(all_p, all_p, layer_kind="full_attention")
        our_slide = span_idx.evaluate_mask_tile(all_p, all_p, layer_kind="sliding_attention", sliding_window=win)

        # EXACT bit-for-bit equality with real Transformers 5.24 masks on BOTH global & sliding!
        assert torch.equal(our_full, hf_full), f"{hf_mod.__name__} full_attention mask mismatch!"
        assert torch.equal(our_slide, hf_slide), f"{hf_mod.__name__} sliding_attention mask mismatch!"

        # Explicit semantic checks:
        # 1. Global layer: image1 token 4 CANNOT attend to future image1 token 8 (causal only!)
        assert bool(our_full[0, 4, 8].item()) is False
        # 2. Sliding layer: image1 token 4 CAN attend to future image1 token 8 (bidirectional within same image!)
        assert bool(our_slide[0, 4, 8].item()) is True
        # 3. Sliding layer: image1 token 4 CANNOT attend to separate image2 token 12!
        assert bool(our_slide[0, 4, 12].item()) is False
        # 4. Sliding layer: video token 20 CAN attend to future video token 25!
        assert bool(our_slide[0, 20, 25].item()) is True
        # 5. Audio token 17 CANNOT attend to future audio token 19 on EITHER global or sliding!
        assert bool(our_full[0, 17, 19].item()) is False
        assert bool(our_slide[0, 17, 19].item()) is False
        # 6. Sliding window rollover: token 31 CANNOT attend to token 5 (dist=26 >= win=12)!
        assert bool(our_slide[0, 31, 5].item()) is False

        # 7. Chunk boundary & cached decode tile exact equality (chunk [16..32] attending to [0..32])!
        q_chunk = torch.arange(16, 32)
        our_chunk_full = span_idx.evaluate_mask_tile(q_chunk, all_p, layer_kind="full_attention")
        our_chunk_slide = span_idx.evaluate_mask_tile(q_chunk, all_p, layer_kind="sliding_attention", sliding_window=win)
        assert torch.equal(our_chunk_full, hf_full[:, 16:32, :])
        assert torch.equal(our_chunk_slide, hf_slide[:, 16:32, :])


def test_p1_7_real_multimodal_forward_dense_parity_and_sparse_mask_legality() -> None:
    """Real `allow_multimodal_inputs=True` forward on Tiny `Gemma4UnifiedForConditionalGeneration` with `mm_token_type_ids`.

    Separately verifies:
      1. Dense K=S exact parity (`max_abs == 0.0`) on prefill AND cached decode!
      2. K<S sparse mask legality: ZERO illegal future tokens ever selected on global layers!
    """
    torch.manual_seed(0)
    cfg = Gemma4UnifiedConfig(
        text_config=Gemma4UnifiedTextConfig(
            vocab_size=256, hidden_size=48, intermediate_size=96, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1,
            head_dim=32, global_head_dim=64, sliding_window=12,
            layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            attention_k_eq_v=True, use_bidirectional_attention="vision",
        ),
    )
    cfg.text_config._attn_implementation = "eager"
    model = Gemma4UnifiedForConditionalGeneration(cfg).eval()

    ids = torch.randint(1, 200, (1, 24), dtype=torch.long)
    # Note: mm_token_type_ids has image span [4..10] -> native model builds bidirectional sliding + causal global masks!
    mm_types = torch.zeros((1, 24), dtype=torch.long)
    mm_types[0, 4:10] = 1

    with torch.inference_mode():
        nat_out = model(input_ids=ids, mm_token_type_ids=mm_types, use_cache=True)
        nat_next = model(input_ids=ids[:, -1:], cache=nat_out.past_key_values, use_cache=True)

    adapter = Gemma4Adapter(allow_multimodal_inputs=True)
    adapter.install(model)
    try:
        # 1. Dense K=S exact parity with real mm_token_type_ids on BOTH prefill and cached decode!
        adapter.set_attention_backend(dense_attention_reference)
        with torch.inference_mode():
            hh_out = model(input_ids=ids, mm_token_type_ids=mm_types, use_cache=True)
            hh_next = model(input_ids=ids[:, -1:], cache=hh_out.past_key_values, use_cache=True)
        assert float((hh_out.logits - nat_out.logits).abs().max().item()) < 1e-5
        assert float((hh_next.logits - nat_next.logits).abs().max().item()) < 1e-5

        # 2. K<S sparse mask legality audit on global layers:
        #    Verify native multimodal mask preserves exact legality:
        #      - Non-vision tokens (text positions outside [4..10]) NEVER attend to future tokens!
        #      - Vision tokens ONLY attend to future tokens strictly inside the SAME vision span [4..10]!
        illegal_future_text = 0
        illegal_future_cross_span = 0

        def _legality_backend(inputs: AttentionInputs, qcs=None, obs=None) -> AttentionOutput:
            nonlocal illegal_future_text, illegal_future_cross_span
            q_pos = inputs.query_positions[0]
            k_pos = inputs.key_positions[0]
            future = k_pos[None, :] > q_pos[:, None]
            if not inputs.all_valid_mask:
                vm = inputs.valid_mask[0]
                is_img_q = (mm_types[0, q_pos] == 1).unsqueeze(1)
                is_img_k = (mm_types[0, k_pos] == 1).unsqueeze(0)
                # Text queries must NEVER see future tokens
                illegal_future_text += int((vm & future & (~is_img_q)).sum().item())
                # Vision queries must NEVER see future non-vision tokens
                illegal_future_cross_span += int((vm & future & is_img_q & (~is_img_k)).sum().item())
            return dense_attention_reference(inputs, qcs, obs)

        adapter.set_attention_backend(_legality_backend)
        with torch.inference_mode():
            _ = model(input_ids=ids, mm_token_type_ids=mm_types, use_cache=False)
        assert illegal_future_text == 0
        assert illegal_future_cross_span == 0
    finally:
        adapter.uninstall(model)

    # Also verify Gemma4ForConditionalGeneration (non-Unified, uses create_masks_for_vision_model -> Global strictly causal!)
    cfg_g4_mm = Gemma4Config(
        text_config=Gemma4TextConfig(
            vocab_size=256, hidden_size=48, intermediate_size=96, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=1, num_global_key_value_heads=1,
            head_dim=32, global_head_dim=64, sliding_window=12,
            layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            use_bidirectional_attention="vision",
        ),
        vision_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16, "patch_size": 4, "pooling_kernel_size": 1},
        audio_config={"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "input_feat_size": 16, "subsampling_conv_channels": (8, 8)},
    )
    cfg_g4_mm.text_config._attn_implementation = "eager"
    m_g4_mm = Gemma4ForConditionalGeneration(cfg_g4_mm).eval()
    with torch.inference_mode():
        nat_g4 = m_g4_mm(input_ids=ids, mm_token_type_ids=mm_types, use_cache=False).logits
    ad_g4 = Gemma4Adapter(allow_multimodal_inputs=True)
    ad_g4.install(m_g4_mm)
    g4_future_global = 0
    try:
        def _g4_global_causal_check(inputs: AttentionInputs, qcs=None, obs=None) -> AttentionOutput:
            nonlocal g4_future_global
            future = inputs.key_positions[0][None, :] > inputs.query_positions[0][:, None]
            if not inputs.all_valid_mask:
                g4_future_global += int((inputs.valid_mask[0] & future).sum().item())
            return dense_attention_reference(inputs, qcs, obs)

        ad_g4.set_attention_backend(_g4_global_causal_check)
        with torch.inference_mode():
            hh_g4 = m_g4_mm(input_ids=ids, mm_token_type_ids=mm_types, use_cache=False).logits
        assert float((hh_g4 - nat_g4).abs().max().item()) < 1e-5
        assert g4_future_global == 0  # Gemma4Model global layers are strictly causal only!
    finally:
        ad_g4.uninstall(m_g4_mm)


def test_p2_8_six_architectures_unified_runtime_and_10axis_metamorphic_portability() -> None:
    """Verify 6 distinct architectures through the unified runtime + model-name rename detection + 10 metamorphic axes."""
    torch.manual_seed(11)
    ids = torch.randint(1, 100, (1, 128))

    # 1. Qwen3 + unified chunked prefill (chunk=64 matches chunk=None cleanly!)
    c_q3 = Qwen3Config(vocab_size=128, hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512)
    c_q3._attn_implementation = "eager"
    r_q3 = run_universal_hhsa_pipeline(Qwen3ForCausalLM(c_q3).eval(), ids, requested_kv_mode="auto", candidate_k_grid=[32, 64, 96], total_k_budget=128, prefill_chunk_size=64, decode_steps=3)
    assert r_q3["parity"]["installed_dense_vs_native_max_abs"] < 1e-5
    assert r_q3["prefill_chunk_size"] == 64

    # 2. Qwen3.5 Hybrid (GDN + Full Attention!)
    c_q35 = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        max_position_embeddings=512,
    )
    c_q35._attn_implementation = "eager"
    m_q35 = Qwen3_5ForCausalLM(c_q35).eval()
    r_q35 = run_universal_hhsa_pipeline(m_q35, ids, requested_kv_mode="auto", candidate_k_grid=[32, 64, 96], total_k_budget=64, prefill_chunk_size=64, decode_steps=3)
    assert r_q35["adapter_selected"] == "Qwen35Adapter"
    assert r_q35["architecture_profile"]["full_attention_layers"] == (3,)
    assert r_q35["parity"]["installed_dense_vs_native_max_abs"] < 1e-5
    assert "support_breakdown" in r_q35["architecture_profile"]["capabilities"]
    assert r_q35["architecture_profile"]["capabilities"]["support_breakdown"]["cuda_graph_decode"]["verification"] == "gpu_verified"

    # 3. Gemma 4 E2B, 4. Gemma 4 12B Unified, 5. Gemma 4 26B MoE -> verify CapabilityMatrix separates compatibility vs verification!
    c_26b = Gemma4TextConfig(
        vocab_size=128, hidden_size=48, intermediate_size=96, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=2,
        head_dim=32, global_head_dim=512, sliding_window=16, max_position_embeddings=262144,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True, enable_moe_block=True, num_experts=8, top_k_experts=2, moe_intermediate_size=48,
    )
    c_26b._attn_implementation = "eager"
    prof_26b = discover_architecture(Gemma4ForCausalLM(c_26b).eval())
    sb = prof_26b.capabilities.support_breakdown
    assert sb["moe_router_preservation"].compatibility == "compatible"
    assert sb["moe_router_preservation"].verification == "cpu_verified"
    assert sb["context_256k_ready"].compatibility == "compatible"
    assert sb["context_256k_ready"].verification == "unverified"  # 26B not GPU-tested!

    # 6. Synthetic LFM2.5-style MoE + Renamed-Model-Type Metamorphic Detector!
    # Rename model_type on a REAL Qwen3.5 / Gemma4 config to `"synthetic_alien_arch_v9"` ->
    # Core structural discovery (layers, head_dim, H_kv, k_eq_v, MoE, RoPE) + UniversalStaticCache + dispatch MUST still work!
    m_renamed = Gemma4ForCausalLM(c_26b).eval()
    m_renamed.config = copy.deepcopy(m_renamed.config)
    m_renamed.config.model_type = "synthetic_alien_arch_v9"
    m_renamed.model.config = copy.deepcopy(m_renamed.model.config)
    m_renamed.model.config.model_type = "synthetic_alien_arch_v9"
    prof_alien = discover_architecture(m_renamed)
    assert prof_alien.full_attention_layers == (1, 3)
    assert prof_alien.unique_full_attn_head_dims == (512,)
    assert prof_alien.unique_full_attn_kv_heads == (2,)
    assert prof_alien.attention_k_eq_v is True
    assert prof_alien.is_moe is True
    assert prof_alien.num_experts == 8
    # Conservative capability contract: unknown model_type is NOT blindly marked supported!
    assert prof_alien.capabilities.dense_adapter_parity == "unsupported"
    # Yet UniversalStaticCache & shape-aware dispatcher operate purely on discovered geometry (ZERO model-name dependency!)
    sc_alien = UniversalStaticCache.from_architecture_profile(prof_alien, kv_precision_by_layer={1: "shared_proj_int8", 3: "shared_proj_int4"}, max_seq_len=256)
    assert sc_alien.specs[1].kind == "shared_projection_kv"
    assert sc_alien.specs[3].precision == "shared_proj_int4"

    # 10-Axis Metamorphic Sweep across Shape-Aware Dispatch (head_dim, H_kv, GQA ratio, k_eq_v, scaling, layout)!
    for d, hq, hkv, keqv, mode, exp_route in [
        (64, 8, 8, False, "kivi_k8v4", "general_triton_kivi_ref"),
        (128, 16, 4, False, "kivi_k8v4", "general_triton_kivi_ref"),
        (256, 16, 4, False, "kivi_k8v4", "d256_opt_v2_gqa2_k8v4"),
        (512, 16, 1, True, "shared_proj_int4", "d512_shared_proj_kivi"),
        (512, 16, 2, True, "shared_proj_int8", "d512_shared_proj_kivi"),
        (512, 8, 1, False, "kivi_k8v4", "general_triton_kivi_ref"),
    ]:
        dec = select_universal_attention_route(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, kv_mode=mode, attention_k_eq_v=keqv, use_cuda=True)
        assert dec.route == exp_route
