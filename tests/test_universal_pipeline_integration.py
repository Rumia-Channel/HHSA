"""CPU End-to-End Regression Suite for Universal HHSA Integration (Request R Priorities 1, 2, 8).

Verifies:
  1. ONE common pipeline (`run_universal_hhsa_pipeline`) runs cleanly across 4 real HF architectures:
     - Tiny Qwen3ForCausalLM
     - Tiny Gemma4ForCausalLM (E2B-style: native KV sharing + PLE + D=512 MQA + attention_k_eq_v=False)
     - Tiny Gemma4UnifiedForCausalLM (12B-style: D=512 MQA + attention_k_eq_v=True -> real Shared-Proj KV!)
     - Tiny Gemma4ForCausalLM MoE (26B-style: D=512 Hkv=2 + attention_k_eq_v=True + 8 Experts Top-2!)
  2. Real Execution Audit (`ExecutionAuditLedger`) confirms actual executed path, cache bytes, precision,
     zero silent fallbacks, zero NaN/Inf, exact Dense parity, and bit-exact Frozen Backbone SHA-256!
  3. External Review 2.2: Strict measured-only calibration, provenance tracking, zero nearest-key fallback,
     and discrete quality cliff guard!
  4. External Review 2.1: Canonical 10-component memory calculator exact arithmetic & Markdown rendering!
  5. Target B MoE tuple-router probe (native probs detection & native top-k capture)!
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

from hhsa.core.moe_diagnostics import MoERouterProbe, compare_moe_routing
from hhsa.core.universal_calibrator import LayerCalibrationEvidence, calibrate_universal_policy
from hhsa.core.universal_pipeline import run_universal_hhsa_pipeline
from hhsa.research.cross_model_256k_analysis import (
    compute_256k_memory_feasibility,
    render_memory_markdown_table,
)


def _tiny_qwen3() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    cfg._attn_implementation = "eager"
    return Qwen3ForCausalLM(cfg).eval()


def _tiny_gemma4_e2b() -> Gemma4ForCausalLM:
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        head_dim=64,
        global_head_dim=512,
        sliding_window=16,
        max_position_embeddings=1024,
        layer_types=[
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
        num_kv_shared_layers=2,  # layers 4,5 share KV from earlier layers!
        hidden_size_per_layer_input=16,
        attention_k_eq_v=False,
        rope_parameters={
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    )
    cfg._attn_implementation = "eager"
    return Gemma4ForCausalLM(cfg).eval()


def _tiny_gemma4_12b_unified() -> Gemma4UnifiedForCausalLM:
    cfg = Gemma4UnifiedTextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=64,
        global_head_dim=512,
        sliding_window=16,
        max_position_embeddings=2048,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        use_bidirectional_attention="vision",
        rope_parameters={
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    )
    cfg._attn_implementation = "eager"
    return Gemma4UnifiedForCausalLM(cfg).eval()


def _tiny_gemma4_26b_moe() -> Gemma4ForCausalLM:
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=64,
        global_head_dim=512,
        sliding_window=16,
        max_position_embeddings=2048,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=64,
        rope_parameters={
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    )
    cfg._attn_implementation = "eager"
    return Gemma4ForCausalLM(cfg).eval()


def test_universal_pipeline_end_to_end_four_real_hf_architectures() -> None:
    torch.manual_seed(42)
    ids = torch.randint(1, 200, (1, 144), dtype=torch.long)  # > sink(16)+recent(64)+group(32) so KIVI really quantizes!

    # 1. Qwen3 -> dual KIVI K8V4/K8V8 auto-selected and actually executed
    rep_q3 = run_universal_hhsa_pipeline(
        _tiny_qwen3(),
        ids,
        repo_or_name="tiny-qwen3",
        requested_kv_mode="auto",
        candidate_k_grid=[32, 64, 96],
        total_k_budget=192,
        decode_steps=3,
    )
    assert rep_q3["adapter_selected"] == "Qwen3Adapter"
    assert rep_q3["frozen_backbone_preserved"] is True
    assert rep_q3["parity"]["installed_dense_vs_native_max_abs"] < 1e-5
    assert rep_q3["parity"]["uninstalled_vs_native_max_abs"] < 1e-5
    assert rep_q3["calibrated_policy"]["metadata"]["all_selected_k_measured"] is True
    assert rep_q3["execution_audit"]["any_silent_fallback"] is False
    assert rep_q3["execution_audit"]["total_nan_or_inf"] == 0
    assert rep_q3["execution_audit"]["effective_kv_compression_ratio"] > 1.0
    for l_info in rep_q3["execution_audit"]["layers"].values():
        assert l_info["actual_executed_path"].startswith("real_dual_kivi_")

    # 2. Gemma 4 E2B-style -> preserves native KV-shared layer L5, rejects shared_proj_int4!
    e2b = _tiny_gemma4_e2b()
    with pytest.raises(ValueError, match="attention_k_eq_v=False"):
        run_universal_hhsa_pipeline(e2b, ids, repo_or_name="tiny-gemma4-e2b", requested_kv_mode="shared_proj_int4")

    rep_e2b = run_universal_hhsa_pipeline(
        e2b,
        ids,
        repo_or_name="google/gemma-4-E2B-it-qat-q4_0-unquantized",
        requested_kv_mode="auto",
        candidate_k_grid=[32, 64, 96],
        total_k_budget=192,
        decode_steps=3,
    )
    assert rep_e2b["adapter_selected"] == "Gemma4Adapter"
    assert rep_e2b["weight_format_class"]["weight_class"] == "B_qat_q4_0_unquantized_bf16"
    assert rep_e2b["weight_format_class"]["is_real_low_bit_runtime"] is False
    assert rep_e2b["frozen_backbone_preserved"] is True
    assert rep_e2b["parity"]["installed_dense_vs_native_max_abs"] < 1e-5
    # Layer 5 is native KV-shared -> zero extra cache bytes!
    assert rep_e2b["execution_audit"]["layers"]["5"]["is_kv_shared_layer"] is True
    assert rep_e2b["execution_audit"]["layers"]["5"]["actual_cache_bytes_max"] == 0
    assert rep_e2b["execution_audit"]["layers"]["1"]["actual_executed_path"].startswith("real_dual_kivi_")

    # 3. Gemma 4 12B Unified-style -> ACTUALLY executes D=512 Shared-Projection KIVI INT8 & INT4!
    rep_12b = run_universal_hhsa_pipeline(
        _tiny_gemma4_12b_unified(),
        ids,
        repo_or_name="google/gemma-4-12B-it-qat-q4_0-unquantized",
        requested_kv_mode="auto",
        candidate_k_grid=[32, 64, 96],
        total_k_budget=128,
        decode_steps=3,
    )
    assert rep_12b["adapter_selected"] == "Gemma4Adapter"
    assert rep_12b["frozen_backbone_preserved"] is True
    assert rep_12b["parity"]["installed_dense_vs_native_max_abs"] < 1e-5
    assert rep_12b["execution_audit"]["any_silent_fallback"] is False
    assert rep_12b["execution_audit"]["effective_kv_compression_ratio"] > 1.3
    for l_info in rep_12b["execution_audit"]["layers"].values():
        assert l_info["used_shared_proj_p"] is True
        assert "shared_proj_kivi" in l_info["actual_executed_path"]

    # 4. Gemma 4 26B A4B MoE-style -> D=512 Hkv=2 Shared-Proj + Exact 0.00 Dense Router Parity + MoE Freeze!
    rep_26b = run_universal_hhsa_pipeline(
        _tiny_gemma4_26b_moe(),
        ids,
        repo_or_name="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized",
        requested_kv_mode="shared_proj_int4",
        candidate_k_grid=[32, 64, 96],
        total_k_budget=128,
        decode_steps=3,
    )
    assert rep_26b["adapter_selected"] == "Gemma4Adapter"
    assert rep_26b["frozen_backbone_preserved"] is True
    assert rep_26b["moe_frozen_preserved"] is True
    assert rep_26b["parity"]["installed_dense_vs_native_max_abs"] < 1e-5
    for rm in rep_26b["parity"]["moe_dense_limit_routing"].values():
        assert rm["router_logits_kl"] < 1e-6
        assert rm["topk_ordered_exact_match_rate"] == 1.0
    for l_info in rep_26b["execution_audit"]["layers"].values():
        assert l_info["used_shared_proj_p"] is True
        assert l_info["actual_kv_format"] == "shared_proj_single_p_int4"


def test_external_review_2_2_strict_calibration_provenance_and_cliff_guard() -> None:
    # Layer 0 has a SHARP discrete cliff between K=1024 (err=0.45) and K=4096 (err=0.05); K=2048 is UNMEASURED!
    # Layer 1 is smooth between K=1024 (err=0.10) and K=4096 (err=0.06); K=2048 is UNMEASURED!
    ev = [
        LayerCalibrationEvidence(layer_idx=0, gradient_weight=2.0, output_error_by_k={1024: 0.45, 4096: 0.05, 8192: 0.03}),
        LayerCalibrationEvidence(layer_idx=1, gradient_weight=1.0, output_error_by_k={1024: 0.10, 4096: 0.06, 8192: 0.05}),
    ]
    # Strict mode with reject_missing_in_strict=True MUST raise on unmeasured K=2048!
    with pytest.raises(ValueError, match="rejected unmeasured candidate K=2048"):
        calibrate_universal_policy(
            ev,
            total_k_budget=5120,
            candidate_k_grid=[1024, 2048, 4096, 8192],
            strict_measured_only=True,
            reject_missing_in_strict=True,
        )

    # Strict mode default (exclude unmeasured) MUST NOT select unmeasured K=2048 and MUST upgrade cliff layer 0 -> 4096!
    pol_strict = calibrate_universal_policy(
        ev,
        total_k_budget=5120,
        candidate_k_grid=[1024, 2048, 4096, 8192],
        strict_measured_only=True,
    )
    assert pol_strict.metadata["nearest_key_fallback_disabled"] is True
    assert pol_strict.metadata["all_selected_k_measured"] is True
    assert pol_strict.candidate_provenance[0][2048]["provenance"] == "excluded_unmeasured_strict"
    assert pol_strict.k_per_layer[0] == 4096  # jumped over cliff!
    assert pol_strict.k_per_layer[1] == 1024
    assert 0 in pol_strict.metadata["cliff_guarded_layers"]

    # Exploratory mode: smooth layer 1 interpolates K=2048 as "estimated_linear_interp",
    # while cliff layer 0 REJECTS interpolating across its discrete quality cliff!
    pol_exp = calibrate_universal_policy(
        ev,
        total_k_budget=5120,
        candidate_k_grid=[1024, 2048, 4096, 8192],
        strict_measured_only=False,
    )
    assert pol_exp.candidate_provenance[0][2048]["provenance"] == "rejected_unmeasured_cliff"
    assert pol_exp.candidate_provenance[1][2048]["provenance"] == "estimated_linear_interp"


def test_external_review_2_1_canonical_memory_calculator_exact_accounting() -> None:
    feas = compute_256k_memory_feasibility()
    assert "external_review_2_1_reconciliation" in feas
    m12 = feas["models_256k"]["gemma4_12b_qat_target_A"]["scenarios"]["BF16_QAT_unquantized__HHSA_SharedProj_INT4"]
    c = m12["components_gib"]
    expected_steady = (
        c["weights_gib"] + c["global_kv_gib"] + c["swa_or_gdn_gib"]
        + c["indexer_int8_gib"] + c["multimodal_span_index_gib"]
        + c["workspace_and_cuda_ctx_gib"] + c["cuda_graph_pool_gib"] + c["allocator_overhead_gib"]
    )
    assert abs(m12["steady_decode_vram_gib"] - expected_steady) < 0.02
    assert abs(m12["peak_chunk4096_vram_gib"] - (expected_steady + c["chunk4096_prefill_act_gib"])) < 0.02
    assert abs(m12["peak_chunk1024_vram_gib"] - (expected_steady + c["chunk1024_prefill_act_gib"])) < 0.02
    md = render_memory_markdown_table(feas)
    assert f"{m12['peak_chunk4096_vram_gib']:.2f}" in md
    assert f"{m12['peak_chunk1024_vram_gib']:.2f}" in md


def test_target_b_moe_tuple_router_probe_detects_probs_and_native_topk() -> None:
    class _TupleRouter(nn.Module):
        def forward(self, x: torch.Tensor):
            probs = torch.softmax(x, dim=-1)
            vals, idx = torch.topk(probs, k=2, dim=-1)
            return probs, vals, idx

    class _DummyMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = _TupleRouter()

        def forward(self, x: torch.Tensor):
            return self.router(x)

    mod = _DummyMoE()
    probe = MoERouterProbe(mod, top_k=2)
    assert probe.install() == 1
    x = torch.randn(6, 8)
    _ = mod(x)
    assert probe.captured_are_probs["router"] is True
    snap = probe.snapshot()
    topk_snap = probe.snapshot_native_topk()
    assert "router" in topk_snap
    m = compare_moe_routing(
        snap["router"],
        snap["router"],
        layer_name="router",
        top_k=2,
        inputs_are_probs=True,
        dense_native_topk=topk_snap["router"],
        sparse_native_topk=topk_snap["router"],
    )
    assert m.router_logits_kl < 1e-6
    assert m.topk_ordered_exact_match_rate == 1.0
    probe.uninstall()
