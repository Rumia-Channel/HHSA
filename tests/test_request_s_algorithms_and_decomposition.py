"""Request S Verification Suite B — 10-Arm Quality Decomposition (5) & New Algorithms (6.1, 6.2, 6.3, 6.4)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import Gemma4UnifiedForCausalLM, Gemma4UnifiedTextConfig

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.core.adaptive_allocation import (
    MultiSignalLayerProfile,
    optimize_joint_budget_and_precision,
)
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.indexer_curriculum import (
    CurriculumExample,
    CurriculumStageConfig,
    MultiStageIndexerTrainer,
)
from hhsa.core.prefill_optimizer import (
    audit_256k_prefill_bottlenecks,
    benchmark_legacy_vs_fused_prefill_cpu,
)
from hhsa.core.universal_pipeline import run_universal_hhsa_pipeline
from hhsa.eval.quality_decomposition import (
    demonstrate_attention_mass_vs_nll_gap,
    run_10arm_quality_decomposition,
)


def _tiny_gemma4_unified() -> Gemma4UnifiedForCausalLM:
    cfg = Gemma4UnifiedTextConfig(
        vocab_size=128,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=512,
        sliding_window=16,
        max_position_embeddings=512,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        rope_parameters={
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    )
    cfg._attn_implementation = "eager"
    return Gemma4UnifiedForCausalLM(cfg).eval()


def test_p1_5_and_6_3_curriculum_indexer_and_10arm_quality_decomposition(tmp_path: Path) -> None:
    torch.manual_seed(42)
    # 1. Mathematical proof that attention_mass_oracle != true output-error optimum!
    proof = demonstrate_attention_mass_vs_nll_gap()
    assert proof["counterexample_proved"] is True
    assert proof["value_norm_oracle_rel_l2"] < proof["attention_mass_oracle_rel_l2"]

    model = _tiny_gemma4_unified()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()

    # 2. Section 6.3 Multi-Stage Curriculum Indexer Training (Short -> Long, multilingual weights, KL + hard-neg + value-norm!)
    train_ex = [
        CurriculumExample(torch.randint(1, 120, (1, 128)), domain="en"),
        CurriculumExample(torch.randint(1, 120, (1, 128)), domain="ja"),
        CurriculumExample(torch.randint(1, 120, (1, 128)), domain="code"),
        CurriculumExample(torch.randint(1, 120, (1, 128)), domain="retrieval", weight=1.5),
    ]
    val_ex = [CurriculumExample(torch.randint(1, 120, (1, 128)), domain="en")]
    stages = [
        CurriculumStageConfig("stage1_short", max_seq_len=48, steps=12, lr=4e-3, kl_weight=1.0, ranking_weight=0.35, value_norm_mix=0.5),
        CurriculumStageConfig("stage2_long", max_seq_len=96, steps=12, lr=2e-3, kl_weight=1.0, ranking_weight=0.35, value_norm_mix=0.5),
    ]
    ckpt_p = tmp_path / "gemma4_tiny_idx.pt"
    trainer = MultiStageIndexerTrainer(model, adapter, profile, d_idx=32, block_size=4, device="cpu")
    res_tr = trainer.train_curriculum(train_ex, val_ex, stages, checkpoint_path=ckpt_p)
    assert res_tr["checkpoint"]["status"] == "valid"
    for stg_rep in res_tr["train_metrics"]["stages"]:
        assert stg_rep["train_loss_end"] < stg_rep["train_loss_start"], stg_rep
    assert ckpt_p.is_file()

    # Verify resume from verified checkpoint works cleanly!
    trainer2 = MultiStageIndexerTrainer(model, adapter, profile, d_idx=32, block_size=4, device="cpu")
    res_res = trainer2.train_curriculum(
        train_ex[:2], val_ex, [CurriculumStageConfig("stage3_resume", max_seq_len=96, steps=4, lr=1e-3)],
        checkpoint_path=tmp_path / "gemma4_tiny_idx_resumed.pt", resume_from=ckpt_p,
    )
    assert res_res["checkpoint"]["status"] == "valid"

    # 3. Pass verified checkpoint directly into unified run_universal_hhsa_pipeline!
    eval_ids = torch.randint(1, 120, (1, 128))
    pipe_rep = run_universal_hhsa_pipeline(
        model,
        eval_ids,
        repo_or_name="tiny-gemma4-12b-unified",
        requested_kv_mode="shared_proj_int8",
        candidate_k_grid=[32, 64, 96],
        total_k_budget=128,
        prefill_chunk_size=64,
        decode_steps=3,
        indexer_checkpoint_path=ckpt_p,
    )
    assert pipe_rep["indexer_verification"]["mode"] == "verified_checkpoint"
    assert pipe_rep["static_cache_ownership_audit"]["has_shadow_bf16_copy"] is False

    # 4. Run FULL 10-arm Factorial Quality Decomposition (A..J + value_norm_oracle + uniform-K)!
    dec = run_10arm_quality_decomposition(
        model,
        adapter,
        profile,
        eval_ids,
        k_per_layer={1: 80, 3: 48},
        uniform_k_per_layer={1: 64, 3: 64},
        learned_indexer=trainer.indexer,
        block_size=4,
    )
    for arm_name in (
        "A_dense_bf16",
        "B_dense_shared_proj_bf16",
        "C_dense_shared_proj_int8",
        "D_dense_shared_proj_int4",
        "E_attn_mass_oracle_sparse_bf16",
        "F_attn_mass_oracle_sparse_int8",
        "G_attn_mass_oracle_sparse_int4",
        "H_learned_indexer_sparse_bf16",
        "I_learned_indexer_sparse_int8",
        "J_learned_indexer_sparse_int4",
        "E_value_norm_oracle_sparse_bf16",
        "E_attn_mass_oracle_uniform_k_bf16",
    ):
        assert arm_name in dec["arms"]
        assert isinstance(dec["arms"][arm_name]["nll"], float)
    fd = dec["factorial_decomposition"]
    assert abs(fd["projection_reconstruction_error_B_minus_A"]) < 1e-3
    assert fd["indexer_selection_error_int8_I_minus_F"] is not None
    assert fd["layer_budget_error_uniform_minus_adaptive"] is not None


def test_p1_6_1_and_6_2_joint_adaptive_budget_and_mixed_precision_beats_uniform_and_is_permutation_invariant() -> None:
    # 4 heterogeneous layers: L0 has sharp retrieval cliff + high grad/entropy; L3 is low-sensitivity & INT4-friendly!
    profiles = [
        MultiSignalLayerProfile(
            layer_idx=10, head_dim=512, num_kv_heads=1, attention_k_eq_v=True,
            gradient_weight=5.0, attention_entropy=0.90, k_for_95pct_mass=3800,
            output_error_by_k={1024: 0.40, 2048: 0.18, 4096: 0.03},
            quant_error_by_prec={"bf16": 0.0, "int8": 0.004, "int4": 0.085},
            cliff_margin_drop=0.60, cliff_min_k=4096,
        ),
        MultiSignalLayerProfile(
            layer_idx=20, head_dim=512, num_kv_heads=1, attention_k_eq_v=True,
            gradient_weight=2.0, attention_entropy=0.60, k_for_95pct_mass=2000,
            output_error_by_k={1024: 0.14, 2048: 0.05, 4096: 0.02},
            quant_error_by_prec={"bf16": 0.0, "int8": 0.003, "int4": 0.030},
        ),
        MultiSignalLayerProfile(
            layer_idx=30, head_dim=512, num_kv_heads=1, attention_k_eq_v=True,
            gradient_weight=0.8, attention_entropy=0.35, k_for_95pct_mass=1000,
            output_error_by_k={1024: 0.05, 2048: 0.03, 4096: 0.02},
            quant_error_by_prec={"bf16": 0.0, "int8": 0.002, "int4": 0.012},
        ),
        MultiSignalLayerProfile(
            layer_idx=40, head_dim=512, num_kv_heads=1, attention_k_eq_v=True,
            gradient_weight=0.4, attention_entropy=0.20, k_for_95pct_mass=900,
            output_error_by_k={1024: 0.03, 2048: 0.02, 4096: 0.015},
            quant_error_by_prec={"bf16": 0.0, "int8": 0.002, "int4": 0.008},
        ),
    ]
    # Tight KV cap forcing mixed precision (cannot put all 4 layers in BF16!) and total_k <= 8192 (avg 2048/layer!)
    seq = 131072
    kv_cap = 320 * 1024 * 1024  # 320 MiB across 4 layers (BF16 all 4 would be 512 MiB!)
    dec = optimize_joint_budget_and_precision(
        profiles,
        seq_len=seq,
        candidate_k_grid=[1024, 2048, 4096],
        allowed_precisions=("bf16", "int8", "int4"),
        max_total_k=8192,
        max_total_kv_bytes=kv_cap,
    )
    # Critical cliff layer 10 MUST receive K=4096 and higher precision than low-sensitivity layer 40!
    assert dec.k_per_layer[10] == 4096
    assert dec.k_per_layer[40] == 1024
    assert dec.precision_per_layer[10] in ("bf16", "int8")
    assert dec.precision_per_layer[40] == "int4"
    assert dec.total_k <= 8192
    assert dec.total_effective_kv_bytes <= kv_cap

    # Compare strictly against uniform-K (2048 each) + uniform INT8 baseline under same budget!
    uni_dec = optimize_joint_budget_and_precision(
        profiles,
        seq_len=seq,
        candidate_k_grid=[2048],
        allowed_precisions=("int8",),
        max_total_k=8192,
        max_total_kv_bytes=kv_cap,
    )
    assert dec.predicted_total_loss < uni_dec.predicted_total_loss

    # Metamorphic layer-ID permutation invariance (zero hardcoded layer numbers!)
    remap = {10: 99, 20: 7, 30: 55, 40: 3}
    perm_profiles = [
        MultiSignalLayerProfile(
            layer_idx=remap[p.layer_idx], head_dim=p.head_dim, num_kv_heads=p.num_kv_heads,
            attention_k_eq_v=p.attention_k_eq_v, gradient_weight=p.gradient_weight,
            attention_entropy=p.attention_entropy, k_for_95pct_mass=p.k_for_95pct_mass,
            output_error_by_k=p.output_error_by_k, quant_error_by_prec=p.quant_error_by_prec,
            cliff_margin_drop=p.cliff_margin_drop, cliff_min_k=p.cliff_min_k,
        )
        for p in profiles
    ]
    dec_perm = optimize_joint_budget_and_precision(
        perm_profiles, seq_len=seq, candidate_k_grid=[1024, 2048, 4096],
        allowed_precisions=("bf16", "int8", "int4"), max_total_k=8192, max_total_kv_bytes=kv_cap,
    )
    for old_id, new_id in remap.items():
        assert dec_perm.k_per_layer[new_id] == dec.k_per_layer[old_id]
        assert dec_perm.precision_per_layer[new_id] == dec.precision_per_layer[old_id]


def test_p1_6_4_prefill_256k_audit_and_fused_gqa_prefill_exact_equivalence() -> None:
    audit = audit_256k_prefill_bottlenecks()
    assert audit["root_causes_quantified"]["1_repeated_kv_expansion_tb"] > 7.0
    assert audit["root_causes_quantified"]["2_legacy_inner_q_sub_sdpa_launches"] == 32768
    assert audit["root_causes_quantified"]["2_fused_sdpa_launches"] == 4096

    bench = benchmark_legacy_vs_fused_prefill_cpu(seq_len=256, chunk_size=64, num_q_heads=16, num_kv_heads=1, head_dim=512)
    assert bench["max_abs_diff_vs_legacy"] < 1e-5
    assert bench["cache_populated_len"] == 256
    assert bench["cache_active_bytes"] > 0
