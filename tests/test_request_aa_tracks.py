"""Comprehensive Pre-GPU CPU Verification Suite for Request AA (P0, Tracks A–F, External Spec, GPU Cost Plan)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from hhsa.core.indexer_curriculum import hard_negative_ranking_loss
from hhsa.data.build_corpus_v5 import COUNTERFACTUAL_VARIANTS, build_corpus_v5_cpu_pilot
from hhsa.external_train.spec import build_three_tier_external_specs, export_external_training_configs
from hhsa.research.run_phase_aa_h100_campaign import compute_request_aa_cost_plan
from hhsa.theory.attention_profiler import profile_attention_window_f64, select_training_subset_by_strategy
from hhsa.theory.exact_subset_oracle_lab import run_exhaustive_subset_oracle_experiment
from hhsa.theory.matched_storage_representations import (
    build_exact_matched_storage_specs,
    evaluate_matched_physical_storage_on_activations_f64,
)
from hhsa.theory.omitted_reconstruction_lab import evaluate_omitted_reconstruction_methods_f64
from hhsa.theory.teachers_and_schedulers import (
    build_causal_block_mask,
    build_length_schedule,
    compute_qsa_restricted_kl_and_retrieval_loss,
    compute_soft_gate_output_teacher_loss,
    compute_teacher_targets_f64,
)


def test_p0_3_1_historical_oracle_recount_and_p0_3_2_four_level_oracle() -> None:
    # P0-3.1 exact independent recount on preserved Phase E2 raw JSON
    p = Path("runs/phase24_request_x_20261223/h100_phase_e/p3_e2_12arm_e6_heads_e8_REAL.json")
    d = json.loads(p.read_text())
    c_lt_f = kl_lt_f = ckl_lt_f = tot = 0
    for dv in d["phase_e2_12arm_decomposition"].values():
        for lv in dv["layers"].values():
            for kk in ("K_512", "K_2048"):
                tot += 1
                arms = lv[kk]["arms"]
                fe = arms["F_oracle_token_attn_mass_diag"]["attn_output_rel_l2"]
                ce = arms["C_random_legal_k"]["attn_output_rel_l2"]
                ke = arms["K_learned_cand_plus_oracle_rerank_diag"]["attn_output_rel_l2"]
                le = arms["L_oracle_cand_plus_learned_rerank_diag"]["attn_output_rel_l2"]
                c_lt_f += int(ce < fe)
                kl_lt_f += int((ke < fe) or (le < fe))
                ckl_lt_f += int((ce < fe) or (ke < fe) or (le < fe))
    assert tot == 12 and c_lt_f == 8 and kl_lt_f == 9 and ckl_lt_f == 11

    # P0-3.2 Four-Level Exact Attainable-Error Decomposition: E_free <= E_block <= E_R1 <= E_learned!
    gen = torch.Generator().manual_seed(77)
    lg = torch.randn((2, 16), generator=gen, dtype=torch.float64) * 1.4
    vv = torch.randn((2, 16, 4), generator=gen, dtype=torch.float64)
    sc = torch.randn((4,), generator=gen, dtype=torch.float64)
    res = run_exhaustive_subset_oracle_experiment(
        logits_dense_f64=lg, v_dense_f64=vv, logits_exec_f64=lg, v_exec_f64=vv,
        r1_scores_f64=lg.mean(dim=0), learned_blk_scores_f64=sc,
        k_budget=4, c_budget=8, block_size=4, protected_tokens=[0, 15],
    )
    assert res["inequality_E_free_le_E_block_le_E_R1_le_E_learned"] is True
    assert res["E_free"] <= res["E_block"] + 1e-12
    assert res["E_block"] <= res["E_R1"] + 1e-12
    assert res["E_R1"] <= res["E_learned"] + 1e-12
    assert res["gap_block_granularity"] >= -1e-12
    assert res["gap_fixed_r1_reranker"] >= -1e-12


def test_p0_3_3_mixed_early_late_ranking_loss_and_qsa_complete_block_causality() -> None:
    # Mixed batch: row 0 has ONLY 1 valid block (0 hard negatives!), row 1 has 8 valid blocks (strong violation!)
    # Old implementation returned 0.0 for the ENTIRE batch! Fixed per-row implementation MUST return > 0!
    scores = torch.tensor([
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        [0.1, 0.1, 0.1, 0.1, 2.0, 2.0, 2.0, 2.0],
    ], dtype=torch.float32, requires_grad=True)
    tgt = torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ], dtype=torch.float32)
    valid = torch.tensor([
        [True, False, False, False, False, False, False, False],  # row 0: early query, 0 negatives!
        [True, True, True, True, True, True, True, True],          # row 1: late query, clear false positives!
    ], dtype=torch.bool)
    loss = hard_negative_ranking_loss(scores, tgt, valid, top_pos=2, num_hard_neg=4, margin=0.5)
    assert float(loss.item()) > 1.0
    loss.backward()
    assert scores.grad is not None and float(scores.grad[1].abs().sum().item()) > 0.0

    # Compare HHSA strict_prior_block vs QSA complete_block at query positions 0..7 with r=4
    q_pos = torch.arange(8, dtype=torch.long)
    m_prior = build_causal_block_mask(q_pos, num_blocks=2, block_size=4, mode="strict_prior_block")
    m_qsa = build_causal_block_mask(q_pos, num_blocks=2, block_size=4, mode="qsa_complete_block")
    # At q_pos=3 (final token of block 0 [0,1,2,3]), QSA includes block 0 (zero future leakage!), prior excludes it
    assert bool(m_qsa[3, 0].item()) is True and bool(m_prior[3, 0].item()) is False
    # At q_pos=2 (inside block 0), BOTH strictly exclude block 0 (zero future leakage!)
    assert bool(m_qsa[2, 0].item()) is False and bool(m_prior[2, 0].item()) is False


def test_track_a_attention_profiler_and_6_selection_strategies() -> None:
    gen = torch.Generator().manual_seed(42)
    q_lg = torch.randn((4, 64), generator=gen, dtype=torch.float64) * 1.5
    k = torch.randn((2, 64, 8), generator=gen, dtype=torch.float64)
    v = torch.randn((2, 64, 8), generator=gen, dtype=torch.float64)
    w_o = torch.randn((32, 32), generator=gen, dtype=torch.float64) * 0.2
    prof = profile_attention_window_f64(
        logits_f64=q_lg, k_f64=k, v_f64=v, query_abs_pos=63, block_size=4, k_probe=8, w_o_f64=w_o,
        prev_step_topk_set={0, 1, 2, 3, 60, 61, 62, 63}, prev_layer_topk_set={0, 1, 58, 59, 60, 61, 62, 63},
    )
    assert prof["attention_entropy"] > 0.0 and prof["effective_support_size"] >= 1.0
    assert 0.0 <= prof["value_directional_cancellation"] <= 1.0
    assert prof["post_wo_projection_sensitivity_topk"] is not None

    # All 6 dataset selection strategies at matched budget=6
    pool = [
        {
            "doc_id": f"d{i}", "group_id": f"g{i}", "language": ("en", "ja", "code")[i % 3],
            "domain": ("lit", "tech")[i % 2], "attention_entropy": float(i % 5) * 0.5,
            "long_range_evidence_mass": 0.1 * (i % 7), "value_directional_cancellation": 0.08 * (i % 6),
            "within_block_variation_ratio": 0.2 + 0.05 * (i % 4), "head_to_head_selection_overlap": 0.3 + 0.1 * (i % 5),
            "observed_indexer_error": 0.01 * i,
        }
        for i in range(24)
    ]
    for st in ("A_random", "B_language_balanced", "C_domain_balanced", "D_attention_pattern_cluster", "E_coverage_maximizing", "F_error_driven_hard_mining"):
        sub = select_training_subset_by_strategy(pool, budget_docs=6, strategy=st, seed=42)
        assert len(sub) == 6


def test_track_b_corpus_v5_pilot_and_10_counterfactual_variants(tmp_path: Path) -> None:
    mf = build_corpus_v5_cpu_pilot(tmp_path / "v5_pilot", seed=42)
    assert mf["counterfactual_pilot"]["variants_per_base_task"] == 10
    assert mf["counterfactual_pilot"]["total_tasks"] == 90
    assert set(mf["counterfactual_pilot"]["languages"]) == {"en", "ja", "code"}
    assert mf["eos_packing_pilot"]["p0_continuous_records"] == 4
    assert mf["eos_packing_pilot"]["p1_doc_isolated_records"] == 4
    assert len(COUNTERFACTUAL_VARIANTS) == 10


def test_tracks_c_d_7_teachers_and_5_length_schedulers() -> None:
    gen = torch.Generator().manual_seed(9)
    lg = torch.randn((4, 32), generator=gen, dtype=torch.float64) * 1.4
    vv = torch.randn((4, 32, 4), generator=gen, dtype=torch.float64)
    w_o = torch.randn((16, 16), generator=gen, dtype=torch.float64) * 0.2
    tgts = compute_teacher_targets_f64(
        logits_f64=lg, v_f64=vv, block_size=4, query_pos=31,
        causal_mode="qsa_complete_block", evidence_blocks=[2], decoy_blocks=[5], w_o_f64=w_o,
    )
    for k in ("T0_mass_sum", "T_QSA_headsum_blkmax", "T2_block_loo", "T_projected_wo_loo", "T_recall_evidence"):
        assert abs(float(tgts[k].sum().item()) - 1.0) < 1e-9

    sc = torch.randn((1, 8), requires_grad=True)
    l_dict = compute_qsa_restricted_kl_and_retrieval_loss(
        sc, tgts["T_QSA_headsum_blkmax"].unsqueeze(0), tgts["valid_mask"].unsqueeze(0),
        restricted_topk=4, evidence_mask=(tgts["T_recall_evidence"] > 0).unsqueeze(0),
        decoy_mask=tgts["decoy_mask"].unsqueeze(0), answer_weight=0.5, decoy_weight=0.5,
    )
    l_dict["total_loss"].backward()
    assert sc.grad is not None and torch.isfinite(sc.grad).all()

    sc2 = torch.randn((8,), requires_grad=True)
    l_out = compute_soft_gate_output_teacher_loss(sc2, lg, vv, tgts["valid_mask"], block_size=4, w_o_f64=w_o)
    l_out.backward()
    assert sc2.grad is not None and torch.isfinite(sc2.grad).all()

    for sname in ("A_progressive_short_to_long", "B_direct_final_length", "C_mixed_length", "D_long_first_then_mixed", "E_reverse_curriculum"):
        sch = build_length_schedule(sname, lengths=(4096, 8192, 16384, 32768), total_steps=40, queries_per_step=16)
        assert sch["optimizer_updates"] == 40 and sch["total_supervised_teacher_queries"] == 640


def test_tracks_e_f_omitted_reconstruction_and_exact_matched_physical_storage(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(55)
    q = torch.randn((4, 16), generator=gen, dtype=torch.float64)
    k = torch.randn((1, 32, 16), generator=gen, dtype=torch.float64)
    v = torch.randn((1, 32, 16), generator=gen, dtype=torch.float64)
    w_o = torch.randn((64, 64), generator=gen, dtype=torch.float64) * 0.1
    oc = evaluate_omitted_reconstruction_methods_f64(
        q_f64=q, k_f64=k, v_f64=v, scaling=1.0 / 4.0,
        candidate_blocks=[0, 2, 5, 7], k_budget=8, block_size=4, protected_tokens=[0, 31], w_o_f64=w_o,
    )
    m = oc["methods"]
    assert m["ORACLE_exact_alpha_and_O_R_diag"]["output_rel_l2"] < 1e-12
    assert m["OC6_R6_candidate_output_aware_rerank_deployable"]["deployable"] is True
    assert m["OC3_R3_block_kv_moments_covariance_deployable"]["deployable"] is True

    specs = build_exact_matched_storage_specs(target_aligned_bytes=80)
    assert len(specs) == 7
    assert all(sp.aligned_total_bytes_per_block == 80 for sp in specs.values())

    queries = [{"q": q, "k": k, "v": v, "scaling": 0.25} for _ in range(4)]
    rep = evaluate_matched_physical_storage_on_activations_f64(queries=queries, block_size=4, k_budget=8, target_aligned_bytes=80)
    assert len(rep["representations"]) == 7

    # External training spec & GPU cost plan checks
    ext_paths = export_external_training_configs(tmp_path / "ext_specs")
    assert set(ext_paths.keys()) == {"low_cost_feasibility", "medium_research", "production_256k"}
    assert all(sp.unmeasured_estimate is True for sp in build_three_tier_external_specs().values())

    plan = compute_request_aa_cost_plan()
    assert plan["within_active_target"] is True and plan["within_hard_cap"] is True
    assert plan["estimated_total_usd"] <= 3.20
