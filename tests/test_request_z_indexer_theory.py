"""Comprehensive CPU Verification Suite for Request Z Amendment — Indexer Theory, Exact Float64 Oracle Lab,
Training Causality Audit, Counterfactual Teacher T_new, and Representation Limits (§§3–8).
"""

from __future__ import annotations

import torch

from hhsa.theory.counterfactual_teacher import (
    compare_teachers_t0_t2_tnew_cpu,
    prove_scalar_score_expressivity_limit,
)
from hhsa.theory.exact_subset_oracle_lab import (
    run_exhaustive_subset_oracle_experiment,
    run_larger_c_hurts_analysis,
    run_section4_counterexamples,
    verify_exact_subset_output_identity,
)
from hhsa.theory.representation_limits import (
    audit_training_time_causality_perturbation,
    compare_six_representations_matched_bytes,
    construct_mean_pool_collision_pairs,
)


def test_section3_training_causality_perturbation_invariance() -> None:
    rep = audit_training_time_causality_perturbation(seq_len=19, block_size=4, hidden_dim=16, d_idx=8, seed=42)
    # Legacy <= mask MUST exhibit nonzero future-token leakage on non-aligned queries & partial block!
    leg = rep["legacy_le_mask_k_blk_le_q_blk"]
    assert leg["strict_causal_invariance_passed"] is False
    assert leg["max_feature_leak"] > 0.05
    assert leg["max_score_leak"] > 0.01
    assert leg["max_grad_leak"] > 1e-4

    # Fixed strict < mask MUST be 100% invariant (0.0 drift on features, scores, loss, and gradients!)
    fix = rep["fixed_strict_lt_mask_k_blk_lt_q_blk"]
    assert fix["strict_causal_invariance_passed"] is True
    assert fix["max_feature_leak"] == 0.0
    assert fix["max_score_leak"] == 0.0
    assert fix["max_loss_leak"] == 0.0
    assert fix["max_grad_leak"] == 0.0


def test_section4_exact_identity_mandatory_counterexample_and_non_submodularity() -> None:
    rep = run_section4_counterexamples()
    sc = rep["mandatory_scalar_counterexample"]
    assert sc["dense_output"] == 0.6
    assert sc["mass_topk_0idx"] == [0, 1] and sc["mass_topk_output"] == 1.0 and abs(sc["mass_topk_abs_err"] - 0.4) < 1e-9
    assert sc["loo_topk_0idx"] == [0, 1] and sc["loo_topk_output"] == 1.0 and abs(sc["loo_topk_abs_err"] - 0.4) < 1e-9
    assert sc["exact_optimal_pair_13_abs_err"] < 1e-12
    assert sc["exact_optimal_pair_24_abs_err"] < 1e-12
    assert sc["identity_check"]["identity_verified_f64"] is True

    # Generalizations
    assert rep["block_r4_generalization"]["complementary_blocks_0_2_err"] < 1e-12
    assert rep["block_r4_generalization"]["mass_and_loo_err"] > 0.39
    assert rep["gqa_shared_selection_generalization"]["exhaustive_optimal_l2_err"] < rep["gqa_shared_selection_generalization"]["mean_mass_topk_l2_err"]
    assert rep["protected_sink_generalization"]["optimal_err"] < 1e-12 and rep["protected_sink_generalization"]["mass_err"] > 0.39
    assert rep["post_wo_projection_mismatch"]["pre_and_post_optima_differ"] is True
    assert rep["non_monotonicity_proof"]["is_monotone"] is False
    assert rep["non_submodularity_proof"]["is_submodular"] is False
    assert rep["non_submodularity_proof"]["counterexample"]["violation_gap_gB_minus_gA"] > 0.0


def test_section5_exhaustive_subset_oracle_inequality_and_quantization_controls() -> None:
    gen = torch.Generator().manual_seed(123)
    # Test tractable grid spanning S in {8, 12, 14 (partial!), 16}, r in {1, 2, 4}, K in {2, 4, 6}, C in {K, 2K, S}
    configs = [
        (8, 2, 2, 4, [0]),
        (12, 4, 4, 8, [0, 11]),
        (14, 4, 4, 8, [0, 13]),   # partial final block (14 % 4 == 2)!
        (16, 4, 4, 8, [0, 15]),
        (16, 4, 4, 16, [0, 15]),
        (16, 2, 4, 8, [0, 15]),
    ]
    for s, r, k, c, prot in configs:
        lg = torch.randn((2, s), generator=gen, dtype=torch.float64) * 1.4
        vv = torch.randn((2, s, 4), generator=gen, dtype=torch.float64)
        # Simulated INT8 quantization noise on execution KV (matched control!)
        lg_q = lg + torch.randn((2, s), generator=gen, dtype=torch.float64) * 0.03
        vv_q = vv + torch.randn((2, s, 4), generator=gen, dtype=torch.float64) * 0.02
        n_blk = (s + r - 1) // r
        learned_sc = torch.randn((n_blk,), generator=gen, dtype=torch.float64)

        # Unquantized exact control
        res_unq = run_exhaustive_subset_oracle_experiment(
            logits_dense_f64=lg, v_dense_f64=vv, logits_exec_f64=lg, v_exec_f64=vv,
            r1_scores_f64=lg.mean(dim=0), learned_blk_scores_f64=learned_sc,
            k_budget=k, c_budget=c, block_size=r, protected_tokens=prot,
        )
        assert res_unq["E_full_ret_comp_control"] < 1e-12
        assert res_unq["e_free_status"] == "EXACT_GLOBAL_OPTIMUM"
        assert res_unq["e_route_status"] == "EXACT_GLOBAL_OPTIMUM"
        assert res_unq["inequality_E_free_le_E_route_le_E_learned"] is True

        # Quantized control (same inequality MUST hold under matched execution KV!)
        res_q = run_exhaustive_subset_oracle_experiment(
            logits_dense_f64=lg, v_dense_f64=vv, logits_exec_f64=lg_q, v_exec_f64=vv_q,
            r1_scores_f64=lg_q.mean(dim=0), learned_blk_scores_f64=learned_sc,
            k_budget=k, c_budget=c, block_size=r, protected_tokens=prot,
        )
        assert res_q["E_full_ret_comp_control"] > 0.0
        assert res_q["inequality_E_free_le_E_route_le_E_learned"] is True

    # Verify exact float64 identity with post-W_O projection
    w_o = torch.randn((8, 8), generator=gen, dtype=torch.float64)
    id_res = verify_exact_subset_output_identity(lg, vv, [0, 3, 7, 15], w_o_f64=w_o)
    assert id_res["identity_verified_f64"] is True
    assert id_res["post_wo_identity_err"] < 1e-12

    # Honest intractability guard: NEVER label heuristic globally optimal when combos > max_exact_combos!
    lg24 = torch.randn((1, 24), generator=gen, dtype=torch.float64)
    vv24 = torch.randn((1, 24, 4), generator=gen, dtype=torch.float64)
    res_guard = run_exhaustive_subset_oracle_experiment(
        logits_dense_f64=lg24, v_dense_f64=vv24, logits_exec_f64=lg24, v_exec_f64=vv24,
        r1_scores_f64=lg24[0], learned_blk_scores_f64=torch.zeros((6,), dtype=torch.float64),
        k_budget=8, c_budget=16, block_size=4, max_exact_combos=100,
    )
    assert res_guard["e_free_status"].startswith("UNTRACTABLE_EXACT_COMBOS")
    assert res_guard["E_free"] is None


def test_section6_larger_c_can_hurt_fixed_r1() -> None:
    rep = run_larger_c_hurts_analysis(seed=42)
    assert rep["counterexample_verified_C16_worse_than_C4"] is True
    # Complementary cancellation & redundant cluster regimes MUST show substantial nonzero hurt prevalence!
    assert rep["regime_prevalence"]["complementary_cancellation"]["pct_hurt_Cfull_gt_CK"] > 20.0
    assert rep["regime_prevalence"]["redundant_high_logit_cluster"]["pct_hurt_Cfull_gt_CK"] > 20.0


def test_section7_counterfactual_teacher_and_expressivity_limit() -> None:
    proof = prove_scalar_score_expressivity_limit()
    assert proof["contradiction_verified"] is True

    comp = compare_teachers_t0_t2_tnew_cpu(n_train=32, n_eval=24, steps=80, seed=42)
    r = comp["results"]
    # Counterfactual T_new MUST beat or match T0 attention mass on the complementary/redundant regime!
    assert r["T_new_counterfactual_exchange"]["mean_eval_rel_l2"] < r["T0_attn_mass"]["mean_eval_rel_l2"]


def test_section8_mean_pool_collisions_and_six_matched_byte_representations() -> None:
    col = construct_mean_pool_collision_pairs()
    for name, info in col["pairs"].items():
        assert info["exact_mean_collision"] is True, f"Expected exact mean collision for {name}"
        assert info["utility_ratio_B1_over_B2"] > 3.5

    rep = compare_six_representations_matched_bytes(byte_budget_per_block=64, n_queries=60, seed=42)
    reps = rep["representations"]
    assert len(reps) == 6
    # All 6 representations have exact matched payload bytes per block = 64!
    for rname, rv in reps.items():
        assert rv["payload_bytes_per_block"] == 64
    # Dispersion / directional extrema / multi-rep / value-aware MUST improve over mean-only on mixed collision+needle+value-outlier suite!
    assert min(
        reps["mean_plus_dispersion"]["mean_output_rel_l2"],
        reps["directional_extrema"]["mean_output_rel_l2"],
        reps["multi_rep_keys"]["mean_output_rel_l2"],
        reps["value_aware_summary"]["mean_output_rel_l2"],
    ) < reps["mean"]["mean_output_rel_l2"]
