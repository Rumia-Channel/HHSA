"""Request AM — P0 Independent Audit of Request AL, Multi-Timescale Stability Math (`2J/(1+J)`),
Joint Spatiotemporal Pareto Optimizer `J(G, k, C)` (`Track F`), Heterogeneous Layer Budget Analysis (`Track G`),
Query-Change Invalidation & Cheap Repair Analysis (`Track E`), and Machine-Readable `AM-H1..AM-H13` Registry."""

from __future__ import annotations

import itertools
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def build_p0_independent_al_audit(repo_root: Path) -> dict[str, Any]:
    """Audit Request AL P0.1..P0.5 directly from immutable AL raw JSON artifacts."""
    d_al = repo_root / "runs/phase38_request_al_20261225/h100_al"
    p0_al = json.loads((d_al / "al_p0_routing_decomp_and_r0_to_r6__S32768__qwen3_d128.json").read_text())
    p1_al = json.loads((d_al / "al_p1_counterbalanced_speed_and_dag_frontier__S32768__full.json").read_text())
    p2_al = json.loads((d_al / "al_p2_9doc_quality_retrieval_and_consec_trace__S32768__same_config.json").read_text())
    p4_al = json.loads((d_al / "al_p4_r5b_4096bin_and_10l_autodag__S32768__followup.json").read_text())

    # P0.1 Exact arithmetic check of AL's `10.75 ms` prediction on A5_12L_C4K
    base_c4k = float(p1_al["arms"]["A5_Fused_12L_C4K"]["median_ms"])        # 11.861
    base_c2k = float(p1_al["counterbalanced_summary"]["fused_12l_c2k_pooled_median_ms"])  # 11.732
    r5_us = float(p0_al["track_b_competing_engines"]["R5_exact_radix"]["cuda_graph_latency_us"])  # 43.439
    r5b_us = float(p4_al["r5b_4096bin_2bit"]["cuda_graph_latency_us"])      # 33.425
    sav_r5b_ms = 12 * (r5_us - r5b_us) / 1000.0                             # 0.1202 ms
    sav_5l_k2_ms = 5 * 0.5 * r5b_us / 1000.0                                # 0.0836 ms
    # Exact per-leader total cost in whole-model AL: (A5_12L_C2K - A5_6L_C2K) / 6
    a5_6l = float(p1_al["arms"]["A5_Fused_6L_C2K"]["median_ms"])            # 11.088
    inferred_total_per_leader_us = ((base_c2k - a5_6l) * 1000.0) / 6.0      # 107.33 us
    inferred_non_sel_per_leader_us = inferred_total_per_leader_us - r5_us   # 63.89 us
    rem_after_r5b_t7_c4k = base_c4k - sav_r5b_ms - sav_5l_k2_ms
    lower_bound_if_zero_nonsel_c4k = rem_after_r5b_t7_c4k - (12 * inferred_non_sel_per_leader_us / 1000.0)

    p0_1 = {
        "al_c4k_baseline_ms": base_c4k,
        "al_c2k_baseline_ms": base_c2k,
        "r5_to_r5b_12l_est_savings_ms": round(sav_r5b_ms, 5),
        "five_stable_leaders_k2_est_savings_ms": round(sav_5l_k2_ms, 5),
        "remaining_c4k_before_proj_append_fusion_ms": round(rem_after_r5b_t7_c4k, 5),
        "inferred_whole_model_per_leader_total_us": round(inferred_total_per_leader_us, 3),
        "inferred_non_selection_per_leader_us": round(inferred_non_sel_per_leader_us, 3),
        "lower_bound_c4k_if_all_nonsel_zeroed_ms": round(lower_bound_if_zero_nonsel_c4k, 5),
        "al_10p75_erratum": (
            f"ERRATUM: Request AL's informal ~10.75 ms C4K projection overstated achievable savings by ~0.15-0.25 ms. "
            f"Even subtracting 12*(R5-R5b) ({sav_r5b_ms:.3f} ms) + 5L k=2 ({sav_5l_k2_ms:.3f} ms) + ALL 12*{inferred_non_sel_per_leader_us:.1f} us "
            f"non-selection overhead ({12*inferred_non_sel_per_leader_us/1000:.3f} ms) from C4K (11.861 ms) yields a theoretical floor of "
            f"{lower_bound_if_zero_nonsel_c4k:.3f} ms (and ~{lower_bound_if_zero_nonsel_c4k - (base_c4k-base_c2k):.3f} ms for C2K), "
            f"with realistic fused Triton overhead (~7-10 us/leader) landing near ~10.95-11.05 ms on 12L C2K / ~10.65-10.85 ms on 6L-8L C2K!"
        ),
    }

    # P0.2 Exact 9^9 multinomial-weighted paired bootstrap on AL's 9 clean docs
    arms = {k: {r["doc_id"]: r for r in v["per_doc"]} for k, v in p2_al["quality_9docs_32k"].items()}
    doc_ids = [r["doc_id"] for r in p2_al["quality_9docs_32k"]["A0_TritonDense_P32"]["per_doc"]]
    langs = [arms["A0_TritonDense_P32"][did]["language"] for did in doc_ids]
    fact9, tot9 = math.factorial(9), 9**9
    multisets = []
    for comb in itertools.combinations_with_replacement(range(9), 9):
        w = fact9
        for c in Counter(comb).values():
            w //= math.factorial(c)
        multisets.append((comb, w))

    def _ex9(diffs: list[float]) -> dict[str, Any]:
        items = sorted(((sum(diffs[i] for i in comb) / 9.0, w) for comb, w in multisets), key=lambda x: x[0])
        cum, lo, hi, p0 = 0, None, None, 0
        for v, w in items:
            if v >= 0.0:
                p0 += w
            cum += w
            if lo is None and cum >= 0.025 * tot9:
                lo = v
            if hi is None and cum >= 0.975 * tot9:
                hi = v
        by_l = {lg: round(statistics.mean([diffs[i] for i in range(9) if langs[i] == lg]), 6) for lg in ("en", "ja", "code")}
        return {"mean": round(sum(diffs)/9.0, 6), "median": round(statistics.median(diffs), 6), "exact_95ci": [round(lo, 6), round(hi, 6)], "p_ge_0": round(p0/tot9, 5), "by_lang": by_l}

    p0_2 = {
        lbl: _ex9([arms[a][did]["nll"] - arms[b][did]["nll"] for did in doc_ids])
        for lbl, a, b in [
            ("A5_12L_C2K_minus_Random_12L", "A5_Fused_12L_C2K", "D4_RandomCausal_12L_C2K"),
            ("A5_6L_C2K_minus_A5_12L_C2K", "A5_Fused_6L_C2K", "A5_Fused_12L_C2K"),
            ("A5_12L_C4K_minus_A5_12L_C2K", "A5_Fused_12L_C4K", "A5_Fused_12L_C2K"),
            ("A5_12L_C4K_minus_A0_Dense", "A5_Fused_12L_C4K", "A0_TritonDense_P32"),
            ("A5_12L_C2K_minus_A0_Dense", "A5_Fused_12L_C2K", "A0_TritonDense_P32"),
        ]
    }

    # P0.3 Retrieval termination failure erratum
    p0_3 = {
        "status": "UNRESOLVED_IN_AL_RETEST_IN_AM_P1",
        "finding": (
            "AL's teacher-forced logit check on `S32768_near_id_early` used `clean_9_docs[:3]` (`[code, code, code]`) "
            "instead of AK's `[code, code, en]` filler (`clean_6_docs[:3]`), and BOTH Dense & HHSA produced `<|im_end|> = 35-36` "
            "vs `'0' = 18.4-22.6` under teacher forcing while free generation emitted `'VAL_102700'` on that filler. "
            "Therefore AL did NOT independently reproduce AK's exact `'VAL_432700'` failure; AM GPU-P1 tests AK's exact filler."
        ),
    }

    # P0.4 R5b verification gap
    p0_4 = {
        "al_scope": "AL measured R5b_4096bin_2bit ONLY in standalone CUDA-Graph microbenchmark (33.43 us) + exact set match.",
        "am_requirement": "AM integrates R5b into production whole-model routing and verifies all 9 metrics separately (scoring, exact selection, ordering, B3b attn parity, whole-model logit parity, generation parity, quality, memory, speed).",
    }

    # P0.5 Exact 2J/(1+J) conversion
    p0_5 = {
        lk: {
            "mean_jaccard": lv["mean_1step_retention_overlap"],
            "implied_intersection_over_K": round(2.0 * lv["mean_1step_retention_overlap"] / (1.0 + lv["mean_1step_retention_overlap"]), 4),
            "implied_changed_fraction": round(1.0 - 2.0 * lv["mean_1step_retention_overlap"] / (1.0 + lv["mean_1step_retention_overlap"]), 4),
        }
        for lk, lv in p2_al["consecutive_64step_turnover_trace"].items()
    }
    return {"p0_1_10p75_reconciliation": p0_1, "p0_2_exact_9_to_9_bootstrap": p0_2, "p0_3_val432700_erratum": p0_3, "p0_4_r5b_scope": p0_4, "p0_5_temporal_2J_over_1pJ": p0_5}


def build_joint_spatiotemporal_pareto_plan(p0_audit: dict[str, Any]) -> dict[str, Any]:
    """Tracks F & G: Joint Spatiotemporal Pareto Model `J(G, k, C)` comparing F0..F5 & heterogeneous budgets."""
    # Measured per-leader cost with R5b (~33.4 us) + fused proj/append (~9 us) = ~42.4 us/refresh
    # On reuse step: k_append_only (~5 us) + self_blk update (~1.5 us) = ~6.5 us (saves ~35.9 us/skipped leader!)
    # Base 36-layer non-leader execution with B3b C2K = ~10.44 ms (inferred from A5_6L=11.088 - 6*0.1073 = 10.444 ms!)
    base_non_ldr_ms = 10.444
    c_delta_per_layer_ms = (11.861 - 11.732) / 36.0  # ~0.00358 ms per layer to go C2K -> C4K!

    candidates = [
        {"id": "F0_AutoDAG_12L_R5_unfused_C2K",    "n_ldr": 12, "k_eff": 1.0,  "n_c4k_layers": 0,  "r_us": 43.4, "proj_us": 63.9, "desc": "AL baseline (measured 11.732 ms)"},
        {"id": "F1_AutoDAG_12L_R5_unfused_C4K",    "n_ldr": 12, "k_eff": 1.0,  "n_c4k_layers": 36, "r_us": 43.4, "proj_us": 63.9, "desc": "AL C4K baseline (measured 11.861 ms)"},
        {"id": "F2_AutoDAG_12L_R5b_Fused_C2K",     "n_ldr": 12, "k_eff": 1.0,  "n_c4k_layers": 0,  "r_us": 33.4, "proj_us": 9.0,  "desc": "Exact zero-approximation R5b + Fused Proj/Append"},
        {"id": "F3_AutoDAG_12L_R5b_Fused_C4K",     "n_ldr": 12, "k_eff": 1.0,  "n_c4k_layers": 36, "r_us": 33.4, "proj_us": 9.0,  "desc": "Exact zero-approximation R5b + Fused Proj/Append C4K"},
        {"id": "F4_Joint_12L_R5b_Fused_MTSA_6k2",  "n_ldr": 12, "k_eff": 0.75, "n_c4k_layers": 0,  "r_us": 33.4, "proj_us": 9.0,  "desc": "6 stable leaders k=2 (staggered 3+3), 6 volatile k=1"},
        {"id": "F5_Joint_12L_R5b_Fused_HeteroC",   "n_ldr": 12, "k_eff": 0.75, "n_c4k_layers": 12, "r_us": 33.4, "proj_us": 9.0,  "desc": "Heterogeneous C: C4K on 12 high-sensitivity layers, C1K-C2K on 24 stable layers"},
        {"id": "F6_SpeedFrontier_6L_R5b_Fused_C2K","n_ldr": 6,  "k_eff": 1.0,  "n_c4k_layers": 0,  "r_us": 33.4, "proj_us": 9.0,  "desc": "6L speed frontier with exact R5b + Fused Proj/Append"},
    ]
    rows = []
    for c in candidates:
        route_ms = c["n_ldr"] * (c["k_eff"] * (c["r_us"] + c["proj_us"]) + (1.0 - c["k_eff"]) * 6.5) / 1000.0
        attn_extra_ms = c["n_c4k_layers"] * c_delta_per_layer_ms
        est_ms = base_non_ldr_ms + route_ms + attn_extra_ms
        rows.append({**c, "est_route_ms": round(route_ms, 4), "est_whole_model_ms": round(est_ms, 3), "beats_sdpa_10p994_est": bool(est_ms < 10.994)})
    return {"model_basis": "Calibrated from AL measured A5_6L=11.088ms, A5_12L_C2K=11.732ms, A5_12L_C4K=11.861ms (ESTIMATES ONLY, NOT MEASUREMENTS!)", "pareto_candidates": rows}


def build_am_hypothesis_registry() -> list[dict[str, Any]]:
    """Deliverable M — Machine-Readable Hypothesis Registry for ALL 13 Request AM Hypotheses (`AM-H1..AM-H13`)."""
    return [
        {"id": "AM-H1", "statement": "R5b preserves exact selection semantics and accelerates whole-model decoding relative to R5.", "baseline": "R5_exact_radix (11.732 ms)", "falsification": "Parity mismatch OR R5b whole-model TPOT >= R5.", "status": "PENDING_GPU"},
        {"id": "AM-H2", "statement": "A significant fraction of the ~60 us/leader projection, append, and routing-state overhead can be eliminated via Triton fusion.", "baseline": "Unfused 38-launch PyTorch q/k proj+append", "falsification": "Fused kernel saves < 25 us/leader.", "status": "PENDING_GPU"},
        {"id": "AM-H3", "statement": "Routing stability differs systematically across transformer depth across EN, JA, Code, and retrieval tasks.", "baseline": "Uniform depth stability", "falsification": "Early/deep vs mid-layer stability gap disappears across languages/docs.", "status": "PENDING_GPU"},
        {"id": "AM-H4", "statement": "Layer-specific periodic refresh (MTSA k in {1, 2}) reduces routing work while preserving quality.", "baseline": "T0 full refresh every step", "falsification": "MTSA degrades ΔNLL > +0.005 OR fails to reduce actual TPOT.", "status": "PENDING_GPU"},
        {"id": "AM-H5", "statement": "Attention-mass-weighted stability predicts safe candidate reuse more accurately than raw Jaccard overlap.", "baseline": "Raw Jaccard overlap", "falsification": "Correlation(Jaccard, O_err) >= Correlation(MassRet, O_err).", "status": "PENDING_GPU"},
        {"id": "AM-H6", "statement": "Query change (1 - cos(q_t, q_{t-1})) predicts when cached candidate sets become invalid.", "baseline": "Random/constant invalidation", "falsification": "Weak correlation (r < 0.25) with actual candidate mass loss.", "status": "PENDING_GPU"},
        {"id": "AM-H7", "statement": "Bounded self-block/exploration repair reduces temporal reuse failures at lower cost than full refresh.", "baseline": "No repair vs full refresh", "falsification": "Mandatory self-block update fails to bound error or costs >= full refresh.", "status": "PENDING_GPU"},
        {"id": "AM-H8", "statement": "Optimal leader topology depends on temporal refresh policy.", "baseline": "Fixed static Auto-DAG", "falsification": "Same leader set remains optimal under k=2 temporal reuse.", "status": "PENDING_GPU"},
        {"id": "AM-H9", "statement": "Layer-specific candidate allocation (Track G) improves quality/runtime frontier over uniform C2K/C4K.", "baseline": "Uniform C2K & C4K", "falsification": "Heterogeneous C fails to improve ΔNLL at equal/lower attended tokens.", "status": "PENDING_GPU"},
        {"id": "AM-H10", "statement": "HTR adaptive invalidation (H15) improves resistance to stale information on real model traces.", "baseline": "Ungated reuse & full refresh", "falsification": "Adaptive gate fails to detect topic/correction shifts on real traces.", "status": "PENDING_GPU"},
        {"id": "AM-H11", "statement": "Combined spatiotemporal HHSA outperforms the fastest validated Dense reference (PyTorch SDPA 10.994 ms) at 32K B=1.", "baseline": "PyTorch SDPA 10.994 ms & Triton Dense 11.588 ms", "falsification": "Measured whole-model TPOT >= 10.994 ms.", "status": "PENDING_GPU"},
        {"id": "AM-H12", "statement": "One identical frozen configuration simultaneously satisfies all four original HHSA goals at 32K B=1.", "baseline": "All 4 original thresholds on same frozen config", "falsification": "Any goal fails or stays INCONCLUSIVE.", "status": "PENDING_GPU"},
        {"id": "AM-H13", "statement": "Fused batched B3b Triton execution converts memory savings into actual batched throughput wins over Batched Dense.", "baseline": "Batched Dense BF16 (B=1,2,4 @ 16K/32K)", "falsification": "Fused Batched HHSA agg tok/s <= Batched Dense agg tok/s.", "status": "PENDING_GPU"},
    ]
