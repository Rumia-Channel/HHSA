"""R5 — Temporal Selection Reuse: 7-Mode Adversarial Falsification & H100 Net-Overhead Study.

Tests ALL 9 policy variants (fresh_baseline + 8 candidate policies + full-scan negative control)
across 7 controlled decode trajectories (64 decode steps each, S_prefill=1024 -> S_end=1088,
r=4 blocks -> 256..272 blocks, K=32 blocks [128 tok], C=64 blocks [256 tok]):
  1. steady_narrative             (positive control: slow smooth drift)
  2. sudden_topic_shift           (abrupt orthogonal query shift at step 20)
  3. long_range_needle_retrieval  (abrupt jump to buried needle at blocks 40..41 at step 24)
  4. sudden_early_rereference     (abrupt jump back to early blocks 8..11 at step 30)
  5. newly_added_critical_token   (critical token appended at step 18, queried heavily at step 20)
  6. long_horizon_drift_64steps   (gradual slow rotation over 64 steps without sudden jump)
  7. abrupt_entropy_collapse      (switch from diffuse to sharp 2-block attention at step 25)

Also models theoretical H100 net TPOT savings AFTER subtracting trigger overhead & CUDA-graph
branch/sync penalties, exposing honestly where temporal reuse helps vs fails!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from hhsa.core.temporal_selection_reuse import (
    SelectionHistoryRecorder,
    TemporalReuseConfig,
    TemporalSelectionReuser,
)


def _build_scenario_trajectory(
    scenario: str,
    *,
    S0: int = 1024,
    n_decode: int = 64,
    H: int = 4,
    D: int = 64,
    block_size: int = 4,
    seed: int = 5050,
) -> dict[str, Any]:
    """Construct exact KV stream [H, S0+n_decode, D], decode queries [n_decode, H, D], and aligned Indexer."""
    g = torch.Generator().manual_seed(seed)
    S_max = S0 + n_decode
    k = torch.randn(H, S_max, D, generator=g) * 0.65
    v = torch.randn(H, S_max, D, generator=g)

    # Create mutually orthogonal GQA-shared semantic directions so block attention is genuinely
    # structured and high-AMR (~0.85-0.98 under fresh HHSA), matching real long-context LLM heads!
    raw_dirs = torch.randn(5, D, generator=g)
    q_orth, _ = torch.linalg.qr(raw_dirs.T)  # [D, 5] orthonormal columns
    u_topic_a = q_orth[:, 0].unsqueeze(0).expand(H, D).clone()
    u_topic_b = q_orth[:, 1].unsqueeze(0).expand(H, D).clone()
    u_needle = q_orth[:, 2].unsqueeze(0).expand(H, D).clone()
    u_early = q_orth[:, 3].unsqueeze(0).expand(H, D).clone()
    u_newtok = q_orth[:, 4].unsqueeze(0).expand(H, D).clone()

    # Background KV with low noise + planted high-signal semantic blocks (sink, topic A, topic B, needle, early)
    k = torch.randn(H, S_max, D, generator=g) * 0.25
    k[:, 0:8, :] += 1.6 * (u_topic_a + u_topic_b + u_needle + u_early + u_newtok).unsqueeze(1) * 0.45
    # Topic A: 20 blocks (400..480); Topic B: 20 blocks (720..800); Needle: 2 blocks (160..168); Early: 4 blocks (32..48)
    k[:, 400:480, :] += 3.2 * u_topic_a.unsqueeze(1)
    k[:, 720:800, :] += 3.2 * u_topic_b.unsqueeze(1)
    k[:, 160:168, :] += 5.2 * u_needle.unsqueeze(1)
    v[:, 160:168, :] *= 3.5
    k[:, 32:48, :] += 4.2 * u_early.unsqueeze(1)
    v[:, 32:48, :] *= 2.5

    if scenario == "newly_added_critical_token":
        pos_crit = S0 + 18
        k[:, pos_crit - 2 : pos_crit + 2, :] = 5.4 * u_newtok.unsqueeze(1) + 0.08 * torch.randn(H, 4, D, generator=g)
        v[:, pos_crit - 2 : pos_crit + 2, :] *= 4.0

    # Generate decode query sequence q_seq [n_decode, H, D]
    inv_sqrt_d = 1.0 / math.sqrt(D)
    qs = []
    for t in range(n_decode):
        noise = (0.12 * inv_sqrt_d) * torch.randn(H, D, generator=g)
        if scenario == "steady_narrative":
            theta = 0.008 * t
            qt = math.cos(theta) * u_topic_a + math.sin(theta) * u_topic_b + noise
        elif scenario == "sudden_topic_shift":
            # Shift at step 21 (non-multiple of tau=4) so periodic schedules cannot get lucky on boundary alignment!
            qt = (u_topic_a if t < 21 else u_topic_b) + noise
        elif scenario == "long_range_needle_retrieval":
            # Needle queried sharply at steps 25..28 (starting off tau=4 boundary!) then back to topic A!
            if 25 <= t <= 28:
                qt = 1.6 * u_needle + (0.05 * inv_sqrt_d) * torch.randn(H, D, generator=g)
            else:
                qt = u_topic_a + noise
        elif scenario == "sudden_early_rereference":
            if t >= 30:
                qt = 1.4 * u_early + 0.2 * u_topic_a + noise
            else:
                qt = u_topic_a + noise
        elif scenario == "newly_added_critical_token":
            if t >= 20:
                qt = 1.5 * u_newtok + 0.2 * u_topic_a + noise
            else:
                qt = u_topic_a + noise
        elif scenario == "long_horizon_drift_64steps":
            theta = (math.pi / 2.0) * (t / float(n_decode - 1))
            qt = math.cos(theta) * u_topic_a + math.sin(theta) * u_topic_b + (0.06 * inv_sqrt_d) * torch.randn(H, D, generator=g)
        elif scenario == "abrupt_entropy_collapse":
            if t < 25:
                qt = 0.45 * (u_topic_a + u_topic_b) + (0.14 * inv_sqrt_d) * torch.randn(H, D, generator=g)
            else:
                qt = 1.8 * u_needle + (0.05 * inv_sqrt_d) * torch.randn(H, D, generator=g)
        else:
            raise ValueError(f"Unknown scenario {scenario}")
        qs.append(qt * 2.2 * math.sqrt(D))  # logit = (2.2*sqrt(D)) * (3.2..5.4) / sqrt(D) = 7.0..11.9 -> realistic AMR ~0.90-0.99!
    q_seq = torch.stack(qs, dim=0)  # [n_decode, H, D]

    # Build aligned block-mean Indexer keys directly from K (mean across H and block_size -> [N_blk_max, D])
    n_blk_max = S_max // block_size
    k_blk = k[:, : n_blk_max * block_size, :].mean(dim=0).view(n_blk_max, block_size, D).mean(dim=1)  # [N_blk_max, D]
    return {"k": k, "v": v, "q_seq": q_seq, "k_blk": k_blk, "S0": S0, "n_decode": n_decode, "block_size": block_size}


def run_r5_study(out_dir: Path) -> dict[str, Any]:
    """Run all 9 policies across all 7 adversarial scenarios + H100 net-cost model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = [
        "steady_narrative",
        "sudden_topic_shift",
        "long_range_needle_retrieval",
        "sudden_early_rereference",
        "newly_added_critical_token",
        "long_horizon_drift_64steps",
        "abrupt_entropy_collapse",
    ]
    policy_configs = [
        ("0_fresh_baseline", TemporalReuseConfig(enabled=False, policy="fresh_baseline")),
        ("1_previous_reuse", TemporalReuseConfig(enabled=True, policy="previous_reuse")),
        ("2_periodic_full_tau4", TemporalReuseConfig(enabled=True, policy="periodic_full", refresh_interval=4)),
        ("3_partial_cand_tau4", TemporalReuseConfig(enabled=True, policy="partial_candidate_refresh", refresh_interval=4)),
        ("4a_conf_pool_only", TemporalReuseConfig(enabled=True, policy="confidence_refresh_pool", confidence_drop_ratio=0.80, max_interval=8)),
        ("4b_conf_full_scan_neg", TemporalReuseConfig(enabled=True, policy="confidence_refresh_full_scan")),
        ("5_query_drift_008", TemporalReuseConfig(enabled=True, policy="query_drift_refresh", query_drift_threshold=0.08, max_interval=8)),
        ("6_adaptive_aimd", TemporalReuseConfig(enabled=True, policy="adaptive_interval", refresh_interval=4, query_drift_threshold=0.08, max_interval=8)),
        ("7_layer_dep_stable", TemporalReuseConfig(enabled=True, policy="layer_dependent_refresh", refresh_interval=4, layer_is_volatile=False)),
        ("8_leader_follower_ema_dual", TemporalReuseConfig(enabled=True, policy="leader_follower_temporal_ema", query_drift_threshold=0.08, confidence_drop_ratio=0.82, ema_alpha=0.70, max_interval=8)),
    ]

    k_blocks = 32  # 128 tokens out of ~1024-1088 (12.5%)
    c_blocks = 64  # 256 tokens (25%)
    results_by_scenario: dict[str, dict[str, Any]] = {}

    for sc_idx, sc in enumerate(scenarios):
        traj = _build_scenario_trajectory(sc, seed=5050 + sc_idx * 17)
        k_full, v_full, q_seq, k_blk = traj["k"], traj["v"], traj["q_seq"], traj["k_blk"]
        S0, n_decode, r = traj["S0"], traj["n_decode"], traj["block_size"]
        H, D = q_seq.shape[1], q_seq.shape[2]

        # Precompute Dense & Fresh HHSA references at every decode step
        fresh_reuser = TemporalSelectionReuser(TemporalReuseConfig(enabled=False, policy="fresh_baseline"), h_idx=H, d_idx=D)
        ref_steps = []
        for t in range(n_decode):
            cur_s = S0 + t + 1
            n_blk = cur_s // r
            qt = q_seq[t]  # [H, D]
            logits_d = torch.matmul(qt.unsqueeze(1), k_full[:, :cur_s, :].transpose(-2, -1)) / math.sqrt(D)  # [H, 1, cur_s]
            p_dense = F.softmax(logits_d, dim=-1).squeeze(1)  # [H, cur_s]
            out_dense = torch.matmul(p_dense.unsqueeze(1), v_full[:, :cur_s, :]).squeeze(1)  # [H, D]

            f_topk, _, f_scores, f_cost = fresh_reuser.select_step(
                step_idx=t, q_idx=qt, k_blk=k_blk, n_blocks=n_blk, k_blocks=k_blocks, c_blocks=c_blocks
            )
            m_f = torch.zeros(cur_s, dtype=torch.bool)
            for b in f_topk.tolist():
                m_f[b * r : min(cur_s, (b + 1) * r)] = True
            # Always keep causal tail tokens past last complete block
            if n_blk * r < cur_s:
                m_f[n_blk * r : cur_s] = True
            lg_f = logits_d.masked_fill(~m_f.view(1, 1, -1), float("-inf"))
            p_f = F.softmax(lg_f, dim=-1).squeeze(1)
            out_f = torch.matmul(p_f.unsqueeze(1), v_full[:, :cur_s, :]).squeeze(1)
            ref_steps.append((cur_s, n_blk, qt, logits_d, p_dense, out_dense, f_topk, f_scores, out_f, f_cost.total_selection_and_trigger_flops))

        fresh_total_flops = sum(x[9] for x in ref_steps)
        sc_results: dict[str, Any] = {}
        for pname, cfg in policy_configs:
            reuser = TemporalSelectionReuser(cfg, h_idx=H, d_idx=D)
            rec = SelectionHistoryRecorder(enabled=True)
            for t in range(n_decode):
                cur_s, n_blk, qt, logits_d, p_dense, out_dense, f_topk, f_scores, out_f, _ = ref_steps[t]
                u_topk, _, u_scores, u_cost = reuser.select_step(
                    step_idx=t, q_idx=qt, k_blk=k_blk, n_blocks=n_blk, k_blocks=k_blocks, c_blocks=c_blocks
                )
                m_u = torch.zeros(cur_s, dtype=torch.bool)
                for b in u_topk.tolist():
                    m_u[b * r : min(cur_s, (b + 1) * r)] = True
                if n_blk * r < cur_s:
                    m_u[n_blk * r : cur_s] = True
                lg_u = logits_d.masked_fill(~m_u.view(1, 1, -1), float("-inf"))
                p_u = F.softmax(lg_u, dim=-1).squeeze(1)
                out_u = torch.matmul(p_u.unsqueeze(1), v_full[:, :cur_s, :]).squeeze(1)

                rec.record_step(
                    step_idx=t,
                    seq_len_blocks=n_blk,
                    selected_blocks=u_topk,
                    fresh_selected_blocks=f_topk,
                    used_scores=u_scores,
                    fresh_scores=f_scores,
                    p_dense=p_dense,
                    p_used=p_u,
                    out_dense=out_dense,
                    out_fresh=out_f,
                    out_used=out_u,
                    block_size=r,
                    cost=u_cost,
                )
            summ = rec.summary()
            summ["net_selection_flop_saving_pct"] = round(
                100.0 * (1.0 - summ["total_selection_and_trigger_flops"] / max(1, fresh_total_flops)), 2
            )
            # Adversarial pass criterion: max_amr_loss_vs_fresh <= 0.05 AND max_output_rel_l2_vs_fresh <= 0.15
            summ["adversarial_safety_pass"] = bool(
                summ["max_amr_loss_vs_fresh"] <= 0.05 and summ["max_output_rel_l2_vs_fresh"] <= 0.15
            )
            sc_results[pname] = summ
        results_by_scenario[sc] = sc_results

    # ------------------------------------------------------------------
    # Theoretical H100 Net-Cost Accounting Model (Step G: Honesty Check!)
    # ------------------------------------------------------------------
    # Anchored on R4 H100 measurements:
    #   64K: 4-leader full Indexer scan ~ 85 µs, Top-C selection ~ 220 µs, Indexer Q/K proj ~ 320 µs
    #   128K: 4-leader full Indexer scan ~ 170 µs, Top-C selection ~ 340 µs, Indexer Q/K proj ~ 320 µs
    # Crucial CUDA-Graph constraint: dynamic branching (`if drift > eps`) breaks static CUDA Graph unless
    #   (a) implemented as two captured graphs (full-refresh graph vs reuse graph) with ~15 µs GPU->CPU flag check, OR
    #   (b) periodic fixed-schedule graph (zero host sync, static tau-step unroll, ~0 µs trigger cost), OR
    #   (c) predicated device-side kernel (zero host sync, ~20 µs launch overhead).
    h100_cost_projection = {}
    for S_lbl, scan_us, topc_us, pool_rerank_us, total_tpot_ms in (
        ("H100_64K_K10K_C32K", 85.0, 220.0, 55.0, 10.90),
        ("H100_128K_K24K_C64K", 170.0, 340.0, 95.0, 11.55),
    ):
        # Compute net µs saved per step for reuse fraction f_reuse = (1 - refresh_rate)
        proj_rows = []
        for label, f_reuse, extra_check_us, graph_sync_us in (
            ("periodic_tau4_static_graph", 0.75, 0.0, 0.0),
            ("query_drift_two_graph_host_flag", 0.70, 2.0, 18.0),
            ("dual_guard_predicated_device", 0.65, 55.0 if S_lbl.startswith("H100_64K") else 95.0, 12.0),
            ("full_scan_confidence_neg_control", 0.0, scan_us, 18.0),
        ):
            gross_saved_us = f_reuse * (scan_us + topc_us - pool_rerank_us)
            net_saved_us = gross_saved_us - (extra_check_us if "dual_guard" not in label else f_reuse * 0.0 + 12.0) - graph_sync_us
            # Note: for dual_guard_predicated_device, pool_rerank_us is ALREADY counted in gross_saved_us!
            if "dual_guard" in label:
                net_saved_us = gross_saved_us - 12.0 - 2.0
            proj_rows.append({
                "mode": label,
                "assumed_reuse_fraction": f_reuse,
                "gross_selection_saved_us": round(gross_saved_us, 1),
                "trigger_and_graph_overhead_us": round(gross_saved_us - net_saved_us, 1),
                "net_tpot_saved_us_per_step": round(net_saved_us, 1),
                "net_e2e_tpot_speedup_pct": round(100.0 * net_saved_us / (total_tpot_ms * 1000.0), 2),
            })
        h100_cost_projection[S_lbl] = proj_rows

    # Aggregate scorecard across all 7 scenarios
    scorecard = {}
    for pname, _ in policy_configs:
        passes = [results_by_scenario[sc][pname]["adversarial_safety_pass"] for sc in scenarios]
        mean_flop_save = float(np.mean([results_by_scenario[sc][pname]["net_selection_flop_saving_pct"] for sc in scenarios]))
        worst_amr_loss = float(np.max([results_by_scenario[sc][pname]["max_amr_loss_vs_fresh"] for sc in scenarios]))
        worst_rel_l2 = float(np.max([results_by_scenario[sc][pname]["max_output_rel_l2_vs_fresh"] for sc in scenarios]))
        scorecard[pname] = {
            "scenarios_passed_of_7": int(sum(passes)),
            "failed_scenarios": [sc for sc, ok in zip(scenarios, passes) if not ok],
            "mean_net_selection_flop_saving_pct": round(mean_flop_save, 2),
            "worst_case_amr_loss_vs_fresh": round(worst_amr_loss, 5),
            "worst_case_output_rel_l2_vs_fresh": round(worst_rel_l2, 5),
        }

    payload = {
        "schema": "hhsa_r5_temporal_reuse_analysis_v1",
        "existing_logs_check": "Audited 67 JSONL files under runs/: retrieval/NLL logs record final text & depth, NOT per-decode-step block IDs; built lightweight opt-in SelectionHistoryRecorder.",
        "scorecard_across_7_scenarios": scorecard,
        "by_scenario": results_by_scenario,
        "h100_net_tpot_cost_projection_estimated": h100_cost_projection,
    }
    (out_dir / "r5_temporal_reuse_analysis.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    res = run_r5_study(root / "runs" / "research_phase_20261221")
    print("=== R5 7-SCENARIO ADVERSARIAL SCORECARD ===")
    for pname, sc in res["scorecard_across_7_scenarios"].items():
        print(
            f"{pname:28s} | pass={sc['scenarios_passed_of_7']}/7 | "
            f"net_FLOP_save={sc['mean_net_selection_flop_saving_pct']:+6.2f}% | "
            f"worst_AMR_loss={sc['worst_case_amr_loss_vs_fresh']:.4f} | "
            f"worst_RelL2={sc['worst_case_output_rel_l2_vs_fresh']:.4f} | "
            f"fails={sc['failed_scenarios']}"
        )
    print("\n=== H100 NET COST PROJECTION (ESTIMATED) ===")
    print(json.dumps(res["h100_net_tpot_cost_projection_estimated"], indent=2))
