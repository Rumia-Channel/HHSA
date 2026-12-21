"""Generate all 5 self-contained, publication-quality Matplotlib figures for R1–R5.

Run with system `python3` (which has matplotlib + numpy) reading the reproducible JSON outputs
from `runs/research_phase_20261221/`. Every figure is self-contained: title, dataset/model
provenance, axis units, baseline comparisons, and explicit measured vs estimated labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_all(data_dir: Path) -> list[Path]:
    fig_dir = data_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    # ------------------------------------------------------------------
    # Figure 1: R1 — Attention Budget Scaling Law + Layer AMR vs Knockout
    # ------------------------------------------------------------------
    r1 = json.loads((data_dir / "r1_scaling_analysis.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)
    ax = axes[0]
    s_obs = np.array([16384, 32768, 65536, 131072], dtype=float)
    s_dense = np.linspace(16384, 262144, 250)
    bu = r1["brackets_uniform_no_clamp"]
    ba = r1["brackets_best_incl_adaptive_no_clamp"]

    u_hi = [bu[str(int(L))]["observed_min_k_screening_pass"] for L in s_obs]
    u_lo = [bu[str(int(L))]["highest_tested_k_screening_fail_below"] or 0 for L in s_obs]
    for L, lo, hi in zip(s_obs, u_lo, u_hi):
        ax.plot([L / 1024, L / 1024], [lo / 1024, hi / 1024], color="#1f77b4", lw=4.0, alpha=0.35)
    ax.scatter(s_obs / 1024, [x / 1024 for x in u_hi], color="#1f77b4", s=75, zorder=5,
               label="Uniform K: observed min Screening PASS (upper bound; bars = grid censoring)")

    str_s = [L for L in s_obs if bu[str(int(L))]["observed_min_k_strict_pass"] is not None]
    str_k = [bu[str(int(L))]["observed_min_k_strict_pass"] for L in str_s]
    ax.scatter([x / 1024 for x in str_s], [y / 1024 for y in str_k], marker="D", facecolors="none",
               edgecolors="#d62728", s=115, lw=2.0, zorder=6,
               label="Uniform K: verified Strict PASS (16K–64K; 128K Strict NOT YET MET)")

    a_hi = [ba[str(int(L))]["observed_min_k_screening_pass"] for L in s_obs]
    ax.scatter(s_obs / 1024, [x / 1024 for x in a_hi], marker="^", color="#2ca02c", s=85, zorder=6,
               label="Best incl. Manual Adaptive mean K (64K Strict=10.2K, 128K Screen=24.6K)")

    fits = r1["fits_uniform_screening_upper_bound"]
    p_log, p_sqrt, p_pow, p_lin = (
        fits["H2_log"]["params"], fits["H3_sqrt"]["params"],
        fits["H4_power"]["params"], fits["H5_linear"]["params"],
    )
    ax.plot(s_dense / 1024, (p_log[0] * np.log2(s_dense) + p_log[1]) / 1024, "--", color="#9467bd", lw=1.4,
            label=f"H2 Log (R²={fits['H2_log']['r2']:.3f}, fwd err {fits['H2_log']['forward_extrap_rel_error']*100:+.0f}%)")
    ax.plot(s_dense / 1024, (p_sqrt[0] * np.sqrt(s_dense) + p_sqrt[1]) / 1024, "-.", color="#ff7f0e", lw=1.6,
            label=f"H3 Sqrt (R²={fits['H3_sqrt']['r2']:.3f}, fwd err {fits['H3_sqrt']['forward_extrap_rel_error']*100:+.0f}%)")
    ax.plot(s_dense / 1024, (p_pow[0] * np.power(s_dense, p_pow[1])) / 1024, "-", color="#1f77b4", lw=1.8,
            label=f"H4 Power S^{p_pow[1]:.2f} (R²={fits['H4_power']['r2']:.3f})")
    ax.plot(s_dense / 1024, (p_lin[0] * s_dense + p_lin[1]) / 1024, ":", color="#444444", lw=1.8,
            label=f"H5 Linear (R²={fits['H5_linear']['r2']:.3f}, fwd err {fits['H5_linear']['forward_extrap_rel_error']*100:+.0f}%)")
    ax.axvspan(131.072, 265, color="#eeeeee", alpha=0.7)
    ax.text(198, 56, "Unverified\nExtrapolation\n(>128K)", ha="center", va="center", fontsize=8.5, color="#555", style="italic")
    ax.set_xlabel("Context Length S (K tokens)")
    ax.set_ylabel("Minimum Passing Attention Budget K (K tokens)")
    ax.set_title("R1-A: Qwen3.5-9B Attention Budget Scaling vs Context Length\n(PG-19 dev: n=9 books @16K–64K, n=4 @128K; H1 const falsified)")
    ax.set_xlim(8, 266)
    ax.set_ylim(0, 74)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.2, loc="upper left")

    ax2 = axes[1]
    layers = [3, 7, 11, 15, 19, 23, 27, 31]
    x = np.arange(len(layers))
    w = 0.36
    b64 = r1["layer_oracle_amr_and_knockout"]["cases"]["book001_64k"]["per_layer"]
    b128 = r1["layer_oracle_amr_and_knockout"]["cases"]["book002_128k"]["per_layer"]
    amr64 = [b64[str(l)]["amr_grid"][b64[str(l)]["k_grid"].index(8192)] for l in layers]
    amr128 = [b128[str(l)]["amr_grid"][b128[str(l)]["k_grid"].index(8192)] for l in layers]
    ko64 = [-float(b64[str(l)]["knockout_gain_dnll"]) for l in layers]
    ko128 = [-float(b128[str(l)]["knockout_gain_dnll"]) for l in layers]
    ax2.bar(x - w / 2, amr64, width=w, color="#4c78a8", alpha=0.82, label="Oracle AMR@8K (64K book001)")
    ax2.bar(x + w / 2, amr128, width=w, color="#72b7b2", alpha=0.82, label="Oracle AMR@8K (128K book002)")
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Oracle Attention Mass Recall at K=8,192 (fraction)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"L{l}" for l in layers])
    ax2.set_xlabel("Qwen3.5-9B Full-Attention Layer (8 of 32 layers)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2r = ax2.twinx()
    ax2r.plot(x, ko64, "o-", color="#d62728", lw=2.0, label="Knockout ΔNLL Relief (64K book001)")
    ax2r.plot(x, ko128, "s--", color="#ff7f0e", lw=2.0, label="Knockout ΔNLL Relief (128K book002)")
    ax2r.set_ylabel("Single-Layer Dense Knockout ΔNLL Relief (nats/tok)")
    ax2r.set_ylim(-0.02, 0.46)
    ax2.set_title("R1-B: Layer-Wise AMR vs Downstream Knockout Sensitivity\n(L31 has lowest AMR@8K=0.521 yet near-zero knockout relief)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    p1 = fig_dir / "r1_scaling_law_and_layer_amr.png"
    fig.savefig(p1)
    plt.close(fig)
    outputs.append(p1)

    # ------------------------------------------------------------------
    # Figure 2: R2 — Proxy Correlation + Coupled Joint (K,C) Pareto & Method Comparison
    # ------------------------------------------------------------------
    r2 = json.loads((data_dir / "r2_optimization_analysis.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=160)
    ax = axes[0]
    pcorr = r2["r2_1_tiny_lm_proxy_validation"]["proxy_correlations_vs_unseen_val_dnll"]
    pkeys = ["entropy_norm", "value_aware_err", "output_rel_l2", "one_minus_amr", "kl_div"]
    plbls = ["Attn Entropy\n(fails)", "Value-Aware\nResidual", "Output\nRel-L2", "1 - AMR\n(Mass Loss)", "KL(p_s||p_d)"]
    rhos = [pcorr[k]["spearman_rho_vs_unseen_val_dnll"] for k in pkeys]
    taus = [pcorr[k]["kendall_tau_vs_unseen_val_dnll"] for k in pkeys]
    xx = np.arange(len(pkeys))
    ax.bar(xx - 0.18, rhos, width=0.35, color="#4c78a8", label="Spearman ρ (cal_train proxy vs unseen cal_val ΔNLL)")
    ax.bar(xx + 0.18, taus, width=0.35, color="#f58518", label="Kendall τ (cal_train proxy vs unseen cal_val ΔNLL)")
    ax.axhline(0.0, color="#333", lw=0.8)
    ax.set_xticks(xx)
    ax.set_xticklabels(plbls, fontsize=8.5)
    ax.set_ylabel("Rank Correlation with Unseen Downstream ΔNLL")
    ax.set_ylim(-0.15, 0.65)
    ax.set_title("R2-A: Proxy Rank Correlation on Trained Tiny LM\n(Strictly internal train_corpus_v2 split; dev/test untouched)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.0, loc="upper left")

    ax2 = axes[1]
    methods = r2["r2_2_coupled_joint_optimization_qwen64"]["methods"]
    pareto = r2["r2_2_coupled_joint_optimization_qwen64"]["pareto_sweep"]
    ax2.plot([r["estimated_attn_sel_latency_us"] for r in pareto], [r["total_error"] for r in pareto],
             "o-", color="#1f77b4", lw=2.0, label="Coupled Joint (K,C) DP Pareto Frontier (B_K=32K..164K)")
    colors = ["#7f7f7f", "#d62728", "#ff7f0e", "#9467bd", "#2ca02c", "#17becf", "#8c564b", "#e377c2"]
    markers = ["s", "X", "^", "v", "D", "*", "P", "h"]
    short_names = {
        "uniform_k8192_c32768": "Uniform K8K/C32K (+156% gap)",
        "manual_adaptive_64k_strict": "Manual Adaptive 64K (+47% gap)",
        "marginal_gain_greedy_fixed_c32k": "Greedy fixed-C (+23% gap)",
        "separable_dp_fixed_c32k": "Separable DP fixed-C (+23% gap)",
        "coupled_joint_dp": "Coupled Joint (K,C) DP (0.0% gap, 6ms)",
        "coupled_joint_milp": "Coupled Joint (K,C) MILP (0.0% gap, 17ms)",
        "latency_aware_joint_dp_700us": "Latency-Capped Joint DP (<=700µs)",
        "traffic_capped_joint_dp_c64k": "Traffic-Capped Joint DP (C<=64K)",
    }
    for i, m in enumerate(methods):
        ax2.scatter(m["total_latency_us"], m["total_error"], color=colors[i % len(colors)],
                    marker=markers[i % len(markers)], s=95, zorder=6, label=short_names.get(m["method"], m["method"]))
    ax2.set_xlabel("Estimated 8-Layer Full-Attention + Selection Latency (µs, analytical H100 Split-K=16)")
    ax2.set_ylabel("Sensitivity-Weighted Total Layer Error (lower is better)")
    ax2.set_title("R2-B: Coupled Joint (K,C) Optimization vs Independent Baselines\n(Qwen3.5-9B 8-layer 64K surface; Coupled DP matches MILP to 0.000000)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.0, loc="upper right")
    fig.tight_layout()
    p2 = fig_dir / "r2_proxy_validation_and_pareto.png"
    fig.savefig(p2)
    plt.close(fig)
    outputs.append(p2)

    # ------------------------------------------------------------------
    # Figure 3: R3 — Sparsity x Quantization Matrix + Bound Tightness + 8-Layer Propagation
    # ------------------------------------------------------------------
    r3 = json.loads((data_dir / "r3_interaction_analysis.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)
    ax = axes[0]
    dists = list(r3["distributions"].keys())
    short_d = ["Gaussian", "Student-t\n(heavy tail)", "50x Key\nOutliers", "Low-Ent\nNeedle", "High-Ent\nDiffuse", "Near-Tie\nTop-K", "Extreme\n||V||"]
    x = np.arange(len(dists))
    w = 0.20
    arms_plot = [
        ("R3-B2_dense_k4v4", "Dense + K4V4 (quant only)", "#72b7b2"),
        ("R3-C_hhsa_bf16_bf16idx", "HHSA BF16 + BF16Idx (sparse only)", "#4c78a8"),
        ("R3-F_hhsa_k8v4_int8idx", "HHSA K8V4 + INT8Idx (primary)", "#f58518"),
        ("R3-H_hhsa_k4v4_int8idx", "HHSA K4V4 + INT8Idx (aggressive)", "#e45756"),
    ]
    for i, (akey, lbl, col) in enumerate(arms_plot):
        vals = [r3["distributions"][d]["mean_rel_l2"][akey] for d in dists]
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(short_d, fontsize=8.0)
    ax.set_ylim(0, 3.25)
    ax.set_ylabel("Mean Attention Output Relative L2 Error vs FP32 Dense")
    ax.set_title("R3-A: Sparsity vs KV/Indexer Quantization Error Across 7 Distributions\n(S=1024, K=128; V4 dominates sharp needle, sparsity dominates diffuse)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.6, loc="upper left")

    ax2 = axes[1]
    prop = r3["cross_layer_8layer_propagation_outliers"]
    ly = [p["layer"] for p in prop]
    ax2.plot(ly, [p["hhsa_bf16_rel_l2"] for p in prop], "o-", color="#4c78a8", lw=2.0, label="HHSA BF16 + BF16Idx")
    ax2.plot(ly, [p["hhsa_k8v4_int8_rel_l2"] for p in prop], "s--", color="#f58518", lw=2.0, label="HHSA K8V4 + INT8Idx")
    ax2.plot(ly, [p["hhsa_k4v4_int8_rel_l2"] for p in prop], "^:", color="#e45756", lw=2.0, label="HHSA K4V4 + INT8Idx")
    ax2.set_xlabel("Full-Attention Layer Depth (with LayerNorm + residual α=0.35, 25x outliers)")
    ax2.set_ylabel("Hidden-State Relative L2 Divergence vs Dense FP32")
    ax2.set_title("R3-B: 8-Layer Cross-Layer Propagation & Theoretical Bound Tightness\n(Sub-linear growth over depth; worst-case triangle bound is 5x–240x loose)")
    ax2.set_xticks(ly)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.2, loc="upper left")
    # Annotate tightness summary box
    t_needle = r3["distributions"]["low_entropy_needle"]["theoretical_bound_tightness_k8v4_int8"]
    t_diff = r3["distributions"]["high_entropy_diffuse"]["theoretical_bound_tightness_k8v4_int8"]
    t_ext = r3["distributions"]["extreme_value_norms"]["theoretical_bound_tightness_k8v4_int8"]
    ax2.text(
        0.97, 0.08,
        f"Triangle Bound Tightness (Emp/Bound):\n• Needle: {t_needle:.3f} (~4.5x loose)\n• Diffuse: {t_diff:.3f} (~28x loose)\n• Extreme V: {t_ext:.4f} (~244x loose)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff8e7", edgecolor="#d4a017", alpha=0.92),
    )
    fig.tight_layout()
    p3 = fig_dir / "r3_quant_sparsity_interaction.png"
    fig.savefig(p3)
    plt.close(fig)
    outputs.append(p3)

    # ------------------------------------------------------------------
    # Figure 4: R4 — H100 Dense Crossover Curve & Amdahl/Peak-VRAM Scenarios
    # ------------------------------------------------------------------
    r4 = json.loads((data_dir / "r4_crossover_analysis.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)
    ax = axes[0]
    sw = r4["crossover_sweep_k_15_6pct_S"]
    sk = [r["seq_len"] / 1024.0 for r in sw]
    ax.plot(sk, [r["dense_bf16_ms"] for r in sw], "k-o", lw=2.2, label="Dense BF16 Split-K=16 (measured 64K/128K + calibrated)")
    ax.plot(sk, [r["hhsa_bf16_bf16idx_ms"] for r in sw], "--s", color="#1f77b4", lw=2.0, label="HHSA BF16 + BF16Idx (K=15.6% S; measured 64K/128K)")
    ax.plot(sk, [r["hhsa_k8v4_bf16idx_ms"] for r in sw], "-.^", color="#ff7f0e", lw=2.0, label="HHSA K8V4 + BF16Idx (analytical H100 est ±20%)")
    ax.plot(sk, [r["hhsa_k8v4_int8idx_ms"] for r in sw], "-D", color="#2ca02c", lw=2.2, label="HHSA K8V4 + INT8Idx (analytical H100 est ±20%)")
    # Plot actual H100 measured points
    ax.scatter([64, 128], [10.8994, 11.5472], color="#d62728", s=95, zorder=7, label="Measured H100 HHSA BF16 (64K Strict=10.90ms, 128K 24K=11.55ms)")
    ax.axhline(9.051, color="#888", ls=":", lw=1.2, label="Non-Attention Backbone Floor (9.05 ms @ B=1 BF16)")
    ax.set_xlabel("Context Length S (K tokens)")
    ax.set_ylabel("Decode TPOT (ms/token, CUDA Graph, H100 SXM5, B=1)")
    ax.set_title("R4-A: H100 Dense Crossover & K8V4+INT8 Projection\n(64K gap = +196 µs; 128K max K for BF16 speedup = 48.3K)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.1, loc="upper left")

    ax2 = axes[1]
    scens = r4["answers_8_questions"]["Q6_Q7_Q8_amdahl_and_vram_scenarios"]
    slbls = [
        "Primary B=1\nBF16 64K", "Primary B=1\nBF16 128K", "Chunked B=1\nBF16 128K",
        "W4A16+Chunk\nB=1 128K", "Batched B=8\nChunk 128K", "Batched B=16\nChunk 64K",
        "Long 256K\nChunk B=1", "Gemma4 12B\nQ4 128K",
    ]
    xx = np.arange(len(scens))
    vram_red = [s["est_total_vram_reduction_k8v4_pct"] for s in scens]
    amdahl_x = [s["amdahl_theoretical_max_tpot_speedup_x"] for s in scens]
    cols = ["#d62728" if s["is_primary_contract"] else "#4c78a8" for s in scens]
    ax2.bar(xx, vram_red, color=cols, alpha=0.85, label="Est. Total Peak VRAM Reduction via K8V4 (%) [red = Primary B=1]")
    ax2.set_ylabel("Estimated Total Peak VRAM Reduction via K8V4 (%)")
    ax2.set_xticks(xx)
    ax2.set_xticklabels(slbls, fontsize=7.5)
    ax2.set_ylim(0, 46)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2r = ax2.twinx()
    ax2r.plot(xx, amdahl_x, "o-", color="#ff7f0e", lw=2.2, label="Amdahl Theoretical Max TPOT Speedup (x)")
    ax2r.set_ylabel("Amdahl Max Decode TPOT Speedup (x, infinite attn speedup)")
    ax2r.set_ylim(0.8, 4.9)
    ax2.set_title("R4-B: Amdahl TPOT Ceiling & Peak VRAM Floor (Verified H_kv=4)\n(Primary B=1 unchunked BF16 caps VRAM cut at 4.6–6.8%; B>=8/W4A16 unlocks 23–38%)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7.3, loc="upper left")
    fig.tight_layout()
    p4 = fig_dir / "r4_dense_crossover_and_amdahl.png"
    fig.savefig(p4)
    plt.close(fig)
    outputs.append(p4)

    # ------------------------------------------------------------------
    # Figure 5: R5 — Temporal Selection Reuse 7-Scenario Adversarial Falsification & Net H100 Overhead
    # ------------------------------------------------------------------
    r5 = json.loads((data_dir / "r5_temporal_reuse_analysis.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)
    ax = axes[0]
    sc = r5["scorecard_across_7_scenarios"]
    porder = [
        ("0_fresh_baseline", "Fresh Baseline\n(0% save)"),
        ("1_previous_reuse", "Prev Reuse\n(1/7 pass)"),
        ("2_periodic_full_tau4", "Periodic τ=4\n(3/7 pass)"),
        ("4a_conf_pool_only", "Pool Conf.\n(6/7 pass)"),
        ("4b_conf_full_scan_neg", "Full-Scan Conf.\n(0% save!)"),
        ("5_query_drift_008", "Query Drift\n(7/7 PASS)"),
        ("6_adaptive_aimd", "Adaptive AIMD\n(7/7 PASS)"),
        ("8_leader_follower_ema_dual", "EMA Dual\n(5/7 pass)"),
    ]
    xs = [sc[k]["mean_net_selection_flop_saving_pct"] for k, _ in porder]
    ys = [sc[k]["worst_case_output_rel_l2_vs_fresh"] for k, _ in porder]
    cs = ["#2ca02c" if sc[k]["scenarios_passed_of_7"] == 7 and sc[k]["mean_net_selection_flop_saving_pct"] > 0
          else ("#4c78a8" if sc[k]["scenarios_passed_of_7"] == 7 else "#d62728") for k, _ in porder]
    ax.scatter(xs, ys, c=cs, s=130, edgecolors="black", zorder=5)
    # Explicit non-overlapping label positions for every policy point in R5-A
    label_offsets = {
        "0_fresh_baseline": (6.0, 0.28),
        "4b_conf_full_scan_neg": (6.0, -0.02),
        "1_previous_reuse": (-22.0, -0.22),
        "2_periodic_full_tau4": (-24.0, -0.06),
        "4a_conf_pool_only": (6.0, 0.04),
        "5_query_drift_008": (9.0, 0.05),
        "6_adaptive_aimd": (-24.0, 0.23),
        "8_leader_follower_ema_dual": (9.0, 0.14),
    }
    for (k, lbl), xv, yv in zip(porder, xs, ys):
        dx, dy = label_offsets[k]
        ax.annotate(lbl, (xv, yv), xytext=(xv + dx, yv + dy), fontsize=7.5,
                    arrowprops=dict(arrowstyle="-", color="#666", lw=0.75))
    ax.axhline(0.15, color="#2ca02c", ls="--", lw=1.2, label="Adversarial Safety Cap (worst Rel-L2 <= 0.15)")
    ax.set_xlabel("Mean Net Selection FLOP Saving vs Fresh Indexer (%, after trigger cost)")
    ax.set_ylabel("Worst-Case Output Rel-L2 Error Across 7 Adversarial Scenarios")
    ax.set_title("R5-A: 7-Mode Adversarial Falsification of Temporal Reuse Policies\n(Only O(D) Query-Drift & AIMD pass 7/7 with +61–64% net FLOP savings)", fontsize=10.5)
    ax.set_xlim(-6, 108)
    ax.set_ylim(-0.14, 1.94)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper left")

    ax2 = axes[1]
    h64 = r5["h100_net_tpot_cost_projection_estimated"]["H100_64K_K10K_C32K"]
    h128 = r5["h100_net_tpot_cost_projection_estimated"]["H100_128K_K24K_C64K"]
    mlbls = ["Periodic τ=4\nStatic Graph\n(UNSAFE 3/7)", "Query Drift\nTwo-Graph\n(SAFE 7/7)", "Dual Guard\nPredicated\n(Device)", "Full-Scan Conf.\nNeg. Control\n(SLOWDOWN!)"]
    xx = np.arange(len(mlbls))
    w = 0.35
    ax2.bar(xx - w / 2, [x["net_tpot_saved_us_per_step"] for x in h64], width=w, color="#4c78a8", label="H100 64K (K=10K, C=32K; gap to Dense = 196 µs)")
    ax2.bar(xx + w / 2, [x["net_tpot_saved_us_per_step"] for x in h128], width=w, color="#f58518", label="H100 128K (K=24K, C=64K)")
    ax2.axhline(0.0, color="#333", lw=0.9)
    ax2.axhline(196.4, color="#d62728", ls=":", lw=1.4, label="64K Dense-Crossover Gap (+196.4 µs)")
    ax2.set_xticks(xx)
    ax2.set_xticklabels(mlbls, fontsize=8.0)
    ax2.set_ylabel("Estimated Net Decode TPOT Saved (µs/step, after trigger & sync cost)")
    ax2.set_title("R5-B: Estimated H100 Net TPOT Saving After Trigger/Graph Overhead\n(1.4–2.3% E2E gain, closes ~79% of 64K gap; full-scan check loses time)", fontsize=10.5)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=7.4, loc="lower left")
    fig.tight_layout()
    p5 = fig_dir / "r5_temporal_reuse_falsification.png"
    fig.savefig(p5)
    plt.close(fig)
    outputs.append(p5)

    return outputs


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    outs = plot_all(root / "runs" / "research_phase_20261221")
    for p in outs:
        print("WROTE FIGURE:", p, f"({p.stat().st_size // 1024} KiB)")
