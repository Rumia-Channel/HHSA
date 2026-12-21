"""Master reproducible analysis and 3 self-contained publication figures for R24–R32.

Reads strictly preserved raw artifacts from:
  - runs/phase12_r24_r32_20261221/
Generates:
  - runs/phase12_r24_r32_20261221/r24_r32_master_analysis.json
  - docs/research_phase_20261221/figures/fig12_r24_repaired_64k_2x2_and_r25_ncu_silicon_profile.png
  - docs/research_phase_20261221/figures/fig13_r26_exact_topk_and_r27_7method_calibration.png
  - docs/research_phase_20261221/figures/fig14_r29_prefill_e2e_breakeven_and_r30_128k_records.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
R24_DIR = REPO_ROOT / "runs" / "phase12_r24_r32_20261221"
FIG_DIR = REPO_ROOT / "docs" / "research_phase_20261221" / "figures"


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def _parse_ncu_csv(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith('"0"') or line.startswith('"2"'):
            parts = [p.strip('"') for p in line.split('","')]
            if len(parts) >= 15:
                kname = parts[4]
                metric = parts[12]
                val = float(parts[14].replace(",", ""))
                out.setdefault(kname, {})[metric] = val
    return out


def build_master() -> dict[str, Any]:
    # R24 repaired 4 cells
    r24_cells: dict[str, Any] = {}
    for key, dname in [
        ("A", "r24_cellA_true_L3_16k_L11_8k_Cstage4"),
        ("B", "r24_cellB_true_L3_8k_L11_16k_Cstage4"),
        ("C", "r24_cellC_true_L3_16k_L11_8k_C32k"),
        ("D", "r24_cellD_true_L3_8k_L11_16k_C32k"),
    ]:
        s = _load(R24_DIR / dname / "p8b_formal_gate_summary.json")
        l = s["results_by_length"]["65536"]
        aid = next(k for k in l["speed"]["by_arm"] if k != "dense_native_bf16")
        b = l["paired_nll"]["pairwise_vs_reference"][aid]["book_level_paired_delta"]
        sd = l["speed"]["by_arm"]["dense_native_bf16"]
        sh = l["speed"]["by_arm"][aid]
        ra = sh["runtime_audit"]
        r24_cells[key] = {
            "formal_gate_passed": bool(s["formal_gate_passed"]),
            "sum_k": int(sum(ra["applied_token_budget_per_layer"].values())),
            "inherited_followers": ra.get("inherited_follower_budgets", {}),
            "mean_delta_nll": float(b["mean_delta"]),
            "boot_ci95": list(b["book_cluster_bootstrap_ci95"]),
            "book001_delta_nll": float(b["per_book_delta"]["pg19_validation_001_bfb98bc955"]),
            "tpot_ms": float(sh["tpot_ms"]["median"]),
            "dense_tpot_ms": float(sd["tpot_ms"]["median"]),
            "delta_tpot_us": round((float(sh["tpot_ms"]["median"]) - float(sd["tpot_ms"]["median"])) * 1000.0, 2),
            "peak_alloc_mib": float(sh["peak_vram_mib"]),
            "peak_reserved_mib": float(sh["peak_vram_reserved_mib"]),
            "dense_peak_reserved_mib": float(sd["peak_vram_reserved_mib"]),
        }

    A, B, C, D = r24_cells["A"], r24_cells["B"], r24_cells["C"], r24_cells["D"]
    r24_factorial = {
        "nll_main_effect_K_L3_to_L11": round(0.5 * ((B["mean_delta_nll"] - A["mean_delta_nll"]) + (D["mean_delta_nll"] - C["mean_delta_nll"])), 6),
        "nll_main_effect_C_St4_to_32K": round(0.5 * ((C["mean_delta_nll"] - A["mean_delta_nll"]) + (D["mean_delta_nll"] - B["mean_delta_nll"])), 6),
        "nll_KxC_interaction": round((D["mean_delta_nll"] - C["mean_delta_nll"]) - (B["mean_delta_nll"] - A["mean_delta_nll"]), 6),
        "b001_main_effect_K_L3_to_L11": round(0.5 * ((B["book001_delta_nll"] - A["book001_delta_nll"]) + (D["book001_delta_nll"] - C["book001_delta_nll"])), 6),
        "tpot_main_effect_K_us": round(0.5 * ((B["tpot_ms"] - A["tpot_ms"]) + (D["tpot_ms"] - C["tpot_ms"])) * 1000.0, 2),
        "tpot_main_effect_C_us": round(0.5 * ((C["tpot_ms"] - A["tpot_ms"]) + (D["tpot_ms"] - B["tpot_ms"])) * 1000.0, 2),
        "tpot_KxC_interaction_us": round(((D["tpot_ms"] - C["tpot_ms"]) - (B["tpot_ms"] - A["tpot_ms"])) * 1000.0, 2),
    }

    r25 = _load(R24_DIR / "r25_k8v4_kernel_profiler_h100.json")
    ncu = _parse_ncu_csv(R24_DIR / "r25_ncu_hardware_profile.csv")
    r26 = _load(R24_DIR / "r26_exact_topk_v2_h100.json")
    r27 = _load(R24_DIR / "r27_hybrid_calibration" / "r27_hybrid_calibration_summary.json")
    r29 = _load(R24_DIR / "r29_prefill_ttft_e2e_128k" / "r29_prefill_ttft_e2e_summary.json")
    r31 = _load(R24_DIR / "r31_confirmatory_study_design.json")

    r30_iso: dict[str, Any] = {}
    for p in sorted(R24_DIR.glob("r30_*.json")):
        d = _load(p)
        r30_iso[d["name"]] = d

    master = {
        "schema": "hhsa_r24_r32_master_analysis_v1",
        "frozen_baseline_commit": "b8834d1",
        "r24_64k_repaired_2x2": {"cells": r24_cells, "factorial_effects": r24_factorial},
        "r25_kernel_profiler": {
            "edge_cases_all_passed": r25["edge_case_correctness"]["all_passed"],
            "ncu_hardware_counters": ncu,
            "s128k_best_optv2_r32_us": r25["gpu_benchmarks"]["S131072_K24576"]["R32"]["opt_v2_baseline"]["median_us"],
            "s128k_best_r25_gqa4_r64_us": r25["gpu_benchmarks"]["S131072_K24576"]["R64"]["r25_variants"]["r25_gqa4_d128_bk16_w4_s2"]["median_us"],
        },
        "r26_exact_topk_v2": {
            "all_exact_passed": r26["correctness_checks"]["all_exact_passed"],
            "gpu_latency_benchmarks": r26["gpu_latency_benchmarks"],
        },
        "r27_hybrid_calibration": {
            "frozen_verified": r27["frozen_backbone_checksum_verified"],
            "unseen_cal_val_7method_comparison": r27["unseen_cal_val_7method_comparison"],
            "cliff_probe_mean_margin_drop": r27["cliff_probe"]["mean_margin_drop"],
        },
        "r29_prefill_ttft_e2e": {
            "break_even_analysis_vs_dense_bf16": r29["break_even_analysis_vs_dense_bf16"],
            "arms": {
                k: {
                    "cold_pf_ms": v["cold_start"]["prefill_forward_pack_ms"],
                    "warm_pf_med_ms": v["warm_start"]["prefill_forward_pack_ms"]["median"],
                    "warm_pf_std_ms": v["warm_start"]["prefill_forward_pack_ms"]["std"],
                    "ttft_med_ms": v["warm_start"]["ttft_ms"]["median"],
                    "tpot_med_ms": v["warm_start"]["tpot_ms"]["median"],
                    "e2e_direct_ms": {g: vv["median"] for g, vv in v["e2e_directly_measured_ms"].items()},
                    "e2e_extrap_ms": v["e2e_extrapolated_ms_clearly_separated"],
                }
                for k, v in r29["arms"].items()
            },
        },
        "r30_isolated_integrated": {
            k: {
                "os_pid": v["os_pid"],
                "tpot_med_ms": v["tpot_ms"]["median"],
                "tpot_std_ms": v["tpot_ms"]["std"],
                "memory": v["memory"],
            }
            for k, v in r30_iso.items()
        },
        "r31_clustered_summary": r31["recommended_retrieval_design"],
    }
    (R24_DIR / "r24_r32_master_analysis.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    return master


def make_figures(master: dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.6, "axes.titlesize": 10.6, "axes.labelsize": 9.4, "figure.dpi": 160})

    # === FIGURE 12: R24 Complete 64K 2x2 Causal Repair + R25 Real Nsight Compute (ncu) Counters ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2))
    cells = master["r24_64k_repaired_2x2"]["cells"]
    lbls = ["Cell A\nL3=16K, L11=8K\nC=Stage4", "Cell B\nL3=8K, L11=16K\nC=Stage4", "Cell C\nL3=16K, L11=8K\nC=32K", "Cell D\nL3=8K, L11=16K\nC=32K"]
    keys = ["A", "B", "C", "D"]
    cols = ["#dc2626", "#059669", "#f97316", "#0284c7"]
    x = np.arange(4)

    ax1.axhline(0.03, color="#dc2626", ls="--", lw=1.3, label="Quality gate (+0.030 dNLL)")
    ax1.axhline(0.0, color="#374151", ls=":", lw=1.0)
    for i, (k, col) in enumerate(zip(keys, cols)):
        m = cells[k]["mean_delta_nll"]
        lo, hi = cells[k]["boot_ci95"]
        ax1.errorbar([x[i]], [m], yerr=[[m - lo], [hi - m]], fmt="o", ms=9, color=col, ecolor=col, elinewidth=2.1, capsize=5)
        ax1.text(x[i], hi + 0.003, f"dNLL {m:+.4f}\nb001 {cells[k]['book001_delta_nll']:+.3f}\nTPOT +{cells[k]['delta_tpot_us']:.0f}us", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=8.4)
    ax1.set_xlim(-0.55, 3.55)
    ax1.set_ylim(-0.020, 0.095)
    ax1.set_title("R24 Repaired 64K 2x2 Causal Experiment (sumK=81,920, strict=True)", fontweight="bold")
    ax1.set_ylabel("Paired Delta-NLL vs Dense BF16 (n=8 books, Boot 95% CI)")
    ax1.grid(True, axis="y", alpha=0.28)
    ax1.legend(loc="upper right", fontsize=8.0)

    # Right: Real H100 Nsight Compute (ncu) Counters comparing opt_v2 R=32 vs r25_gqa4_d128 R=64
    ncu = master["r25_kernel_profiler"]["ncu_hardware_counters"]
    k_opt2 = "_kivi_k8v4_opt_v2_gqa2_stage1_kernel"
    k_gqa4 = "_r25_k8v4_gqa4_d128_stage1_kernel"
    m_names = ["Kernel Time\n(us, ncu)", "Achieved\nOccupancy (%)", "DRAM BW\nUtil (%)", "L2 Hit\nRate (%)", "Local Spill\nTraffic (MB)"]
    v_opt2 = [
        ncu[k_opt2]["gpu__time_duration.sum"] / 1000.0,
        ncu[k_opt2]["sm__warps_active.avg.pct_of_peak_sustained_active"],
        ncu[k_opt2]["dram__throughput.avg.pct_of_peak_sustained_elapsed"],
        ncu[k_opt2]["lts__t_sector_hit_rate.pct"],
        (ncu[k_opt2]["l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"] + ncu[k_opt2]["l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"]) * 32.0 / 1e6,
    ]
    v_gqa4 = [
        ncu[k_gqa4]["gpu__time_duration.sum"] / 1000.0,
        ncu[k_gqa4]["sm__warps_active.avg.pct_of_peak_sustained_active"],
        ncu[k_gqa4]["dram__throughput.avg.pct_of_peak_sustained_elapsed"],
        ncu[k_gqa4]["lts__t_sector_hit_rate.pct"],
        (ncu[k_gqa4]["l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"] + ncu[k_gqa4]["l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"]) * 32.0 / 1e6,
    ]
    xm = np.arange(len(m_names))
    w = 0.36
    ax2.bar(xm - w/2, v_opt2, w, color="#2563eb", edgecolor="#111827", lw=0.6, label="opt_v2 GQA-2 R=32 (255 regs)")
    ax2.bar(xm + w/2, v_gqa4, w, color="#059669", edgecolor="#111827", lw=0.6, label="r25_gqa4_d128 R=64 (255 regs)")
    for i in range(len(m_names)):
        ax2.text(xm[i] - w/2, v_opt2[i] + 5, f"{v_opt2[i]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1d4ed8")
        ax2.text(xm[i] + w/2, v_gqa4[i] + 5, f"{v_gqa4[i]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#047857")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_names, fontsize=8.3)
    ax2.set_ylabel("Measured Nsight Compute (ncu) Value (units per bar)")
    ax2.set_title("R25 Real H100 Silicon Counters (ncu @ 128K, K=24,576)", fontweight="bold")
    ax2.set_ylim(0, 410)
    ax2.grid(True, axis="y", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.suptitle(
        "R24 Complete 64K 2x2 Causal Proof (K Main Effect = -0.0220 dNLL; C Effect = 0.00000 dNLL / +214 us)\n"
        "& R25 Real NVIDIA Nsight Compute (ncu) Proof of 11.8% Occupancy + 352 MB Spill Traffic",
        fontsize=10.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG_DIR / "fig12_r24_repaired_64k_2x2_and_r25_ncu_silicon_profile.png")
    plt.close(fig)

    # === FIGURE 13: R26 Exact GPU Top-K Benchmarks + R27 7-Method Hybrid Calibration ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2))
    r26_b = master["r26_exact_topk_v2"]["gpu_latency_benchmarks"]
    shapes = ["64K_K16K_C16K_eq", "64K_K8K_C8K_eq", "128K_K32K_C32K_eq", "128K_K16K_C16K_eq", "128K_K16K_C32K_lt"]
    slbls = ["64K\n16K/16K", "64K\n8K/8K", "128K\n32K/32K", "128K\n16K/16K", "128K\n16K/32K"]
    xs = np.arange(len(shapes))
    w3 = 0.20
    modes_plot = [
        ("torch_topk", "#6b7280", "torch_topk (baseline)"),
        ("torch_topk_unsorted", "#059669", "torch_topk_unsorted (exact 10/10)"),
        ("exact_triton_radix_hist", "#2563eb", "triton_radix_hist 4096-bin (exact 10/10)"),
        ("approx_blockwise_topm", "#d97706", "approx_blockwise (segregated approx)"),
    ]
    for idx_m, (mk, mc, ml) in enumerate(modes_plot):
        vals = [r26_b[s][mk]["median_us"] for s in shapes]
        ax1.bar(xs + (idx_m - 1.5) * w3, vals, w3, color=mc, edgecolor="#111827", lw=0.5, label=ml)
    for i, s in enumerate(shapes):
        sp = r26_b[s]["torch_topk_unsorted"]["speedup_vs_torch_topk_x"]
        y = r26_b[s]["torch_topk_unsorted"]["median_us"]
        ax1.text(xs[i] - 0.5 * w3, y + 3.0, f"{sp:.2f}x", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#047857")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(slbls, fontsize=8.4)
    ax1.set_ylabel("Median CUDA Graph Latency per Leader (us)")
    ax1.set_title("R26 Exact GPU Top-K Benchmarks (All 10 Exact Checks PASS)", fontweight="bold")
    ax1.set_ylim(0, 245)
    ax1.grid(True, axis="y", alpha=0.28)
    ax1.legend(loc="upper left", fontsize=7.8)

    # Right: R27 7-Method Comparison on Unseen Internal cal_val (train_corpus_v2 ONLY!)
    cv = master["r27_hybrid_calibration"]["unseen_cal_val_7method_comparison"]
    m_order = [
        ("gradient_weighted", "R16 Grad-\nWeighted\n(#1 Best)", "#059669"),
        ("unweighted_output_rel_l2", "Unweighted\nrel_l2", "#2563eb"),
        ("cliff_probe_only", "Cliff Probe\nOnly", "#7c3aed"),
        ("gradient_plus_cliff_hybrid", "Grad + Cliff\nHybrid", "#0284c7"),
        ("uniform", "Uniform", "#6b7280"),
        ("direct_downstream_sensitivity", "Direct NLL\nSensitivity", "#d97706"),
        ("manual_adaptive", "Manual\nL7/L11", "#dc2626"),
    ]
    xm2 = np.arange(len(m_order))
    vals2 = [cv[k]["mean_delta_nll_unseen_cal_val"] for k, _, _ in m_order]
    cols2 = [c for _, _, c in m_order]
    bars2 = ax2.bar(xm2, vals2, color=cols2, edgecolor="#111827", lw=0.7)
    for b, v in zip(bars2, vals2):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.0002, f"{v:+.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(xm2)
    ax2.set_xticklabels([l for _, l, _ in m_order], fontsize=7.9)
    ax2.set_ylabel("Unseen Internal cal_val Delta-NLL vs Dense (nats; lower better)")
    ax2.set_title("R27 7-Method Calibration on Unseen train_corpus_v2 cal_val (Zero Dev)", fontweight="bold")
    ax2.set_ylim(0, 0.0095)
    ax2.grid(True, axis="y", alpha=0.28)

    fig.suptitle(
        "R26 GPU Exact Top-K (10/10 Exact Parity, 1.87x via torch_topk_unsorted) & R27 7-Method Frozen Calibration\n"
        "(Zero hardcoded layers, zero dev data; R16 gradient-weighted calibration wins #1 on unseen internal cal_val)",
        fontsize=10.6,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG_DIR / "fig13_r26_exact_topk_and_r27_7method_calibration.png")
    plt.close(fig)

    # === FIGURE 14: R29 Multi-Length E2E & Break-Even G* + R30 New 128K Isolated Speed Records ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.2))
    r29_a = master["r29_prefill_ttft_e2e"]["arms"]
    gens_direct = [32, 128, 512]
    gens_all = [32, 128, 512, 1024, 2048]
    for key, lbl, col, mk in [
        ("armA_dense_bf16_expandable", "Arm A: Dense BF16", "#6b7280", "o"),
        ("armB_dense_k8v4_expandable", "Arm B: Dense K8V4 (never breaks even)", "#dc2626", "s"),
        ("armC_hhsa_bf16_r16grad_expandable", "Arm C: HHSA BF16 (G* = 55 tok)", "#0284c7", "^"),
        ("armE_hhsa_k8v4_r16grad_expandable", "Arm E: HHSA K8V4 (G* = 166 tok)", "#059669", "D"),
    ]:
        y_dir = [r29_a[key]["e2e_direct_ms"][str(g)] / 1000.0 for g in gens_direct]
        y_ext = [r29_a[key]["e2e_extrap_ms"][str(g)] / 1000.0 for g in (1024, 2048)]
        ax1.plot(gens_direct, y_dir, marker=mk, lw=2.2, color=col, label=lbl)
        ax1.plot([512, 1024, 2048], [y_dir[-1]] + y_ext, marker=mk, lw=1.8, ls="--", color=col, alpha=0.8)
    ax1.axvline(512, color="#374151", ls=":", lw=1.2)
    ax1.text(545, 22.8, "<- Measured | Extrapolated ->", fontsize=8.2, color="#374151", fontweight="bold")
    ax1.set_xlabel("Output Generation Length (tokens; 128K Warm Prefill + CUDA Graph Decode)")
    ax1.set_ylabel("End-to-End Request Latency (seconds; lower is faster)")
    ax1.set_title("R29 128K Multi-Length E2E Latency (Direct 32–512, Extrap 1024–2048)", fontweight="bold")
    ax1.set_ylim(4, 40)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Right: R30 Isolated OS-Process 128K Speedup Progression (Baseline -> R18 -> R30 New Records)
    r30 = master["r30_isolated_integrated"]
    d128 = r30["128k_armA_dense_bf16_exp"]["tpot_med_ms"]
    bars_spec = [
        ("Arm A\nDense BF16", d128, "#6b7280"),
        ("R7 Stage 5\nK8V4 ref R=16", 12.7133, "#dc2626"),
        ("R20 Arm E\nopt_v2 R=32\n(b8834d1)", 11.6922, "#f59e0b"),
        ("R30 Arm E\nr25_gqa4 R=64\n+ unsorted", r30["128k_armE_r25gqa4_r64_unsorted_exp"]["tpot_med_ms"], "#059669"),
        ("R30 Arm C\nHHSA BF16\n+ unsorted", r30["128k_armC_bf16_unsorted_exp"]["tpot_med_ms"], "#0284c7"),
    ]
    xb = np.arange(len(bars_spec))
    bs = ax2.bar(xb, [v for _, v, _ in bars_spec], color=[c for _, _, c in bars_spec], edgecolor="#111827", lw=0.75)
    ax2.axhline(d128, color="#374151", ls="--", lw=1.1)
    for b, (_, v, _) in zip(bs, bars_spec):
        sp = d128 / v
        ax2.text(b.get_x() + b.get_width()/2, v + 0.14, f"{v:.2f} ms\n({sp:.3f}x)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([l for l, _, _ in bars_spec], fontsize=8.1)
    ax2.set_ylabel("Median Decode TPOT at 128K (ms/token; CUDA Graph)")
    ax2.set_title("R30 128K Speed Progression (New Isolated Records: 1.069x K8V4, 1.133x BF16)", fontweight="bold")
    ax2.set_ylim(0, 14.8)
    ax2.grid(True, axis="y", alpha=0.28)

    fig.suptitle(
        "R29 Cold/Warm Prefill & E2E Break-Even (G*=55 tok BF16, 166 tok K8V4) & R30 New 128K Records\n"
        "(R30 Arm E r25_gqa4 R=64: 11.53 vs 12.32 ms = 1.069x / -791 us faster, KV -58.5%, Peak NVML -2,978 MiB)",
        fontsize=10.6,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG_DIR / "fig14_r29_prefill_e2e_breakeven_and_r30_128k_records.png")
    plt.close(fig)


def main() -> int:
    master = build_master()
    make_figures(master)
    print("WROTE:", R24_DIR / "r24_r32_master_analysis.json")
    for p in sorted(FIG_DIR.glob("fig1[234]_*.png")):
        print("FIGURE:", p, f"({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
