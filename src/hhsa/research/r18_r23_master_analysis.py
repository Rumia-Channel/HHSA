"""Master reproducible analysis and 3 self-contained publication figures for R18–R23.

Reads strictly preserved raw artifacts from:
  - runs/phase10_r14_r17_h100_20261221/
  - runs/phase11_r18_r21_h100_20261221/
Generates:
  - runs/phase11_r18_r21_h100_20261221/r18_r23_master_analysis.json
  - docs/research_phase_20261221/figures/fig9_r18_r19_five_arm_128k_decomposition.png
  - docs/research_phase_20261221/figures/fig10_r20_isolated_os_process_memory_11components.png
  - docs/research_phase_20261221/figures/fig11_r22_statistical_audit_and_power.png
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
R14_DIR = REPO_ROOT / "runs" / "phase10_r14_r17_h100_20261221"
R18_DIR = REPO_ROOT / "runs" / "phase11_r18_r21_h100_20261221"
FIG_DIR = REPO_ROOT / "docs" / "research_phase_20261221" / "figures"


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def build_master() -> dict[str, Any]:
    r18 = _load(R18_DIR / "r18_128k_armA_denseBF16_armE_r16grad_complete" / "p8b_formal_gate_summary.json")
    r19 = _load(R18_DIR / "r19_128k_armC_hhsaBF16_r16grad" / "p8b_formal_gate_summary.json")
    r20 = _load(R18_DIR / "r20_isolated_memory_128k" / "r20_isolated_memory_summary.json")
    r22 = _load(R18_DIR / "r22_statistical_audit.json")
    r23 = _load(R18_DIR / "r23_next_kernel_and_algo_research_cpu.json")

    arms_iso = r20["arms"]
    A = arms_iso["armA_dense_bf16_expandable"]
    B = arms_iso["armB_dense_k8v4_expandable"]
    C = arms_iso["armC_hhsa_bf16_r16grad_expandable"]
    D = arms_iso["armD_hhsa_k8v4_stage3_expandable"]
    E = arms_iso["armE_hhsa_k8v4_r16grad_expandable"]
    A_def = arms_iso["armA_dense_bf16_default_alloc"]
    E_def = arms_iso["armE_hhsa_k8v4_r16grad_default_alloc"]

    pc = r22["paired_comparisons"]

    # 6-factor causal decomposition at 128K (isolated OS-process speed/VRAM + paired 8-book 64-tok NLL)
    tA, tB, tC, tD, tE = (
        A["tpot_ms"]["median"],
        B["tpot_ms"]["median"],
        C["tpot_ms"]["median"],
        D["tpot_ms"]["median"],
        E["tpot_ms"]["median"],
    )
    nllB = pc["armB_dense_k8v4_vs_armA_dense_bf16"]["mean_delta_nll"]
    nllC = pc["armC_hhsa_bf16_vs_armA_dense_bf16"]["mean_delta_nll"]
    nllD = pc["armD_stage3_vs_armA_dense_bf16"]["mean_delta_nll"]
    nllE = pc["armE_r18_same_session_vs_armA_r18"]["mean_delta_nll"]

    decomp = {
        "kv_quantization_in_dense_B_minus_A": {
            "delta_nll": round(nllB, 6),
            "delta_tpot_us": round((tB - tA) * 1000.0, 2),
            "delta_kv_mib": round(B["memory_components"]["kv_cache_total_mib"] - A["memory_components"]["kv_cache_total_mib"], 2),
            "delta_peak_nvml_mib": round(B["memory_components"]["peak_nvml_process_mib"] - A["memory_components"]["peak_nvml_process_mib"], 2),
        },
        "kv_quantization_in_matched_sparse_E_minus_C": {
            "delta_nll": round(nllE - nllC, 6),
            "delta_tpot_us": round((tE - tC) * 1000.0, 2),
            "delta_kv_mib": round(E["memory_components"]["kv_cache_total_mib"] - C["memory_components"]["kv_cache_total_mib"], 2),
            "delta_peak_nvml_mib": round(E["memory_components"]["peak_nvml_process_mib"] - C["memory_components"]["peak_nvml_process_mib"], 2),
        },
        "sparse_selection_in_bf16_C_minus_A": {
            "delta_nll": round(nllC, 6),
            "delta_tpot_us": round((tC - tA) * 1000.0, 2),
            "delta_peak_nvml_mib": round(C["memory_components"]["peak_nvml_process_mib"] - A["memory_components"]["peak_nvml_process_mib"], 2),
        },
        "sparse_plus_indexer_in_k8v4_E_minus_B": {
            "delta_nll": round(nllE - nllB, 6),
            "delta_tpot_us": round((tE - tB) * 1000.0, 2),
            "delta_peak_nvml_mib": round(E["memory_components"]["peak_nvml_process_mib"] - B["memory_components"]["peak_nvml_process_mib"], 2),
            "note": "Includes Indexer overhead + sparse K8V4 kernel interaction; NOT attributed to sparse selection alone.",
        },
        "quantization_x_sparsity_interaction": {
            "delta_nll_interaction": round((nllE - nllB) - nllC, 6),
            "delta_tpot_interaction_us": round(((tE - tB) - (tC - tA)) * 1000.0, 2),
            "interpretation": "Massive -3,531 us synergistic speedup interaction: sparse selection cuts 3.95x more latency under K8V4 than under BF16.",
        },
        "calibration_whole_policy_E_minus_D": {
            "delta_nll": round(nllE - nllD, 6),
            "boot_ci95": pc["armE_r18_vs_armD_stage3"]["boot_ci95"],
            "delta_tpot_us": round((tE - tD) * 1000.0, 2),
            "note": "Shifts both K (L15->L31) and C (L15:32K->16K, L27:16K->32K) at fixed sumK=196608, sumC=114688.",
        },
        "allocator_fragmentation_proof_isolated_processes": {
            "default_alloc_E_minus_A_reserved_mib": round(E_def["memory_components"]["peak_reserved_mib"] - A_def["memory_components"]["peak_reserved_mib"], 2),
            "default_alloc_E_minus_A_peak_nvml_mib": round(E_def["memory_components"]["peak_nvml_process_mib"] - A_def["memory_components"]["peak_nvml_process_mib"], 2),
            "expandable_E_minus_A_reserved_mib": round(E["memory_components"]["peak_reserved_mib"] - A["memory_components"]["peak_reserved_mib"], 2),
            "expandable_E_minus_A_peak_nvml_mib": round(E["memory_components"]["peak_nvml_process_mib"] - A["memory_components"]["peak_nvml_process_mib"], 2),
        },
    }

    master = {
        "schema": "hhsa_r18_r23_master_analysis_v1",
        "model": "Qwen/Qwen3.5-9B-Base@68c46c4b3498877f3ef123c856ecfde50c39f404",
        "r18_formal_gate_passed": bool(r18["formal_gate_passed"]),
        "r19_armC_formal_gate_passed": bool(r19["formal_gate_passed"]),
        "r20_distinct_os_pids": bool(r20["all_distinct_os_pids"]),
        "six_factor_128k_decomposition": decomp,
        "r20_memory_summary_by_arm": {k: v["memory_components"] for k, v in arms_iso.items()},
        "r20_tpot_ms_by_arm": {k: v["tpot_ms"] for k, v in arms_iso.items()},
        "r21_status": {
            "code_repair_implemented_and_tested": True,
            "strict_explicit_budgets_verified_on_gpu_in_r18_r19": True,
            "gpu_4cell_64k_rerun_executed": False,
            "reason": "Deferred honestly under Priority 4 because $2.77 / $3.00 Compute cap was spent on Priorities 1-3 (R18, R20, R19); remaining $0.23 insufficient for 64K 4-cell rerun (~$0.65). Provisional reservation on 100% L11 causal attribution strictly maintained.",
        },
        "r22_highlights": {
            "cross_session_reproducibility": r22["cross_session_reproducibility_checks"],
            "multiple_comparisons": r22["multiple_comparison_adjustments_vs_armA"],
            "retrieval_min_trials_for_2pp_ni": 150,
            "retrieval_recommended_trials": 250,
        },
        "r23_cpu_highlights": {
            "gqa4_d128_cpu_parity_rel_l2": r23["gqa4_d128_tiled_kernel_research"]["rel_l2_vs_full_d_ref"],
            "topk_exact_equivalence": r23["partial_and_hierarchical_topk_equivalence"]["selection_equivalence_verified"],
            "l3_only_reuse_saving_us": r23["layer_selective_temporal_reuse_model"]["l3_only_expected_net_saving_us_per_token"],
        },
    }
    (R18_DIR / "r18_r23_master_analysis.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    return master


def make_figures(master: dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    r22 = _load(R18_DIR / "r22_statistical_audit.json")
    plt.rcParams.update({"font.size": 9.8, "axes.titlesize": 10.8, "axes.labelsize": 9.6, "figure.dpi": 160})

    # === FIGURE 9: Complete 5-Arm (A, B, C, D, E) 128K Performance, Quality & Causal Interaction ===
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.2))
    tpot = master["r20_tpot_ms_by_arm"]
    pc = r22["paired_comparisons"]

    arms_lbl = ["A\nDense\nBF16", "B\nDense\nK8V4", "C\nHHSA\nBF16+INT8", "D\nHHSA K8V4\nStage 3", "E\nHHSA K8V4\nR16 Grad"]
    arm_keys = [
        "armA_dense_bf16_expandable",
        "armB_dense_k8v4_expandable",
        "armC_hhsa_bf16_r16grad_expandable",
        "armD_hhsa_k8v4_stage3_expandable",
        "armE_hhsa_k8v4_r16grad_expandable",
    ]
    cols = ["#6b7280", "#dc2626", "#0284c7", "#d97706", "#059669"]

    # Panel 1: Isolated-process Decode TPOT @ 128K
    ax = axes[0]
    ys = [tpot[k]["median"] for k in arm_keys]
    bars = ax.bar(arms_lbl, ys, color=cols, edgecolor="#111827", lw=0.75)
    ax.axhline(ys[0], color="#374151", ls="--", lw=1.1)
    for b, y in zip(bars, ys):
        pct = (y - ys[0]) / ys[0] * 100.0
        tag = "base" if abs(pct) < 1e-6 else f"{pct:+.1f}%"
        ax.text(b.get_x() + b.get_width() / 2, y + 0.18, f"{y:.2f}\n({tag})", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_title("128K Decode TPOT (Isolated OS Processes, CG)", fontweight="bold")
    ax.set_ylabel("Median TPOT (ms/token; lower is faster)")
    ax.set_ylim(0, 19.0)
    ax.grid(True, axis="y", alpha=0.28)

    # Panel 2: Paired ΔNLL & Boot 95% CI vs Arm A (n=8 books, 64 eval tok)
    ax = axes[1]
    q_names = ["B\nDense\nK8V4", "C\nHHSA\nBF16", "D\nHHSA K8V4\nStage 3", "E\nHHSA K8V4\nR16 Grad"]
    q_keys = [
        "armB_dense_k8v4_vs_armA_dense_bf16",
        "armC_hhsa_bf16_vs_armA_dense_bf16",
        "armD_stage3_vs_armA_dense_bf16",
        "armE_r18_same_session_vs_armA_r18",
    ]
    q_cols = cols[1:]
    xq = np.arange(len(q_names))
    ax.axhline(0.03, color="#dc2626", ls="--", lw=1.3, label="Non-inferiority gate (+0.030)")
    ax.axhline(0.0, color="#374151", ls=":", lw=1.0)
    for i, (qk, qc) in enumerate(zip(q_keys, q_cols)):
        m = pc[qk]["mean_delta_nll"]
        lo, hi = pc[qk]["boot_ci95"]
        ax.errorbar([xq[i]], [m], yerr=[[m - lo], [hi - m]], fmt="o", ms=8.5, color=qc, ecolor=qc, elinewidth=2.1, capsize=5)
        ax.text(xq[i], hi + 0.0022, f"{m:+.4f}\nCIu {hi:+.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=qc)
    ax.set_xticks(xq)
    ax.set_xticklabels(q_names)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(-0.025, 0.044)
    ax.set_title("128K Paired Delta-NLL (n=8 books, Boot 95% CI)", fontweight="bold")
    ax.set_ylabel("Delta-NLL vs Dense BF16 (nats)")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel 3: Quantization x Sparsity TPOT Causal Decomposition (us)
    ax = axes[2]
    d6 = master["six_factor_128k_decomposition"]
    eff_lbls = ["Quant in\nDense\n(B - A)", "Quant in\nSparse\n(E - C)", "Sparse in\nBF16\n(C - A)", "Sparse+Idx\nin K8V4\n(E - B)", "Quant x\nSparse\nInteraction"]
    eff_vals = [
        d6["kv_quantization_in_dense_B_minus_A"]["delta_tpot_us"] / 1000.0,
        d6["kv_quantization_in_matched_sparse_E_minus_C"]["delta_tpot_us"] / 1000.0,
        d6["sparse_selection_in_bf16_C_minus_A"]["delta_tpot_us"] / 1000.0,
        d6["sparse_plus_indexer_in_k8v4_E_minus_B"]["delta_tpot_us"] / 1000.0,
        d6["quantization_x_sparsity_interaction"]["delta_tpot_interaction_us"] / 1000.0,
    ]
    eff_cols = ["#dc2626" if v > 0 else "#059669" for v in eff_vals]
    bars3 = ax.bar(eff_lbls, eff_vals, color=eff_cols, edgecolor="#111827", lw=0.75)
    ax.axhline(0.0, color="#111827", lw=1.0)
    for b, v in zip(bars3, eff_vals):
        va = "bottom" if v >= 0 else "top"
        dy = 0.15 if v >= 0 else -0.18
        ax.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:+.2f} ms", ha="center", va=va, fontsize=7.8, fontweight="bold")
    ax.set_title("128K Causal TPOT Decomposition (ms/token)", fontweight="bold")
    ax.set_ylabel("Latency Change (ms/token; negative = speedup)")
    ax.set_ylim(-5.8, 5.4)
    ax.grid(True, axis="y", alpha=0.28)

    fig.suptitle(
        "R18 & R19 Complete 5-Arm (A–E) 128K H100 Validation on Qwen3.5-9B: Arm E Passes All 4 Formal Gates Simultaneously\n"
        "(Same-session R18 Arm E: dNLL=+0.0034, Boot CIu=+0.0258, 15/15 EM, TPOT 11.71 vs 12.13 ms, KV -58.5%, Peak NVML -2.9 GiB)",
        fontsize=10.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG_DIR / "fig9_r18_r19_five_arm_128k_decomposition.png")
    plt.close(fig)

    # === FIGURE 10: R20 Strictly Independent OS-Process Memory (Peak NVML vs Steady NVML + Allocator Proof) ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.3))
    mem = master["r20_memory_summary_by_arm"]

    # Left: 5 arms under expandable_segments:True across Peak Alloc, Peak Reserved, Peak NVML, Steady NVML
    metrics = ["Steady NVML\n(post-decode)", "Peak\nAllocated", "Peak\nReserved", "Peak NVML\n(10ms poll)"]
    xm = np.arange(len(metrics))
    w = 0.16
    for i, (ak, al, col) in enumerate(zip(arm_keys, ["A: Dense BF16", "B: Dense K8V4", "C: HHSA BF16", "D: HHSA Stage3", "E: HHSA R16Grad"], cols)):
        mc = mem[ak]
        vals = [mc["steady_nvml_process_mib"]/1024, mc["peak_allocated_mib"]/1024, mc["peak_reserved_mib"]/1024, mc["peak_nvml_process_mib"]/1024]
        ax1.bar(xm + (i - 2) * w, vals, w, color=col, edgecolor="#111827", lw=0.5, label=al)
    for j, m_key in enumerate(["steady_nvml_process_mib", "peak_allocated_mib", "peak_reserved_mib", "peak_nvml_process_mib"]):
        diff_g = (mem["armE_hhsa_k8v4_r16grad_expandable"][m_key] - mem["armA_dense_bf16_expandable"][m_key]) / 1024.0
        y_top = mem["armE_hhsa_k8v4_r16grad_expandable"][m_key] / 1024.0
        ax1.text(xm[j] + 2 * w, y_top + 0.6, f"{diff_g:+.1f}G", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#047857")
    ax1.set_xticks(xm)
    ax1.set_xticklabels(metrics)
    ax1.set_ylabel("GPU Memory (GiB; strictly isolated OS processes)")
    ax1.set_title("R20 Isolated-Process Memory (expandable_segments:True, 5 PIDs)", fontweight="bold")
    ax1.set_ylim(0, 46.5)
    ax1.grid(True, axis="y", alpha=0.28)
    ax1.legend(loc="upper left", fontsize=8.0, ncol=2)

    # Right: Default Allocator vs expandable_segments:True (Arm A vs Arm E in isolated OS processes)
    cats = ["Peak Alloc\n(Default)", "Peak Resv\n(Default)", "Peak NVML\n(Default)", "Peak Resv\n(Expandable)", "Peak NVML\n(Expandable)"]
    xc = np.arange(len(cats))
    w2 = 0.34
    vA_cmp = [
        mem["armA_dense_bf16_default_alloc"]["peak_allocated_mib"]/1024,
        mem["armA_dense_bf16_default_alloc"]["peak_reserved_mib"]/1024,
        mem["armA_dense_bf16_default_alloc"]["peak_nvml_process_mib"]/1024,
        mem["armA_dense_bf16_expandable"]["peak_reserved_mib"]/1024,
        mem["armA_dense_bf16_expandable"]["peak_nvml_process_mib"]/1024,
    ]
    vE_cmp = [
        mem["armE_hhsa_k8v4_r16grad_default_alloc"]["peak_allocated_mib"]/1024,
        mem["armE_hhsa_k8v4_r16grad_default_alloc"]["peak_reserved_mib"]/1024,
        mem["armE_hhsa_k8v4_r16grad_default_alloc"]["peak_nvml_process_mib"]/1024,
        mem["armE_hhsa_k8v4_r16grad_expandable"]["peak_reserved_mib"]/1024,
        mem["armE_hhsa_k8v4_r16grad_expandable"]["peak_nvml_process_mib"]/1024,
    ]
    ax2.bar(xc - w2/2, vA_cmp, w2, color="#6b7280", edgecolor="#111827", lw=0.6, label="Arm A: Dense BF16")
    ax2.bar(xc + w2/2, vE_cmp, w2, color="#059669", edgecolor="#111827", lw=0.6, label="Arm E: HHSA K8V4 R16 Grad")
    for j in range(len(cats)):
        d_mib = (vE_cmp[j] - vA_cmp[j]) * 1024.0
        col_txt = "#dc2626" if d_mib > 0 else "#047857"
        ax2.text(xc[j] + w2/2, vE_cmp[j] + 0.55, f"{d_mib:+.0f}M", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=col_txt)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylabel("GPU Memory (GiB)")
    ax2.set_title("Allocator Fragmentation Proof (Isolated OS Processes, Default vs Expandable)", fontweight="bold")
    ax2.set_ylim(0, 48.0)
    ax2.grid(True, axis="y", alpha=0.28)
    ax2.legend(loc="lower right", fontsize=8.3)

    fig.suptitle(
        "R20 Strictly Independent OS-Process Memory Confirmation at 128K (7 Distinct PIDs, 10 ms NVML Peak Polling)\n"
        "Default Allocator Fragments KIVI Prefill (+84 MiB Peak NVML); expandable_segments:True Eliminates It (-2,980 MiB Peak NVML)",
        fontsize=10.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG_DIR / "fig10_r20_isolated_os_process_memory_11components.png")
    plt.close(fig)

    # === FIGURE 11: R22 Statistical Audit (LOBO Sensitivity + NLL Power Curve + Retrieval Sample Size) ===
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.0))

    # Panel 1: Arm E vs Arm A Leave-One-Book-Out (LOBO) Sensitivity
    ax = axes[0]
    lobo = r22["paired_comparisons"]["armE_r18_same_session_vs_armA_r18"]["leave_one_book_out"]
    b_keys = sorted(lobo.keys())
    b_lbls = [f"-{b[16:19]}" for b in b_keys]
    l_means = [lobo[b]["mean_delta"] for b in b_keys]
    l_lo = [lobo[b]["mean_delta"] - lobo[b]["boot_ci95_lo"] for b in b_keys]
    l_hi = [lobo[b]["boot_ci95_hi"] - lobo[b]["mean_delta"] for b in b_keys]
    xl = np.arange(len(b_keys))
    ax.axhline(0.03, color="#dc2626", ls="--", lw=1.3, label="NI margin (+0.030)")
    ax.axhline(0.0, color="#374151", ls=":", lw=1.0)
    ax.errorbar(xl, l_means, yerr=[l_lo, l_hi], fmt="o", color="#2563eb", ecolor="#2563eb", lw=1.8, capsize=4)
    ax.set_xticks(xl)
    ax.set_xticklabels(b_lbls)
    ax.set_title("Arm E Leave-One-Book-Out (LOBO, Boot 95% CI)", fontweight="bold")
    ax.set_xlabel("Dropped PG-19 Dev Book")
    ax.set_ylabel("Mean Delta-NLL vs Dense BF16 (nats)")
    ax.set_ylim(-0.025, 0.040)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel 2: NLL Non-Inferiority Power Curve (exact noncentral-t from R22 JSON)
    ax = axes[1]
    pcurves = r22["paired_comparisons"]["armE_r18_same_session_vs_armA_r18"]["power_curves_nct"]
    for key, col, lbl in [
        ("true_delta_0.0000", "#059669", "true dNLL = 0.000"),
        ("true_delta_0.0034", "#2563eb", "true dNLL = +0.0034 (obs)"),
        ("true_delta_0.0100", "#d97706", "true dNLL = +0.010"),
    ]:
        pts_p = pcurves[key]
        ax.plot([p[0] for p in pts_p], [p[1] for p in pts_p], lw=2.1, color=col, label=lbl)
    ax.axvline(8, color="#dc2626", ls="--", lw=1.2, label="Current n=8 dev (69.4% pwr)")
    ax.axhline(0.80, color="#374151", ls=":", lw=1.1, label="80% power target")
    ax.set_title("NLL Non-Inferiority Power vs Book Count (sd=0.0315)", fontweight="bold")
    ax.set_xlabel("Number of Independent Evaluation Books (n)")
    ax.set_ylabel("One-Sided NI Power (alpha=0.05, margin=+0.03)")
    ax.set_ylim(0.30, 1.02)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel 3: Retrieval Non-Inferiority Upper Failure Bound for 0 Errors Observed
    ax = axes[2]
    nt = np.arange(15, 260, 5)
    ub_95_1s = (1.0 - 0.05 ** (1.0 / nt)) * 100.0
    ub_95_2s = (1.0 - 0.025 ** (1.0 / nt)) * 100.0
    ax.plot(nt, ub_95_1s, lw=2.2, color="#2563eb", label="One-sided 95% upper drop bound (0 errs)")
    ax.plot(nt, ub_95_2s, lw=2.0, color="#7c3aed", ls="--", label="Two-sided 95% upper drop bound (0 errs)")
    ax.axhline(2.0, color="#dc2626", ls="--", lw=1.3, label="2.0 pp NI margin (requires N>=149 / 183)")
    ax.scatter([15], [18.1], s=75, color="#dc2626", zorder=5)
    ax.annotate("Current 15/15:\nup to 18.1 pp drop\n(NOT 2pp proof!)", xy=(15, 18.1), xytext=(55, 14.5), arrowprops={"arrowstyle": "->", "color": "#dc2626"}, fontsize=8.0, fontweight="bold", color="#dc2626")
    ax.set_title("Retrieval Sample Size for <=2.0 pp NI Proof", fontweight="bold")
    ax.set_xlabel("Number of Independent Retrieval Trials (N)")
    ax.set_ylabel("Max Compatible True Accuracy Drop (pp)")
    ax.set_ylim(0, 23.0)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper right", fontsize=7.6)

    fig.suptitle(
        "R22 Scientific & Statistical Audit: LOBO Stability, Book-Count Power (n>=12-24), and Retrieval NI Design (N>=150-250)\n"
        "(Holm-Bonferroni m=5 p=0.072 on reused dev -> single pre-registered unseen confirmatory run required; sealed test.jsonl untouched)",
        fontsize=10.6,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG_DIR / "fig11_r22_statistical_audit_and_power.png")
    plt.close(fig)


def main() -> int:
    master = build_master()
    make_figures(master)
    print("WROTE:", R18_DIR / "r18_r23_master_analysis.json")
    for p in sorted(FIG_DIR.glob("fig[9]*")) + sorted(FIG_DIR.glob("fig1[01]*")):
        print("FIGURE:", p, f"({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
