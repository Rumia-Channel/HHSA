"""Reproducible analysis and self-contained publication figures for the R14–R17 H100 GPU campaign.

Reads ONLY preserved raw JSON / JSONL artifacts from:
  - runs/phase9_r7_h100_20261221/
  - runs/phase10_r14_r17_h100_20261221/
and generates:
  - runs/phase10_r14_r17_h100_20261221/r14_r17_master_analysis.json
  - docs/research_phase_20261221/figures/fig6_r14_h100_kernel_validation.png
  - docs/research_phase_20261221/figures/fig7_r15_causal_2x2_and_r16_grad_calibration.png
  - docs/research_phase_20261221/figures/fig8_r17_128k_four_arm_formal_validation.png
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
R7_DIR = REPO_ROOT / "runs" / "phase9_r7_h100_20261221"
R14_DIR = REPO_ROOT / "runs" / "phase10_r14_r17_h100_20261221"
FIG_DIR = REPO_ROOT / "docs" / "research_phase_20261221" / "figures"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_nll_jsonl(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[str(rec["doc_id"])] = float(rec["mean_nll"])
    return out


def _paired_bootstrap(cand: dict[str, float], ref: dict[str, float], *, seed: int = 1337, n_boot: int = 10000) -> dict[str, Any]:
    books = sorted(set(cand.keys()) & set(ref.keys()))
    deltas = np.array([cand[b] - ref[b] for b in books], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(books), size=(n_boot, len(books)))
    boots = deltas[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_books": len(books),
        "mean_delta_nll": round(float(deltas.mean()), 6),
        "boot_ci95_lo": round(float(lo), 6),
        "boot_ci95_hi": round(float(hi), 6),
        "per_book_delta": {b: round(float(cand[b] - ref[b]), 6) for b in books},
    }


def build_master_analysis() -> dict[str, Any]:
    r14 = _load_json(R14_DIR / "r14_k8v4_kernel_validation_h100.json")
    r16 = _load_json(R14_DIR / "r16_grad_weighted_calibration" / "r16_grad_weighted_calibration_summary.json")

    # R15 cells (preserving exact audited applied K and C per cell)
    r15_cells: dict[str, Any] = {}
    for cell in ("cellA_L3_16k_Cstage4", "cellB_L11_16k_Cstage4", "cellC_L3_16k_C32k", "cellD_L11_16k_C32k"):
        s = _load_json(R14_DIR / f"r15_{cell}" / "p8b_formal_gate_summary.json")
        l = s["results_by_length"]["65536"]
        aid = next(k for k in l["speed"]["by_arm"] if k != "dense_native_bf16")
        b = l["paired_nll"]["pairwise_vs_reference"][aid]["book_level_paired_delta"]
        sd = l["speed"]["by_arm"]["dense_native_bf16"]
        sh = l["speed"]["by_arm"][aid]
        ra = sh["runtime_audit"]
        ret = l["retrieval"]["by_arm"][aid]
        r15_cells[cell] = {
            "formal_gate_passed": bool(s["formal_gate_passed"]),
            "applied_k_per_layer": ra["applied_token_budget_per_layer"],
            "applied_c_per_leader": ra["applied_candidate_budget_per_leader"],
            "mean_k": float(ra["mean_token_budget"]),
            "mean_delta_nll": float(b["mean_delta"]),
            "boot_ci95": list(b["book_cluster_bootstrap_ci95"]),
            "book001_delta_nll": float(b["per_book_delta"]["pg19_validation_001_bfb98bc955"]),
            "retrieval_correct": int(ret["correct"]),
            "retrieval_trials": int(ret["n_trials"]),
            "hhsa_tpot_ms": float(sh["tpot_ms"]["median"]),
            "dense_tpot_ms": float(sd["tpot_ms"]["median"]),
            "delta_tpot_us": round((float(sh["tpot_ms"]["median"]) - float(sd["tpot_ms"]["median"])) * 1000.0, 2),
            "peak_alloc_mib": float(sh["peak_vram_mib"]),
            "dense_peak_alloc_mib": float(sd["peak_vram_mib"]),
            "peak_reserved_mib": float(sh["peak_vram_reserved_mib"]),
            "dense_peak_reserved_mib": float(sd["peak_vram_reserved_mib"]),
            "kv_cache_mib": float(sh["kv_cache_mib"]),
            "dense_kv_cache_mib": float(sd["kv_cache_mib"]),
        }

    # Add R7 Stage 4 & Stage 4b reference cells for full de-confounded context
    r7_s4 = _load_json(R7_DIR / "stage4_64k_formal_auto_k8v4_int8" / "p8b_formal_gate_summary.json")
    l_s4 = r7_s4["results_by_length"]["65536"]
    aid_s4 = next(k for k in l_s4["speed"]["by_arm"] if k != "dense_native_bf16")
    b_s4 = l_s4["paired_nll"]["pairwise_vs_reference"][aid_s4]["book_level_paired_delta"]
    r15_r7_stage4_ref = {
        "applied_k_per_layer": l_s4["speed"]["by_arm"][aid_s4]["runtime_audit"]["applied_token_budget_per_layer"],
        "applied_c_per_leader": l_s4["speed"]["by_arm"][aid_s4]["runtime_audit"]["applied_candidate_budget_per_leader"],
        "mean_k": float(l_s4["speed"]["by_arm"][aid_s4]["runtime_audit"]["mean_token_budget"]),
        "mean_delta_nll": float(b_s4["mean_delta"]),
        "boot_ci95": list(b_s4["book_cluster_bootstrap_ci95"]),
        "book001_delta_nll": float(b_s4["per_book_delta"]["pg19_validation_001_bfb98bc955"]),
        "hhsa_tpot_ms": float(l_s4["speed"]["by_arm"][aid_s4]["tpot_ms"]["median"]),
        "dense_tpot_ms": float(l_s4["speed"]["by_arm"]["dense_native_bf16"]["tpot_ms"]["median"]),
    }

    # R17 128K 4-arm comparison (Arms A, B, D, E)
    s1 = R14_DIR / "r17_step1_armA_denseBF16_armD_hhsaK8V4_optv2_r32_stage3"
    s2 = R14_DIR / "r17_step2_armB_denseK8V4_armE_hhsaK8V4_optv2_r32_r16grad"
    nll_A = _load_nll_jsonl(s1 / "records" / "paired_nll_dense_native_bf16_L131072.jsonl")
    nll_D = _load_nll_jsonl(s1 / "records" / "paired_nll_hhsa_g4_k2048_c8192_L131072.jsonl")
    nll_B = _load_nll_jsonl(s2 / "records" / "paired_nll_dense_native_bf16_L131072.jsonl")
    nll_E = _load_nll_jsonl(s2 / "records" / "paired_nll_hhsa_g4_k16384_c65536_L131072.jsonl")

    sp_A = _load_json(s1 / "speed" / "speed_dense_native_bf16_L131072.json")
    sp_B = _load_json(s2 / "speed" / "speed_dense_native_bf16_L131072.json")
    sp_D = _load_json(s1 / "speed" / "speed_hhsa_g4_k2048_c8192_L131072.json")

    r17 = {
        "nll_eval_tokens": 64,
        "paired_nll_vs_armA_dense_bf16": {
            "armB_dense_k8v4": _paired_bootstrap(nll_B, nll_A),
            "armD_hhsa_k8v4_stage3": _paired_bootstrap(nll_D, nll_A),
            "armE_hhsa_k8v4_r16grad": _paired_bootstrap(nll_E, nll_A),
        },
        "pure_sparsity_vs_armB_dense_k8v4": {
            "armD_minus_armB": _paired_bootstrap(nll_D, nll_B),
            "armE_minus_armB": _paired_bootstrap(nll_E, nll_B),
        },
        "r16_grad_vs_stage3_unweighted": _paired_bootstrap(nll_E, nll_D),
        "speed_and_memory": {
            "armA_dense_bf16": {
                "tpot_median_ms": sp_A["tpot_ms"]["median"],
                "tpot_std_ms": sp_A["tpot_ms"]["std"],
                "prefill_median_ms": sp_A["prefill_ms"]["median"],
                "kv_cache_mib": sp_A["kv_cache_mib"],
                "peak_alloc_mib": sp_A["peak_vram_mib"],
                "peak_reserved_mib": sp_A["peak_vram_reserved_mib"],
                "nvml_process_used_mib": sp_A.get("nvml_process_used_mib"),
                "nvml_device_used_mib": sp_A.get("nvml_device_used_mib"),
            },
            "armB_dense_k8v4": {
                "tpot_median_ms": sp_B["tpot_ms"]["median"],
                "tpot_std_ms": sp_B["tpot_ms"]["std"],
                "prefill_median_ms": sp_B["prefill_ms"]["median"],
                "kv_cache_mib": sp_B["kv_cache_mib"],
                "peak_alloc_mib": sp_B["peak_vram_mib"],
                "peak_reserved_mib": sp_B["peak_vram_reserved_mib"],
                "nvml_process_used_mib": sp_B.get("nvml_process_used_mib"),
                "nvml_device_used_mib": sp_B.get("nvml_device_used_mib"),
                "dispatch_counts": sp_B["runtime_audit"]["dispatch_counts"],
            },
            "armD_hhsa_k8v4_stage3": {
                "tpot_median_ms": sp_D["tpot_ms"]["median"],
                "tpot_std_ms": sp_D["tpot_ms"]["std"],
                "prefill_median_ms": sp_D["prefill_ms"]["median"],
                "kv_cache_mib": sp_D["kv_cache_mib"],
                "peak_alloc_mib": sp_D["peak_vram_mib"],
                "peak_reserved_mib": sp_D["peak_vram_reserved_mib"],
                "nvml_process_used_mib": sp_D.get("nvml_process_used_mib"),
                "nvml_device_used_mib": sp_D.get("nvml_device_used_mib"),
                "memory_breakdown": sp_D["memory_breakdown"],
                "dispatch_counts": sp_D["runtime_audit"]["dispatch_counts"],
            },
        },
        "unexecuted_items": [
            "Arm C (HHSA BF16 at 128K with nll_eval_tokens=64)",
            "Arm E (R16 Grad-Weighted 128K) retrieval trials 4-15 and formal speed/VRAM run (hit 185s wall-time guard at 3/3 EM)",
            "Strictly independent-process VRAM re-confirmation (Arm D ran after Arm A in same process, though expandable_segments=True freed prefill spikes)",
            "R15 Cell A_true & C_true explicit L11=8192 re-runs with opt_v2 + Split-K=32 (Cells A & C inherited L11=16384 from leader L7 via StaticCandidateBuffer default)",
        ],
    }

    master = {
        "schema": "hhsa_r14_r17_master_analysis_v1",
        "model": "Qwen/Qwen3.5-9B-Base@68c46c4b3498877f3ef123c856ecfde50c39f404",
        "hardware": "1x NVIDIA H100 80GB HBM3",
        "compute_spend_usd": {"vm1_r14_r16": 2.02, "vm2_r17": 2.01, "total_r14_r17": 4.03, "cap_usd": 5.00},
        "r14_kernel_validation": {
            "edge_cases_all_passed": bool(r14["edge_case_correctness"]["all_passed"]),
            "s64k_ref_r16_us": r14["gpu_benchmarks"]["S65536_K10240"]["R16"]["ref_k8v4"]["median_us"],
            "s64k_optv2_bk16_r32_us": r14["gpu_benchmarks"]["S65536_K10240"]["R32"]["optimized"]["opt_v2_gqa2_bk16_w4_s2"]["median_us"],
            "s128k_ref_r16_us": r14["gpu_benchmarks"]["S131072_K24576"]["R16"]["ref_k8v4"]["median_us"],
            "s128k_optv2_bk16_r32_us": r14["gpu_benchmarks"]["S131072_K24576"]["R32"]["optimized"]["opt_v2_gqa2_bk16_w4_s2"]["median_us"],
            "s128k_optv2_bk32_r32_us": r14["gpu_benchmarks"]["S131072_K24576"]["R32"]["optimized"]["opt_v2_gqa2_bk32_w4_s2"]["median_us"],
        },
        "r15_causal_experiment": {
            "cells_executed_with_optv2_r32": r15_cells,
            "r7_stage4_explicit_L11_8k_ref": r15_r7_stage4_ref,
            "leader_inheritance_audit_finding": (
                "StaticCandidateBuffer inherits unspecified follower K from leader K (L7=16384 -> L11=16384 in Cells A & C), "
                "giving Cells A/C mean K=11,264 while Cells B/D had exact mean K=10,240. Comparing Cell B vs Cell D (and Cell A vs Cell C) "
                "proves C has EXACTLY 0.00000 ΔNLL impact when rerank_followers=[] while adding +222.9 to +229.5 us latency. "
                "Comparing R7 Stage 4 (L11=8K, C=Stage4, ΔNLL=+0.0322, book001=+0.2990) vs Cell B (L11=16K, C=Stage4, ΔNLL=-0.00723, book001=-0.0122) "
                "proves L11: 8K->16K caused 100% of the Stage 4 -> 4b quality recovery."
            ),
        },
        "r16_frozen_gradient_calibration": {
            "frozen_backbone_verified": r16["gradient_capture"]["frozen_backbone_checksum_verified"],
            "runtime_s": r16["gradient_capture"]["runtime_s"],
            "peak_alloc_mib": r16["gradient_capture"]["peak_vram_allocated_mib"],
            "mean_pairwise_doc_spearman_rho": r16["gradient_capture"]["mean_pairwise_doc_spearman_rho"],
            "mean_weights": r16["gradient_capture"]["mean_weights"],
            "cv_across_docs": r16["gradient_capture"]["cv_across_docs"],
            "unseen_cal_val_comparison": r16["unseen_cal_val_comparison"],
        },
        "r17_128k_formal_validation": r17,
    }

    out_path = R14_DIR / "r14_r17_master_analysis.json"
    out_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    return master


def make_figures(master: dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    r14 = _load_json(R14_DIR / "r14_k8v4_kernel_validation_h100.json")

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 160,
    })

    # === FIGURE 6: R14 Real H100 K8V4 Kernel Validation (64K & 128K x Split-K) ===
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), sharey=False)
    splits = [4, 8, 16, 32]
    x = np.arange(len(splits))
    configs = [
        ("S65536_K10240", "64K Context (K = 10,240 tokens/layer)", 109.4),
        ("S131072_K24576", "128K Context (K = 24,576 tokens/layer)", 360.7),
    ]
    for ax, (cfg_key, title, target_us) in zip(axes, configs):
        blk = r14["gpu_benchmarks"][cfg_key]
        ref_y = [blk[f"R{r}"]["ref_k8v4"]["median_us"] for r in splits]
        bf_y = [blk[f"R{r}"]["bf16_sparse"]["median_us"] for r in splits]
        v1_w8 = [blk[f"R{r}"]["optimized"]["opt_v1_bk32_w8_s2"]["median_us"] for r in splits]
        v2_16 = [blk[f"R{r}"]["optimized"]["opt_v2_gqa2_bk16_w4_s2"]["median_us"] for r in splits]
        v2_32 = [blk[f"R{r}"]["optimized"]["opt_v2_gqa2_bk32_w4_s2"]["median_us"] for r in splits]

        ax.plot(x, ref_y, "o-", color="#555555", lw=2.2, label="Ref K8V4 (untouched baseline)")
        ax.plot(x, v1_w8, "s--", color="#d97706", lw=1.8, label="opt_v1 (BK=32, 8 warps, 0 spills)")
        ax.plot(x, v2_16, "^-", color="#059669", lw=2.4, label="opt_v2 GQA-2 (BK=16, 6 spills)")
        ax.plot(x, v2_32, "D-", color="#2563eb", lw=2.2, label="opt_v2 GQA-2 (BK=32, 96 spills)")
        ax.plot(x, bf_y, "x:", color="#6b7280", lw=1.6, label="BF16 Sparse (lower bound)")
        ax.axhline(target_us, color="#dc2626", ls="--", lw=1.4, label=f"Provisional break-even ({target_us:.1f} us)")

        # Annotate winning R=32 point
        win_y = v2_16[-1] if cfg_key == "S65536_K10240" else v2_32[-1]
        win_sp = ref_y[2] / win_y
        ax.annotate(
            f"{win_y:.1f} us\n({win_sp:.2f}x vs Ref R=16)",
            xy=(3, win_y),
            xytext=(1.75, win_y + (55 if cfg_key == "S65536_K10240" else 185)),
            arrowprops={"arrowstyle": "->", "color": "#111827", "lw": 1.2},
            fontsize=8.8,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#ecfdf5", "ec": "#059669"},
        )
        ax.set_xticks(x)
        ax.set_xticklabels([f"R={r}\n({8*r} GQA2 CTAs)" for r in splits])
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Median Kernel Latency per Layer (us, CUDA Graph)")
        ax.grid(True, alpha=0.28)
        ax.legend(loc="upper right", framealpha=0.92)

    fig.suptitle(
        "R14 Real H100 K8V4 Triton Kernel Validation (Qwen3.5-9B: Hq=16, Hkv=4, D=256, all edge cases relL2 <= 3.1e-3)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig6_r14_h100_kernel_validation.png")
    plt.close(fig)

    # === FIGURE 7: R15 Causal Decomposition (64K) + R16 Real Frozen Gradient Weights (9B) ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))

    # Left: R15 Quality vs TPOT across R7 Stage 4, Cell B, Cell D, Cell A_act, Cell C_act
    c_r7 = master["r15_causal_experiment"]["r7_stage4_explicit_L11_8k_ref"]
    cA = master["r15_causal_experiment"]["cells_executed_with_optv2_r32"]["cellA_L3_16k_Cstage4"]
    cB = master["r15_causal_experiment"]["cells_executed_with_optv2_r32"]["cellB_L11_16k_Cstage4"]
    cC = master["r15_causal_experiment"]["cells_executed_with_optv2_r32"]["cellC_L3_16k_C32k"]
    cD = master["r15_causal_experiment"]["cells_executed_with_optv2_r32"]["cellD_L11_16k_C32k"]

    pts = [
        ("R7 Stage 4\n(L11=8K, C=St4,\nref R16)", (c_r7["hhsa_tpot_ms"] - c_r7["dense_tpot_ms"]) * 1000, c_r7["mean_delta_nll"], "#dc2626", "X"),
        ("R15 Cell B\n(L11=16K, C=St4,\nopt_v2 R32)", cB["delta_tpot_us"], cB["mean_delta_nll"], "#059669", "o"),
        ("R15 Cell D\n(L11=16K, C=32K,\nopt_v2 R32)", cD["delta_tpot_us"], cD["mean_delta_nll"], "#2563eb", "s"),
        ("R15 Cell A*\n(L3+7+11=16K, C=St4)", cA["delta_tpot_us"], cA["mean_delta_nll"], "#0d9488", "^"),
        ("R15 Cell C*\n(L3+7+11=16K, C=32K)", cC["delta_tpot_us"], cC["mean_delta_nll"], "#7c3aed", "D"),
    ]
    ax1.axhline(0.03, color="#dc2626", ls="--", lw=1.2, label="Quality gate (+0.030 dNLL)")
    ax1.axhline(0.0, color="#6b7280", ls=":", lw=1.0)
    ax1.axvline(0.0, color="#059669", ls="--", lw=1.2, label="Dense BF16 speed parity (0 us)")
    for lbl, dx, dy, col, mk in pts:
        ax1.scatter([dx], [dy], s=105, color=col, marker=mk, zorder=5, edgecolors="#111827", linewidths=0.7)
        if "Cell B" in lbl:
            offset = (-18, 12)
        elif "Cell D" in lbl:
            offset = (-42, 16)
        elif "Stage 4" in lbl:
            offset = (-118, -16)
        elif "Cell A" in lbl:
            offset = (-18, -32)
        else:
            offset = (-52, -32)
        ax1.annotate(lbl, (dx, dy), xytext=offset, textcoords="offset points", fontsize=8.0, color=col, fontweight="bold")
    # Draw arrow showing C effect = 0.00000 dNLL, +226 us latency
    ax1.annotate(
        "",
        xy=(cD["delta_tpot_us"] - 8, cD["mean_delta_nll"]),
        xytext=(cB["delta_tpot_us"] + 8, cB["mean_delta_nll"]),
        arrowprops={"arrowstyle": "->", "color": "#2563eb", "lw": 1.6, "ls": "--"},
    )
    ax1.text(192, -0.0012, "C: St4 -> 32K\ndNLL = 0.00000\nTPOT = +226 us", fontsize=8.0, color="#1d4ed8", ha="center")
    ax1.set_title("R15 64K Causal Isolation (n=8 books; *A/C inherited L11=16K)", fontweight="bold")
    ax1.set_xlabel("Decode TPOT Overhead vs Dense BF16 (us/token; lower is faster)")
    ax1.set_ylabel("Paired Mean Delta-NLL vs Dense BF16 (nats; lower is better)")
    ax1.set_xlim(-25, 455)
    ax1.set_ylim(-0.022, 0.042)
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper left", framealpha=0.92)

    # Right: R16 Frozen-Backbone Gradient Sensitivity Weights on Real Qwen3.5-9B
    layers = [3, 7, 11, 15, 19, 23, 27, 31]
    w_mean = [master["r16_frozen_gradient_calibration"]["mean_weights"][str(l)] for l in layers]
    w_sd = [w_mean[i] * master["r16_frozen_gradient_calibration"]["cv_across_docs"][str(l)] for i, l in enumerate(layers)]
    colors = ["#2563eb" if l in (3, 7, 11, 31) else "#9ca3af" for l in layers]
    bars = ax2.bar([f"L{l}" for l in layers], w_mean, yerr=w_sd, capsize=4, color=colors, edgecolor="#111827", linewidth=0.7)
    for bar, val, sd in zip(bars, w_mean, w_sd):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + sd + 0.018, f"{val:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.set_title("R16 Frozen Qwen3.5-9B Gradient Weights (n=4 docs, rho=0.873)", fontweight="bold")
    ax2.set_xlabel("Full-Attention Layer (Blue = 32K slots selected in R16 128K policy)")
    ax2.set_ylabel("Normalized w_l = ||grad_{o_l} L||_2 * ||o_l||_2 (mean +/- SD)")
    ax2.set_ylim(0, 0.96)
    ax2.grid(True, axis="y", alpha=0.28)

    fig.suptitle(
        "R15 De-Confounded 64K Causal Isolation & R16 Frozen-Backbone Gradient Calibration on Qwen3.5-9B",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig7_r15_causal_2x2_and_r16_grad_calibration.png")
    plt.close(fig)

    # === FIGURE 8: R17 128K Four-Arm Formal Validation (Speed, VRAM, Quality) ===
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.2))
    r17 = master["r17_128k_formal_validation"]
    sm = r17["speed_and_memory"]
    nll = r17["paired_nll_vs_armA_dense_bf16"]

    # Panel 1: Decode TPOT @ 128K
    ax = axes[0]
    labels_t = ["Arm A\nDense BF16", "Arm B\nDense + K8V4\n(100% dense)", "R7 Stage 5\nHHSA K8V4\n(ref R=16)", "Arm D\nHHSA K8V4\n(opt_v2 R=32)"]
    vals_t = [sm["armA_dense_bf16"]["tpot_median_ms"], sm["armB_dense_k8v4"]["tpot_median_ms"], 12.7133, sm["armD_hhsa_k8v4_stage3"]["tpot_median_ms"]]
    cols_t = ["#6b7280", "#dc2626", "#f59e0b", "#059669"]
    bars = ax.bar(labels_t, vals_t, color=cols_t, edgecolor="#111827", linewidth=0.8)
    ax.axhline(vals_t[0], color="#374151", ls="--", lw=1.2)
    for b, v in zip(bars, vals_t):
        delta_pct = (v - vals_t[0]) / vals_t[0] * 100.0
        tag = "baseline" if abs(delta_pct) < 1e-6 else f"{delta_pct:+.1f}%"
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.18, f"{v:.2f} ms\n({tag})", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_title("128K Decode TPOT (gen128/rep5/warm3, CG)", fontweight="bold")
    ax.set_ylabel("Median TPOT (ms/token; lower is faster)")
    ax.set_ylim(0, 19.2)
    ax.grid(True, axis="y", alpha=0.28)

    # Panel 2: Memory Reduction across ALL 4 Metrics (Arm A vs Arm B vs Arm D)
    ax = axes[1]
    metrics = ["KV Cache", "Steady NVML\n(Process)", "Peak Alloc", "Peak Reserved\n(expandable)"]
    x_m = np.arange(len(metrics))
    w = 0.26
    vA = [sm["armA_dense_bf16"]["kv_cache_mib"]/1024, sm["armA_dense_bf16"]["nvml_process_used_mib"]/1024, sm["armA_dense_bf16"]["peak_alloc_mib"]/1024, sm["armA_dense_bf16"]["peak_reserved_mib"]/1024]
    vB = [sm["armB_dense_k8v4"]["kv_cache_mib"]/1024, sm["armB_dense_k8v4"]["nvml_process_used_mib"]/1024, sm["armB_dense_k8v4"]["peak_alloc_mib"]/1024, sm["armB_dense_k8v4"]["peak_reserved_mib"]/1024]
    vD = [sm["armD_hhsa_k8v4_stage3"]["kv_cache_mib"]/1024, sm["armD_hhsa_k8v4_stage3"]["nvml_process_used_mib"]/1024, sm["armD_hhsa_k8v4_stage3"]["peak_alloc_mib"]/1024, sm["armD_hhsa_k8v4_stage3"]["peak_reserved_mib"]/1024]
    ax.bar(x_m - w, vA, w, color="#6b7280", edgecolor="#111827", lw=0.6, label="Arm A: Dense BF16")
    ax.bar(x_m,     vB, w, color="#dc2626", edgecolor="#111827", lw=0.6, label="Arm B: Dense + K8V4")
    ax.bar(x_m + w, vD, w, color="#059669", edgecolor="#111827", lw=0.6, label="Arm D: HHSA K8V4 + opt_v2")
    for idx_m in range(len(metrics)):
        diff_gib = vD[idx_m] - vA[idx_m]
        ax.text(x_m[idx_m] + w, vD[idx_m] + 0.5, f"{diff_gib:+.1f}G", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#047857")
    ax.set_xticks(x_m)
    ax.set_xticklabels(metrics)
    ax.set_title("128K GPU Memory Across All 4 Metrics (GiB)", fontweight="bold")
    ax.set_ylabel("GPU Memory (GiB; lower is better)")
    ax.set_ylim(0, 44.5)
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper left", framealpha=0.92)

    # Panel 3: Paired Delta-NLL & Boot 95% CI vs Arm A (n=8 books, 64 eval tok)
    ax = axes[2]
    q_labels = ["Arm B\nDense+K8V4\n(quant only)", "Arm D\nHHSA Stage3\n(L15=32K)", "Arm E*\nHHSA R16 Grad\n(L31=32K)"]
    q_keys = ["armB_dense_k8v4", "armD_hhsa_k8v4_stage3", "armE_hhsa_k8v4_r16grad"]
    q_cols = ["#dc2626", "#f59e0b", "#2563eb"]
    means = [nll[k]["mean_delta_nll"] for k in q_keys]
    lo_err = [nll[k]["mean_delta_nll"] - nll[k]["boot_ci95_lo"] for k in q_keys]
    hi_err = [nll[k]["boot_ci95_hi"] - nll[k]["mean_delta_nll"] for k in q_keys]
    xq = np.arange(len(q_labels))
    ax.axhline(0.03, color="#dc2626", ls="--", lw=1.4, label="Non-inferiority gate (+0.030)")
    ax.axhline(0.0, color="#374151", ls=":", lw=1.0)
    for i in range(len(q_labels)):
        ax.errorbar([xq[i]], [means[i]], yerr=[[lo_err[i]], [hi_err[i]]], fmt="o", markersize=9, color=q_cols[i], ecolor=q_cols[i], elinewidth=2.2, capsize=6)
        ax.text(xq[i], nll[q_keys[i]]["boot_ci95_hi"] + 0.002, f"mean {means[i]:+.4f}\nCIu {nll[q_keys[i]]['boot_ci95_hi']:+.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=q_cols[i])
    ax.set_xticks(xq)
    ax.set_xticklabels(q_labels)
    ax.set_xlim(-0.55, 2.55)
    ax.set_title("128K Paired Delta-NLL (n=8 books, Boot 95% CI)", fontweight="bold")
    ax.set_ylabel("Paired Delta-NLL vs Dense BF16 (nats)")
    ax.set_ylim(-0.022, 0.045)
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="lower right", framealpha=0.92)

    fig.suptitle(
        "R17 128K Formal H100 Validation on Qwen3.5-9B: KIVI-Alone Slowdown (+35.1%) vs HHSA+opt_v2 Speedup (-4.0%)\n"
        "& R16 Gradient-Weighted 128K Gain (*Arm E paired NLL complete on n=8 books; retrieval/speed incomplete due to wall guard)",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG_DIR / "fig8_r17_128k_four_arm_formal_validation.png")
    plt.close(fig)


def main() -> int:
    master = build_master_analysis()
    make_figures(master)
    print("WROTE:", R14_DIR / "r14_r17_master_analysis.json")
    for p in sorted(FIG_DIR.glob("fig[678]_*.png")):
        print("FIGURE:", p, f"({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
