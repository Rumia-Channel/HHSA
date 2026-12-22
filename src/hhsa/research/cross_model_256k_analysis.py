"""Cross-Model 7-Host Generalization Matrix, 256K & Real Low-Bit Feasibility Calculator, and Publication Figures.

Strictly distinguishes:
  - GPU-Verified / CPU-Verified / Implemented / Unsupported
  - Theoretical memory calculations vs Measured H100 empirical data
  - QAT unquantized BF16 checkpoints vs real low-bit (Q4_0 / W4A16) runtime execution
  - Algorithm portability vs trained Indexer weight retraining
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def _analyze_moe_lookahead_overlap(
    *,
    full_attention_layers: tuple[int, ...],
    moe_ffn_us_per_layer: float,
    indexer_select_us: float,
    kv_prefetch_us: float,
    hbm_contention_factor: float = 1.15,
) -> dict[str, Any]:
    sl = sorted(full_attention_layers)
    gaps = [max(0, sl[i + 1] - sl[i] - 1) for i in range(len(sl) - 1)]
    lookahead_work_us = (indexer_select_us + kv_prefetch_us) * hbm_contention_factor
    hidden = [min(g * moe_ffn_us_per_layer, lookahead_work_us) for g in gaps]
    total_saved = sum(hidden)
    return {
        "analytical_only_not_gpu_measured": True,
        "num_global_layers": len(sl),
        "intervening_gaps_per_transition": gaps,
        "lookahead_indexer_plus_prefetch_us": round(lookahead_work_us, 1),
        "double_buffer_required_slots": 2,
        "hidden_us_per_transition": [round(x, 1) for x in hidden],
        "total_projected_hidden_us_per_token": round(total_saved, 1),
        "hiding_efficiency_pct": round(100.0 * total_saved / max(1e-6, lookahead_work_us * len(gaps)), 1),
    }

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "runs" / "phase13_model_agnostic_realignment_20261221"
FIG_DIR = REPO_ROOT / "docs" / "research_phase_20261221" / "figures"


def build_7model_cross_model_matrix() -> dict[str, Any]:
    """Complete 7-Model x 12-Dimension Research Matrix (honestly tagging status per cell)."""
    # Legend: "GPU-Verified" | "CPU-Verified" | "Implemented" | "Unsupported"
    models = {
        "Qwen3-0.6B": {
            "family": "Pure Transformer (28L GQA, D=128)",
            "architecture_discovery": "CPU-Verified",
            "adapter_compatibility": "GPU-Verified",
            "dense_parity": "GPU-Verified",
            "sparse_selection_quality": "GPU-Verified (sealed test [T1],[T2] 8K)",
            "automatic_kc_calibration": "CPU-Verified",
            "indexer_retraining_requirement": "Per-model required (not transferable across architectures)",
            "kv_compression": "GPU-Verified (K8V4/K4V4 -42.6% @ 32K)",
            "kernel_support": "GPU-Verified (D=128 Triton + KIVI)",
            "temporal_stability": "Implemented (selective reuse P5)",
            "real_low_bit_support": "Unsupported (BF16 backbone only)",
            "multimodal_support": "Unsupported (text-only host)",
            "context_256k_readiness": "Unsupported (native limit 32K–40K)",
        },
        "Qwen3.5-9B": {
            "family": "GDN Hybrid (32L: 8 Full D=256 Hkv=4 + 24 GDN)",
            "architecture_discovery": "CPU-Verified",
            "adapter_compatibility": "GPU-Verified",
            "dense_parity": "GPU-Verified",
            "sparse_selection_quality": "GPU-Verified (dev 64K/128K Arm E 4/4 pass; sealed test pending)",
            "automatic_kc_calibration": "GPU-Verified (R16 grad-weighted #1 cal_val + 128K Arm E)",
            "indexer_retraining_requirement": "Per-model required (arm8a_indexer.pt)",
            "kv_compression": "GPU-Verified (K8V4 -58.5% KV, -2,980 MiB Peak NVML @ 128K)",
            "kernel_support": "GPU-Verified (opt_v2 R=32 & r25_gqa4 R=64: 1.069x @ 128K)",
            "temporal_stability": "GPU-Verified telemetry (L3 75.5%, L15 1.6%; R28 E2E incomplete)",
            "real_low_bit_support": "Unsupported (BF16 backbone only)",
            "multimodal_support": "Unsupported (text-only Base tested)",
            "context_256k_readiness": "Implemented (262K native pos; H100 80GB feasible w/ K8V4; GPU unverified)",
        },
        "LFM3-1.7B": {
            "family": "Short-Conv + SWA Hybrid (6 Full Attn)",
            "architecture_discovery": "CPU-Verified",
            "adapter_compatibility": "GPU-Verified",
            "dense_parity": "GPU-Verified",
            "sparse_selection_quality": "GPU-Verified (sealed test [T4] 2K/4K pass, 8K 14/15)",
            "automatic_kc_calibration": "CPU-Verified",
            "indexer_retraining_requirement": "Per-model required",
            "kv_compression": "Implemented (general KIVI)",
            "kernel_support": "GPU-Verified (BF16 sparse)",
            "temporal_stability": "Implemented",
            "real_low_bit_support": "Unsupported",
            "multimodal_support": "Unsupported (text-only host)",
            "context_256k_readiness": "Unsupported (native limit < 256K)",
        },
        "LFM2.5-8B-A1B (MoE Precursor)": {
            "family": "Short-Conv + MoE Hybrid (24L: 6 Full Attn, 32 Experts Top-4, 128K)",
            "architecture_discovery": "CPU-Verified (synthetic Tiny LFM2.5 MoE)",
            "adapter_compatibility": "Implemented (Lfm25MoEAdapter; CPU-Verified)",
            "dense_parity": "CPU-Verified (Tiny MoE exact 0.00 router drift)",
            "sparse_selection_quality": "Unsupported (GPU real weights pending)",
            "automatic_kc_calibration": "CPU-Verified (UniversalCalibrator)",
            "indexer_retraining_requirement": "Per-model required (frozen MoE Router/Experts)",
            "kv_compression": "Implemented (general KIVI)",
            "kernel_support": "Implemented (general D=64/128/256)",
            "temporal_stability": "Implemented (UniversalTemporalReuse)",
            "real_low_bit_support": "Unsupported (BF16 Base)",
            "multimodal_support": "Unsupported (text-only host)",
            "context_256k_readiness": "Unsupported (native limit 128K)",
        },
        "Gemma 4 E2B (Target A Precursor)": {
            "family": "SWA + Global Hybrid (35L: 7 Global D=512 Hkv=1, 20 Native KV-Shared, PLE=256, 128K)",
            "architecture_discovery": "CPU-Verified (real Transformers 5.24 Gemma4ForCausalLM Tiny)",
            "adapter_compatibility": "CPU-Verified (Gemma4Adapter + _passthrough_kv_shared_inputs)",
            "dense_parity": "CPU-Verified (Tiny real Gemma4ForCausalLM exact parity)",
            "sparse_selection_quality": "Unsupported (GPU real weights pending)",
            "automatic_kc_calibration": "CPU-Verified (UniversalCalibrator)",
            "indexer_retraining_requirement": "Per-model required (+ QAT BF16 vs real Q4_0 portability test)",
            "kv_compression": "CPU-Verified (dual KIVI D=512; attention_k_eq_v=False)",
            "kernel_support": "CPU-Verified (D=512 sparse + KIVI ref; GPU pending)",
            "temporal_stability": "Implemented (UniversalTemporalReuse)",
            "real_low_bit_support": "Unsupported (qat-q4_0-unquantized is BF16; real Q4_0 runtime needed)",
            "multimodal_support": "CPU-Verified (mask & boundary-safe r=4; real processor GPU pending)",
            "context_256k_readiness": "Unsupported (native limit 128K)",
        },
        "Gemma 4 12B QAT (FINAL TARGET A)": {
            "family": "Unified Encoder-Free (48L: 8 Global D=512 Hkv=1 k_eq_v=True + 40 SWA, 256K, T/I/V/A)",
            "architecture_discovery": "CPU-Verified (real Transformers 5.24 Gemma4UnifiedForCausalLM Tiny)",
            "adapter_compatibility": "CPU-Verified (Gemma4Adapter Unified + multimodal opt-in)",
            "dense_parity": "CPU-Verified (Tiny Gemma4Unified exact parity + scaling=1.0)",
            "sparse_selection_quality": "Unsupported (GPU real weights pending)",
            "automatic_kc_calibration": "CPU-Verified (UniversalCalibrator auto-selects shared_proj_int8/4)",
            "indexer_retraining_requirement": "Per-model required (Modality-aware 7-stage curriculum)",
            "kv_compression": "CPU-Verified (D=512 Shared-Projection INT8/packed-INT4 + dual KIVI)",
            "kernel_support": "CPU-Verified (D=512 Shared-Proj K/V recon + Proportional RoPE 0.25)",
            "temporal_stability": "Implemented (UniversalTemporalReuse)",
            "real_low_bit_support": "Unsupported (qat-q4_0-unquantized is BF16; requires real Q4_0 runtime)",
            "multimodal_support": "CPU-Verified (bidirectional vision mask + boundary-safe r=4)",
            "context_256k_readiness": "Implemented (theoretical 256K HBM feasible on 80GB; GPU unverified)",
        },
        "Gemma 4 26B A4B QAT (FINAL TARGET B)": {
            "family": "Hybrid MoE (30L: 5 Global D=512 Hkv=2 k_eq_v=True + 25 SWA, 128 Experts Top-8, 256K, T/I/V)",
            "architecture_discovery": "CPU-Verified (real Transformers 5.24 Gemma4ForCausalLM MoE Tiny)",
            "adapter_compatibility": "CPU-Verified (Gemma4Adapter + MoERouterProbe zero weight mutation)",
            "dense_parity": "CPU-Verified (Tiny Gemma4 MoE exact 0.00 router drift at K=C=S)",
            "sparse_selection_quality": "Unsupported (GPU real weights pending)",
            "automatic_kc_calibration": "CPU-Verified (auto-independent 5 Global layers + shared_proj KV)",
            "indexer_retraining_requirement": "Per-model required (frozen MoE Router/128 Experts)",
            "kv_compression": "CPU-Verified (D=512 Shared-Projection INT8/INT4 + dual KIVI)",
            "kernel_support": "CPU-Verified (D=512 GQA-8 Hkv=2 Shared-Proj; MoE overlap analytical)",
            "temporal_stability": "Implemented (UniversalTemporalReuse)",
            "real_low_bit_support": "Unsupported (qat-q4_0-unquantized is BF16; real Q4_0 mandatory for 80GB)",
            "multimodal_support": "CPU-Verified (bidirectional vision mask + boundary-safe r=4; no audio)",
            "context_256k_readiness": "Implemented (80GB requires real Q4_0 ~14 GiB weights; BF16 ~52 GiB tight)",
        },
    }
    return {
        "schema": "hhsa_7model_cross_model_matrix_v1",
        "portability_distinction": (
            "HHSA algorithm portability (Core + Discovery + UniversalCalibrator + Shape-Aware Dispatch) is model-agnostic; "
            "trained Indexer weights (indexer.pt) are strictly per-model and NOT directly transferable across distinct backbones."
        ),
        "models": models,
    }


def compute_256k_memory_feasibility() -> dict[str, Any]:
    """Exact theoretical 256K (N=262,144) memory budget across Target A, Target B, and Qwen9B on 32GB/80GB/192GB GPUs.

    ALL 256K values are explicitly marked THEORETICAL (not GPU-measured) and contrasted with Measured 128K Qwen9B!
    """
    n_256k = 262144
    gib = 1024.0**3

    def _model_entry(
        name: str,
        *,
        weights_bf16_gib: float,
        weights_q4_gib: float,
        n_global: int,
        hkv_global: int,
        d_global: int,
        n_swa: int,
        hkv_swa: int,
        d_swa: int,
        swa_win: int,
        gdn_gib: float,
        has_k_eq_v: bool,
        chunk_prefill_act_gib: float,
    ) -> dict[str, Any]:
        # Dual BF16 Global KV = 2 (K+V) * n_global * hkv * N * D * 2 bytes
        dual_bf16_global_gib = (2 * n_global * hkv_global * n_256k * d_global * 2) / gib
        swa_bf16_gib = (2 * n_swa * hkv_swa * swa_win * d_swa * 2) / gib
        # Dual KIVI K8V4 (~2.45x compression empirically verified on Qwen9B!)
        dual_k8v4_global_gib = dual_bf16_global_gib / 2.45
        # Shared-Projection single p buffer: BF16 = 0.5x dual, INT8 = ~0.27x dual (w/ scale+sink+ring), INT4 = ~0.15x dual
        shared_bf16_gib = (dual_bf16_global_gib * 0.50) if has_k_eq_v else None
        shared_int8_gib = (dual_bf16_global_gib * 0.27) if has_k_eq_v else None
        shared_int4_gib = (dual_bf16_global_gib * 0.15) if has_k_eq_v else None
        # INT8 Indexer block cache (r=4 => 65,536 blocks/leader * 128B + 4B scale)
        indexer_int8_gib = (n_global * (n_256k // 4) * (128 + 4)) / gib
        workspace_and_cuda_ctx_gib = 1.50

        scenarios = {}
        for w_label, w_gib in [("BF16_QAT_unquantized", weights_bf16_gib), ("Real_Q4_0_runtime", weights_q4_gib)]:
            for kv_label, kv_g in [
                ("Dense_BF16_KV", dual_bf16_global_gib),
                ("HHSA_Dual_KIVI_K8V4", dual_k8v4_global_gib),
                *(
                    [
                        ("HHSA_SharedProj_INT8", shared_int8_gib),
                        ("HHSA_SharedProj_INT4", shared_int4_gib),
                    ]
                    if has_k_eq_v and shared_int8_gib is not None and shared_int4_gib is not None
                    else []
                ),
            ]:
                static_total = w_gib + kv_g + swa_bf16_gib + gdn_gib + (indexer_int8_gib if "HHSA" in kv_label else 0.0) + workspace_and_cuda_ctx_gib
                # Peak with chunked prefill (chunk=4096) + expandable_segments:True
                peak_est = static_total + chunk_prefill_act_gib
                scenarios[f"{w_label}__{kv_label}"] = {
                    "theoretical_only": True,
                    "weights_gib": round(w_gib, 2),
                    "global_kv_gib": round(kv_g, 3),
                    "swa_or_gdn_gib": round(swa_bf16_gib + gdn_gib, 3),
                    "indexer_int8_gib": round(indexer_int8_gib if "HHSA" in kv_label else 0.0, 4),
                    "steady_decode_vram_gib": round(static_total, 2),
                    "peak_chunked_prefill_vram_gib": round(peak_est, 2),
                    "fits_32gb_rtx5090": peak_est <= 30.5,
                    "fits_80gb_h100_a800": peak_est <= 76.0,
                    "fits_192gb_mi300x": peak_est <= 184.0,
                }
        return {
            "model": name,
            "context_length": n_256k,
            "dual_bf16_global_kv_gib": round(dual_bf16_global_gib, 3),
            "swa_bf16_kv_gib": round(swa_bf16_gib, 3),
            "shared_proj_bf16_gib": round(shared_bf16_gib, 3) if shared_bf16_gib is not None else None,
            "shared_proj_int8_gib": round(shared_int8_gib, 3) if shared_int8_gib is not None else None,
            "shared_proj_int4_gib": round(shared_int4_gib, 3) if shared_int4_gib is not None else None,
            "indexer_int8_all_leaders_gib": round(indexer_int8_gib, 4),
            "scenarios": scenarios,
        }

    return {
        "schema": "hhsa_256k_and_lowbit_feasibility_v1",
        "disclaimer": "All 256K figures are exact analytical/theoretical estimates; measured H100 anchor is Qwen3.5-9B @ 128K (Arm E steady NVML=21.83 GiB, Peak NVML=36.89 GiB).",
        "measured_128k_anchor_qwen35_9b": {
            "measured_on_h100": True,
            "armA_dense_bf16_peak_nvml_gib": round(40758.0 / 1024.0, 2),
            "armE_hhsa_k8v4_peak_nvml_gib": round(37778.0 / 1024.0, 2),
            "armE_hhsa_k8v4_steady_nvml_gib": round(22356.0 / 1024.0, 2),
        },
        "models_256k": {
            "gemma4_12b_qat_target_A": _model_entry(
                "google/gemma-4-12B-it-qat-q4_0-unquantized",
                weights_bf16_gib=22.28,   # verified 23,919,549,408 B safetensors
                weights_q4_gib=6.80,      # ~0.55 B/param incl. Q4_0 scales + BF16 embed/head
                n_global=8, hkv_global=1, d_global=512,
                n_swa=40, hkv_swa=8, d_swa=256, swa_win=1024,
                gdn_gib=0.0, has_k_eq_v=True, chunk_prefill_act_gib=12.5,
            ),
            "gemma4_26b_a4b_qat_target_B": _model_entry(
                "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized",
                weights_bf16_gib=48.50,   # ~26B params BF16 (all 128 experts resident!)
                weights_q4_gib=14.60,     # ~26B params real Q4_0 (~0.56 B/param incl. scales & embed)
                n_global=5, hkv_global=2, d_global=512,
                n_swa=25, hkv_swa=8, d_swa=256, swa_win=1024,
                gdn_gib=0.0, has_k_eq_v=True, chunk_prefill_act_gib=14.0,
            ),
            "qwen35_9b_foundation": _model_entry(
                "Qwen/Qwen3.5-9B-Base",
                weights_bf16_gib=17.56,   # measured 17,988 MiB
                weights_q4_gib=5.60,
                n_global=8, hkv_global=4, d_global=256,
                n_swa=0, hkv_swa=0, d_swa=0, swa_win=0,
                gdn_gib=0.048, has_k_eq_v=False, chunk_prefill_act_gib=15.4,
            ),
        },
        "moe_lookahead_overlap_projections": {
            "lfm25_8b_a1b_6global": _analyze_moe_lookahead_overlap(
                full_attention_layers=(2, 6, 10, 14, 18, 21),
                moe_ffn_us_per_layer=85.0, indexer_select_us=95.0, kv_prefetch_us=70.0,
            ),
            "gemma4_26b_a4b_5global": _analyze_moe_lookahead_overlap(
                full_attention_layers=(5, 11, 17, 23, 29),
                moe_ffn_us_per_layer=120.0, indexer_select_us=110.0, kv_prefetch_us=110.0,
            ),
        },
    }


def make_figures(matrix: dict[str, Any], feas: dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.5, "figure.dpi": 160})

    # === FIGURE 15: 7-Model Generalization Status Heatmap + 256K Memory Feasibility (Target A & B) ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8), gridspec_kw={"width_ratios": [1.18, 1.0]})

    m_names = list(matrix["models"].keys())
    dims = [
        ("architecture_discovery", "Arch\nDisc."),
        ("adapter_compatibility", "Adapter"),
        ("dense_parity", "Dense\nParity"),
        ("sparse_selection_quality", "Sparse\nQuality"),
        ("automatic_kc_calibration", "Auto\nCalib"),
        ("kv_compression", "KV\nComp"),
        ("kernel_support", "Kernel"),
        ("real_low_bit_support", "Real\nQ4_0"),
        ("multimodal_support", "Multi-\nmodal"),
        ("context_256k_readiness", "256K\nReady"),
    ]
    code_map = {"GPU-Verified": 3, "CPU-Verified": 2, "Implemented": 1, "Unsupported": 0}
    grid = np.zeros((len(m_names), len(dims)), dtype=int)
    for i, mn in enumerate(m_names):
        for j, (dk, _) in enumerate(dims):
            val = matrix["models"][mn][dk]
            for prefix, num in code_map.items():
                if val.startswith(prefix):
                    grid[i, j] = num
                    break
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#e5e7eb", "#fde68a", "#93c5fd", "#34d399"])
    ax1.imshow(grid, cmap=cmap, aspect="auto", vmin=0, vmax=3)
    lbl_short = {0: "Un", 1: "Impl", 2: "CPU", 3: "GPU"}
    for i in range(len(m_names)):
        for j in range(len(dims)):
            ax1.text(j, i, lbl_short[grid[i, j]], ha="center", va="center", fontsize=7.6, fontweight="bold", color="#111827")
    ax1.set_xticks(np.arange(len(dims)))
    ax1.set_xticklabels([dl for _, dl in dims], fontsize=7.8)
    ax1.set_yticks(np.arange(len(m_names)))
    ax1.set_yticklabels([m.replace(" (FINAL TARGET ", "\n(TARGET ").replace(" (Target A Precursor)", "\n(E2B Precursor)").replace(" (MoE Precursor)", "\n(MoE Precursor)") for m in m_names], fontsize=8.0)
    ax1.set_title("Cross-Model Generalization Status (GPU / CPU / Impl / Un)", fontweight="bold")

    # Right: Theoretical 256K Peak Chunked-Prefill VRAM for Target A (12B) & Target B (26B A4B)
    m12 = feas["models_256k"]["gemma4_12b_qat_target_A"]["scenarios"]
    m26 = feas["models_256k"]["gemma4_26b_a4b_qat_target_B"]["scenarios"]
    bar_spec = [
        ("12B BF16\nDense KV", m12["BF16_QAT_unquantized__Dense_BF16_KV"]["peak_chunked_prefill_vram_gib"], "#6b7280"),
        ("12B BF16\nShared INT4", m12["BF16_QAT_unquantized__HHSA_SharedProj_INT4"]["peak_chunked_prefill_vram_gib"], "#2563eb"),
        ("12B Q4_0\nShared INT4", m12["Real_Q4_0_runtime__HHSA_SharedProj_INT4"]["peak_chunked_prefill_vram_gib"], "#059669"),
        ("26B BF16\nDense KV", m26["BF16_QAT_unquantized__Dense_BF16_KV"]["peak_chunked_prefill_vram_gib"], "#9ca3af"),
        ("26B Q4_0\nDense KV", m26["Real_Q4_0_runtime__Dense_BF16_KV"]["peak_chunked_prefill_vram_gib"], "#d97706"),
        ("26B Q4_0\nShared INT4", m26["Real_Q4_0_runtime__HHSA_SharedProj_INT4"]["peak_chunked_prefill_vram_gib"], "#047857"),
    ]
    xb = np.arange(len(bar_spec))
    bs = ax2.bar(xb, [v for _, v, _ in bar_spec], color=[c for _, _, c in bar_spec], edgecolor="#111827", lw=0.7)
    ax2.axhline(32.0, color="#dc2626", ls="--", lw=1.2, label="RTX 5090 32 GB limit")
    ax2.axhline(80.0, color="#1d4ed8", ls="--", lw=1.2, label="H100 / A800 80 GB limit")
    for b, (_, v, _) in zip(bs, bar_spec):
        ax2.text(b.get_x() + b.get_width()/2, v + 1.0, f"{v:.1f}G", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([l for l, _, _ in bar_spec], fontsize=7.9)
    ax2.set_ylabel("Theoretical 256K Peak VRAM (GiB, chunk=4096)")
    ax2.set_title("256K Theoretical Peak VRAM: Target A (12B) & Target B (26B A4B)", fontweight="bold")
    ax2.set_ylim(0, 88)
    ax2.grid(True, axis="y", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.suptitle(
        "HHSA Model-Agnostic Realignment: 7-Model Readiness Matrix & Theoretical 256K Low-Bit Memory Feasibility\n"
        "(Strict separation: GPU-Verified vs CPU-Verified vs Implemented vs Unsupported; all 256K values theoretical until GPU tested)",
        fontsize=10.6,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG_DIR / "fig15_cross_model_capability_and_256k_memory_feasibility.png")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    matrix = build_7model_cross_model_matrix()
    feas = compute_256k_memory_feasibility()
    combined = {"cross_model_matrix": matrix, "feasibility_256k": feas}
    out_p = OUT_DIR / "cross_model_and_256k_feasibility.json"
    out_p.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    make_figures(matrix, feas)
    print("WROTE:", out_p)
    print("FIGURE:", FIG_DIR / "fig15_cross_model_capability_and_256k_memory_feasibility.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
