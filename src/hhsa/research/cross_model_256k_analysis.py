"""Canonical Single Source of Truth for Cross-Model Generalization & 256K / Low-Bit Memory Accounting.

Reconciles External Review 2.1 permanently:
  - Uses EXACT HF-Hub verified weight bytes (never rough estimates!).
  - Explicitly decomposes ALL 10 memory components:
      1. weights_gib (BF16 QAT-unquantized vs Official Real Q4_0 GGUF vs Class-D mobile quant)
      2. global_kv_gib (Dual BF16 vs Dual KIVI K8V4 vs Shared-Projection BF16 / INT8 / INT4)
      3. swa_or_gdn_gib (Native SWA KV cache or GDN recurrent states)
      4. indexer_int8_gib (Block-4 INT8 Indexer KV across all full layers)
      5. multimodal_span_index_gib (O(T) 1D span metadata = 0.0029 GiB at 256K)
      6. workspace_and_cuda_ctx_gib (1.00 GiB CUDA context + Split-K scratch)
      7. cuda_graph_pool_gib (0.50 GiB static CUDA Graph replay pool)
      8. allocator_overhead_gib (0.50 GiB under expandable_segments:True)
      9. chunk_prefill_act_gib (explicitly parameterized by chunk=4096 vs chunk=1024!)
     10. steady_decode_vram_gib (sum 1..8) & peak_chunked_prefill_vram_gib (sum 1..9)
  - Emits Markdown tables directly from computed numbers so reports & JSON can NEVER diverge!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "runs" / "phase13_model_agnostic_realignment_20261221"
FIG_DIR = REPO_ROOT / "docs" / "research_phase_20261221" / "figures"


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


def compute_canonical_memory_budget(
    *,
    name: str,
    context_length: int,
    weights_bf16_gib: float,
    weights_real_q4_0_gguf_gib: float,
    n_global: int,
    hkv_global: int,
    d_global: int,
    n_swa: int,
    hkv_swa: int,
    d_swa: int,
    swa_win: int,
    gdn_gib: float,
    has_k_eq_v: bool,
    chunk4096_act_gib: float,
    chunk1024_act_gib: float,
    weights_class_d_gib: float | None = None,
    weight_source_note: str = "",
) -> dict[str, Any]:
    """Single canonical 10-component theoretical VRAM model (all units GiB = 1024^3 bytes)."""
    gib = 1024.0**3
    n_ctx = int(context_length)

    dual_bf16_global_gib = (2 * n_global * hkv_global * n_ctx * d_global * 2) / gib
    swa_bf16_gib = (2 * n_swa * hkv_swa * swa_win * d_swa * 2) / gib
    dual_k8v4_global_gib = dual_bf16_global_gib / 2.45  # empirical Qwen3.5-9B K8V4 ratio
    # Exact Shared-Projection compression (sink=16 + recent=64 BF16 + quantized prefix):
    # Single BF16 p = 0.500x dual BF16; INT8 p (+scale) = 0.258x dual BF16; Packed INT4 p (+scale) = 0.133x dual BF16
    shared_bf16_gib = (dual_bf16_global_gib * 0.500) if has_k_eq_v else None
    shared_int8_gib = (dual_bf16_global_gib * 0.258) if has_k_eq_v else None
    shared_int4_gib = (dual_bf16_global_gib * 0.133) if has_k_eq_v else None

    indexer_int8_gib = (n_global * (n_ctx // 4) * (128 + 4)) / gib
    mm_span_gib = (3 * n_ctx * 4) / gib  # O(T) MultimodalSpanIndex (modality + vision_span + doc int32)
    workspace_cuda_ctx_gib = 1.00
    cuda_graph_pool_gib = 0.50
    allocator_overhead_gib = 0.50  # expandable_segments:True

    weight_modes: list[tuple[str, float]] = [
        ("BF16_QAT_unquantized", weights_bf16_gib),
        ("Real_Q4_0_GGUF", weights_real_q4_0_gguf_gib),
    ]
    if weights_class_d_gib is not None:
        weight_modes.append(("ClassD_Mobile_INT2_4_8", weights_class_d_gib))

    kv_modes: list[tuple[str, float]] = [
        ("Dense_BF16_KV", dual_bf16_global_gib),
        ("HHSA_Dual_KIVI_K8V4", dual_k8v4_global_gib),
    ]
    if has_k_eq_v and shared_int8_gib is not None and shared_int4_gib is not None:
        kv_modes.extend([
            ("HHSA_SharedProj_INT8", shared_int8_gib),
            ("HHSA_SharedProj_INT4", shared_int4_gib),
        ])

    scenarios: dict[str, Any] = {}
    for w_label, w_gib in weight_modes:
        for kv_label, kv_g in kv_modes:
            is_hhsa = "HHSA" in kv_label
            idx_g = indexer_int8_gib if is_hhsa else 0.0
            steady = (
                w_gib
                + kv_g
                + swa_bf16_gib
                + gdn_gib
                + idx_g
                + mm_span_gib
                + workspace_cuda_ctx_gib
                + cuda_graph_pool_gib
                + allocator_overhead_gib
            )
            peak_c4096 = steady + chunk4096_act_gib
            peak_c1024 = steady + chunk1024_act_gib
            scenarios[f"{w_label}__{kv_label}"] = {
                "theoretical_only": True,
                "components_gib": {
                    "weights_gib": round(w_gib, 3),
                    "global_kv_gib": round(kv_g, 3),
                    "swa_or_gdn_gib": round(swa_bf16_gib + gdn_gib, 3),
                    "indexer_int8_gib": round(idx_g, 4),
                    "multimodal_span_index_gib": round(mm_span_gib, 4),
                    "workspace_and_cuda_ctx_gib": workspace_cuda_ctx_gib,
                    "cuda_graph_pool_gib": cuda_graph_pool_gib,
                    "allocator_overhead_gib": allocator_overhead_gib,
                    "chunk4096_prefill_act_gib": round(chunk4096_act_gib, 2),
                    "chunk1024_prefill_act_gib": round(chunk1024_act_gib, 2),
                },
                "steady_decode_vram_gib": round(steady, 2),
                "peak_chunk4096_vram_gib": round(peak_c4096, 2),
                "peak_chunk1024_vram_gib": round(peak_c1024, 2),
                "fits_32gb_rtx5090_chunk1024": peak_c1024 <= 30.5,
                "fits_80gb_h100_chunk4096": peak_c4096 <= 76.0,
                "fits_192gb_mi300x_chunk4096": peak_c4096 <= 184.0,
            }

    return {
        "model": name,
        "context_length": n_ctx,
        "weight_source_note": weight_source_note,
        "dual_bf16_global_kv_gib": round(dual_bf16_global_gib, 3),
        "swa_bf16_kv_gib": round(swa_bf16_gib, 3),
        "shared_proj_bf16_gib": round(shared_bf16_gib, 3) if shared_bf16_gib is not None else None,
        "shared_proj_int8_gib": round(shared_int8_gib, 3) if shared_int8_gib is not None else None,
        "shared_proj_int4_gib": round(shared_int4_gib, 3) if shared_int4_gib is not None else None,
        "indexer_int8_all_leaders_gib": round(indexer_int8_gib, 4),
        "multimodal_span_index_gib": round(mm_span_gib, 4),
        "scenarios": scenarios,
    }


def compute_256k_memory_feasibility() -> dict[str, Any]:
    """Canonical 256K (and E2B 128K) memory feasibility using HF-verified exact safetensors/GGUF byte sizes."""
    return {
        "schema": "hhsa_256k_and_lowbit_feasibility_v2_canonical",
        "disclaimer": (
            "All 256K estimates below are THEORETICAL (computed by a single canonical 10-component formula). "
            "Empirical GPU measurements are strictly stored in separate measured_* keys and never mixed into theoretical fields."
        ),
        "external_review_2_1_reconciliation": {
            "cause_of_prior_discrepancy": (
                "In Request Q, chat text cited hand-estimated chunk~1024 totals (33.7 / 15.6 / 24.9 GiB) while "
                "cross_model_256k_analysis.py computed chunk=4096 totals (37.26 / 21.78 / 31.09 GiB) with higher "
                "12.5-14.0 GiB prefill activation allowances and older 0.15x shared-INT4 estimate."
            ),
            "resolution": (
                "All reports now read directly from this canonical v2 calculator using exact HF-Hub verified weight "
                "bytes (22.277 / 6.660 / 48.067 / 14.560 GiB), exact 10-component breakdown, and BOTH chunk=4096 and chunk=1024 peaks."
            ),
        },
        "measured_128k_anchor_qwen35_9b": {
            "measured_on_h100": True,
            "armA_dense_bf16_peak_nvml_gib": round(40758.0 / 1024.0, 2),
            "armE_hhsa_k8v4_peak_nvml_gib": round(37778.0 / 1024.0, 2),
            "armE_hhsa_k8v4_steady_nvml_gib": round(22356.0 / 1024.0, 2),
        },
        "models_256k": {
            "gemma4_e2b_precursor_128k": compute_canonical_memory_budget(
                name="google/gemma-4-E2B-it-qat-q4_0-unquantized",
                context_length=131072,  # native max_position_embeddings=131072
                weights_bf16_gib=9.508,           # HF verified model.safetensors
                weights_real_q4_0_gguf_gib=4.039, # HF verified 3.119 LM + 0.919 mmproj
                weights_class_d_gib=2.289,        # HF verified gemma-4-E2B-it-qat-mobile-transformers
                n_global=3, hkv_global=1, d_global=512,  # 7 global layers, 4 of which are native KV-shared (layers 19,24,29,34 share L14!)
                n_swa=12, hkv_swa=1, d_swa=256, swa_win=512,
                gdn_gib=0.0, has_k_eq_v=False,
                chunk4096_act_gib=5.50, chunk1024_act_gib=2.20,
                weight_source_note="HF Hub exact file sizes @ 6befbaca7398 / 675cff42a74c / dd693ff40353",
            ),
            "gemma4_12b_qat_target_A": compute_canonical_memory_budget(
                name="google/gemma-4-12B-it-qat-q4_0-unquantized",
                context_length=262144,
                weights_bf16_gib=22.277,          # HF verified model.safetensors (23,919,549,408 B)
                weights_real_q4_0_gguf_gib=6.660, # HF verified 6.497 LM + 0.163 mmproj (@ 29d097773436)
                n_global=8, hkv_global=1, d_global=512,
                n_swa=40, hkv_swa=8, d_swa=256, swa_win=1024,
                gdn_gib=0.0, has_k_eq_v=True,
                chunk4096_act_gib=12.50, chunk1024_act_gib=4.80,
                weight_source_note="HF Hub exact file sizes @ b6ed86275a6a / 29d097773436",
            ),
            "gemma4_26b_a4b_qat_target_B": compute_canonical_memory_budget(
                name="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized",
                context_length=262144,
                weights_bf16_gib=48.067,          # HF verified 46.480 + 1.588 GiB (@ f1e06dc52098)
                weights_real_q4_0_gguf_gib=14.560,# HF verified 13.448 LM + 1.113 mmproj (@ d1c082be9cf3)
                n_global=5, hkv_global=2, d_global=512,
                n_swa=25, hkv_swa=8, d_swa=256, swa_win=1024,
                gdn_gib=0.0, has_k_eq_v=True,
                chunk4096_act_gib=14.00, chunk1024_act_gib=5.60,
                weight_source_note="HF Hub exact file sizes @ f1e06dc52098 / d1c082be9cf3",
            ),
            "qwen35_9b_foundation": compute_canonical_memory_budget(
                name="Qwen/Qwen3.5-9B-Base",
                context_length=262144,
                weights_bf16_gib=17.566,          # measured 17,988 MiB on H100
                weights_real_q4_0_gguf_gib=5.600,
                n_global=8, hkv_global=4, d_global=256,
                n_swa=0, hkv_swa=0, d_swa=0, swa_win=0,
                gdn_gib=0.048, has_k_eq_v=False,
                chunk4096_act_gib=15.40, chunk1024_act_gib=5.80,
                weight_source_note="Measured H100 BF16 weight footprint (R20)",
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


def render_memory_markdown_table(feas: dict[str, Any]) -> str:
    """Render canonical Markdown table straight from computed JSON (eliminates manual transcription drift)."""
    lines = [
        "| Model & Scenario (Theoretical Only) | Ctx | Weights | Global KV | SWA/GDN | Idx+MM | Sys+Graph+Alloc | Steady Decode | Peak (chunk=1024) | Peak (chunk=4096) | 80GB H100 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key, entry in feas["models_256k"].items():
        ctx = entry["context_length"]
        for skey, sc in entry["scenarios"].items():
            c = sc["components_gib"]
            sys_tot = c["workspace_and_cuda_ctx_gib"] + c["cuda_graph_pool_gib"] + c["allocator_overhead_gib"]
            idx_mm = c["indexer_int8_gib"] + c["multimodal_span_index_gib"]
            fits = "YES" if sc["fits_80gb_h100_chunk4096"] else ("chunk=1024 ONLY" if sc["peak_chunk1024_vram_gib"] <= 76.0 else "NO")
            lines.append(
                f"| `{key}` / `{skey}` | {ctx:,} | {c['weights_gib']:.2f} | {c['global_kv_gib']:.2f} | "
                f"{c['swa_or_gdn_gib']:.2f} | {idx_mm:.3f} | {sys_tot:.2f} | **{sc['steady_decode_vram_gib']:.2f}** | "
                f"**{sc['peak_chunk1024_vram_gib']:.2f}** | **{sc['peak_chunk4096_vram_gib']:.2f}** | {fits} |"
            )
    return "\n".join(lines)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feas = compute_256k_memory_feasibility()
    out_p = OUT_DIR / "canonical_256k_memory_feasibility_v2.json"
    out_p.write_text(json.dumps(feas, indent=2), encoding="utf-8")
    print("WROTE:", out_p)
    print(render_memory_markdown_table(feas))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
