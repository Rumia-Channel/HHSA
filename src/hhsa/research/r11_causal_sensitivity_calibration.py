"""R11 — Causal Layer Sensitivity Calibration (`sum_l w_l * E_l(K_l, C_l)`, CPU, zero dev/test leakage).

Compares 7 sensitivity metrics for weighting per-layer sparse error E_l(K_l) on a trained 8-layer
heterogeneous LM evaluated strictly on an internal disjoint split of `train_corpus_v2/train.jsonl`
(32 fit docs, 12 `cal_train` docs, 12 unseen `cal_val` docs; NEVER touches `dev` or `sealed_test`):
  1. baseline_unweighted_output_rel_l2  (w_l = 1)
  2. layer_knockout_sensitivity         (single-layer severe-sparse knockout ΔNLL)
  3. single_layer_k_perturbation        (ΔNLL slope between K_low and K_high)
  4. final_logits_kl_divergence         (KL(p_logits_dense || p_logits_sparse_l))
  5. single_layer_dnll_sensitivity      (direct single-layer ΔNLL curve on cal_train)
  6. gradient_weighted_output_error     (w_l = ||∇_{o_l} L||_2 from ONE dense backward pass!)
  7. jacobian_probe_sensitivity         (Hutchinson Rademacher ||∂logits/∂o_l||_F probe)

Also separates:
  - Equal-budget swap interventions (L_a: +ΔK, L_b: -ΔK keeping sum K constant)
  - Isolated single-layer interventions (changing only L_a or only L_b)
  - Designs the exact clean 2x2 GPU factorial protocol ({L3 vs L11} x {C_stage4 vs C=32K})
    required to de-confound R7 Stage 4 vs Stage 4b on Qwen3.5-9B.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from hhsa.core.auto_budget_calibrator import LayerCurve, dynamic_programming_reference
from hhsa.research.r2_budget_optimization import (
    _TinyHeteroLM,
    _load_train_corpus_v2_internal_splits,
    _train_tiny_lm_on_train_corpus_v2,
)


def _compute_grad_and_jacobian_weights(model: _TinyHeteroLM, batch: torch.Tensor, eval_last_n: int = 24) -> tuple[dict[int, float], dict[int, float]]:
    """Compute (1) exact gradient norm ||∇_{o_l} L||_2 in ONE dense backward pass, and
    (2) Hutchinson Rademacher probe of ||∂logits/∂o_l||_F (Jacobian norm) on `cal_train`.
    """
    model.eval()
    B, T = batch.shape
    pos = torch.arange(T, device=batch.device).unsqueeze(0).expand(B, T)

    def _forward_capture(require_grad_o: bool = True) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        x = model.embed(batch) + model.pos_emb(pos)
        attn_outs: dict[int, torch.Tensor] = {}
        for lid, layer in enumerate(model.layers):
            h = layer.ln1(x)
            q = layer.q_proj(h).view(B, T, layer.n_heads, layer.head_dim).transpose(1, 2)
            k = layer.k_proj(h).view(B, T, layer.n_heads, layer.head_dim).transpose(1, 2)
            v = layer.v_proj(h).view(B, T, layer.n_heads, layer.head_dim).transpose(1, 2)
            scale = (1.0 / math.sqrt(layer.head_dim)) * layer.logit_temp
            sc = torch.matmul(q, k.transpose(-2, -1)) * scale
            causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
            p = F.softmax(sc.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf")), dim=-1)
            o = torch.matmul(p, v).transpose(1, 2).contiguous().view(B, T, layer.d_model)
            if require_grad_o:
                o.retain_grad()
            attn_outs[lid] = o
            x = x + layer.o_proj(o)
            x = x + layer.ffn2(F.silu(layer.ffn1(layer.ln2(x))))
        logits = model.lm_head(model.ln_f(x))
        return logits, attn_outs

    # 1) Gradient norm weight ||∇_{o_l} L||_2 via ONE dense backward pass (O(1) cost!)
    model.zero_grad(set_to_none=True)
    logits, outs = _forward_capture(require_grad_o=True)
    shift_logits = logits[:, -eval_last_n - 1 : -1, :].reshape(-1, model.vocab_size)
    shift_targets = batch[:, -eval_last_n:].reshape(-1)
    loss = F.cross_entropy(shift_logits, shift_targets)
    loss.backward()
    grad_weights: dict[int, float] = {}
    for lid, o in outs.items():
        g = o.grad[:, -eval_last_n:, :]
        # Multiply by ||o||_2 because E_l is *relative* L2 (||Δo|| / ||o||), so first-order ΔL <= ||∇_o L|| * ||o|| * rel_l2!
        grad_weights[lid] = float((g.norm(dim=-1) * o.detach()[:, -eval_last_n:, :].norm(dim=-1)).mean().item())

    # 2) Hutchinson Rademacher probe of Jacobian ||∂logits/∂o_l||_F * ||o_l||_2 (3 probes)
    rng = torch.Generator().manual_seed(1111)
    jac_accum = {lid: 0.0 for lid in range(len(model.layers))}
    n_probes = 3
    for _ in range(n_probes):
        model.zero_grad(set_to_none=True)
        logits_j, outs_j = _forward_capture(require_grad_o=True)
        sl = logits_j[:, -eval_last_n - 1 : -1, :]
        radem = (torch.randint(0, 2, sl.shape, generator=rng, dtype=torch.float32) * 2.0 - 1.0) / math.sqrt(sl.shape[-1])
        (sl * radem).sum().backward()
        for lid, o in outs_j.items():
            g = o.grad[:, -eval_last_n:, :]
            jac_accum[lid] += float((g.norm(dim=-1) * o.detach()[:, -eval_last_n:, :].norm(dim=-1)).mean().item()) / n_probes
    model.zero_grad(set_to_none=True)
    return grad_weights, jac_accum


@torch.no_grad()
def _eval_logits_and_nll(model: _TinyHeteroLM, batch: torch.Tensor, k_per_layer: dict[int, int] | None = None, eval_last_n: int = 24) -> tuple[float, torch.Tensor, dict[int, float]]:
    B, T = batch.shape
    pos = torch.arange(T, device=batch.device).unsqueeze(0).expand(B, T)
    x = model.embed(batch) + model.pos_emb(pos)
    rel_l2 = {}
    for lid, layer in enumerate(model.layers):
        kb = None if k_per_layer is None else k_per_layer.get(lid)
        x, m, _ = layer.forward_with_metrics(x, k_budget=kb, eval_last_n=eval_last_n)
        rel_l2[lid] = float(m["output_rel_l2"])
    logits = model.lm_head(model.ln_f(x))
    sl = logits[:, -eval_last_n - 1 : -1, :].reshape(-1, model.vocab_size)
    st = batch[:, -eval_last_n:].reshape(-1)
    nll = float(F.cross_entropy(sl, st).item())
    return nll, sl, rel_l2


def run_r11_study(out_dir: Path, train_jsonl: Path | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if train_jsonl is None:
        train_jsonl = Path.home() / "HHSA_artifacts" / "datasets" / "train_corpus_v2" / "train.jsonl"

    model = _TinyHeteroLM()
    train_stats = _train_tiny_lm_on_train_corpus_v2(model, train_jsonl)
    cal_train, cal_val, _ = _load_train_corpus_v2_internal_splits(train_jsonl)
    k_grid = [8, 16, 32, 64, 96, 128]
    n_layers = len(model.layers)

    dense_nll_tr, dense_logits_tr, _ = _eval_logits_and_nll(model, cal_train)
    dense_nll_va, _, _ = _eval_logits_and_nll(model, cal_val)
    p_dense_tr = F.softmax(dense_logits_tr, dim=-1)
    log_p_dense_tr = F.log_softmax(dense_logits_tr, dim=-1)

    # Measure per-layer curves strictly on `cal_train`
    rel_l2_tr: dict[int, list[float]] = {l: [] for l in range(n_layers)}
    dnll_tr: dict[int, list[float]] = {l: [] for l in range(n_layers)}
    kl_logits_tr: dict[int, list[float]] = {l: [] for l in range(n_layers)}
    dnll_va: dict[int, list[float]] = {l: [] for l in range(n_layers)}

    for lid in range(n_layers):
        for kv in k_grid:
            nll_t, lg_t, m_t = _eval_logits_and_nll(model, cal_train, k_per_layer={lid: kv})
            nll_v, _, _ = _eval_logits_and_nll(model, cal_val, k_per_layer={lid: kv})
            rel_l2_tr[lid].append(m_t[lid])
            dnll_tr[lid].append(nll_t - dense_nll_tr)
            dnll_va[lid].append(nll_v - dense_nll_va)
            log_p_sp = F.log_softmax(lg_t, dim=-1)
            kl = float((p_dense_tr * (log_p_dense_tr - log_p_sp)).sum(dim=-1).mean().item())
            kl_logits_tr[lid].append(max(0.0, kl))

    grad_w, jac_w = _compute_grad_and_jacobian_weights(model, cal_train)

    # Construct all 7 candidate weighting / objective schemes for `sum_l w_l * E_l(K_l)`
    knockout_w = {l: max(1e-4, dnll_tr[l][0]) for l in range(n_layers)}  # K=8 severe knockout ΔNLL
    k_perturb_w = {l: max(1e-4, dnll_tr[l][1] - dnll_tr[l][3]) for l in range(n_layers)}  # K=16 vs K=64 slope
    kl_w = {l: max(1e-4, kl_logits_tr[l][0]) for l in range(n_layers)}

    # Rank correlation of each sensitivity weight vs true unseen `cal_val` knockout ΔNLL across the 8 layers!
    true_val_ko = np.array([dnll_va[l][0] for l in range(n_layers)])
    weight_sets = {
        "1_baseline_unweighted_rel_l2": {l: 1.0 for l in range(n_layers)},
        "2_layer_knockout_weighted": knockout_w,
        "3_single_layer_k_perturb_weighted": k_perturb_w,
        "4_final_logits_kl_weighted": kl_w,
        "5_direct_single_layer_dnll": None,  # optimizes direct cal_train ΔNLL curves
        "6_gradient_weighted_rel_l2": grad_w,
        "7_jacobian_weighted_rel_l2": jac_w,
    }

    target_bk = 256  # mean K = 32 (25% of 128)
    method_results: dict[str, Any] = {}
    uniform_nll_va, _, _ = _eval_logits_and_nll(model, cal_val, k_per_layer={l: 32 for l in range(n_layers)})
    uniform_dnll_va = uniform_nll_va - dense_nll_va

    for mname, wmap in weight_sets.items():
        if wmap is None:
            curves = [
                LayerCurve(layer_idx=l, k_candidates=tuple(k_grid), output_rel_l2=tuple(max(0.0, x) for x in dnll_tr[l]))
                for l in range(n_layers)
            ]
            rho = float(spearmanr([dnll_tr[l][0] for l in range(n_layers)], true_val_ko).statistic)
        else:
            curves = [
                LayerCurve(
                    layer_idx=l,
                    k_candidates=tuple(k_grid),
                    output_rel_l2=tuple(float(wmap[l]) * float(e) for e in rel_l2_tr[l]),
                )
                for l in range(n_layers)
            ]
            if mname == "1_baseline_unweighted_rel_l2":
                rho = float(spearmanr([rel_l2_tr[l][0] for l in range(n_layers)], true_val_ko).statistic)
            else:
                rho = float(spearmanr([wmap[l] * rel_l2_tr[l][0] for l in range(n_layers)], true_val_ko).statistic)

        alloc = dynamic_programming_reference(curves, total_token_budget=target_bk)
        nll_va_joint, _, _ = _eval_logits_and_nll(model, cal_val, k_per_layer=alloc)
        dnll_joint = nll_va_joint - dense_nll_va
        additive_sum = sum(dnll_va[l][k_grid.index(alloc[l])] for l in range(n_layers))
        method_results[mname] = {
            "k_per_layer": {str(k): int(v) for k, v in sorted(alloc.items())},
            "weight_rank_corr_vs_val_knockout": round(0.0 if math.isnan(rho) else rho, 4),
            "unseen_val_joint_dnll": round(dnll_joint, 6),
            "gain_vs_uniform_dnll": round(dnll_joint - uniform_dnll_va, 6),
            "additive_single_layer_sum": round(additive_sum, 6),
            "cross_layer_amplification_ratio": round(dnll_joint / max(1e-8, abs(additive_sum)), 4),
        }

    # Explicit Intervention Decomposition: Equal-Budget Swap (L_low <-> L_crit) vs Isolated Single-Layer Changes!
    # Pick low-sensitivity trap layer L7 (diffuse, low o_proj) vs critical layer L2 (high o_proj)
    base_k = {l: 32 for l in range(n_layers)}
    base_nll, _, _ = _eval_logits_and_nll(model, cal_val, k_per_layer=base_k)
    only_l2_up, _, _ = _eval_logits_and_nll(model, cal_val, k_per_layer={**base_k, 2: 64})
    only_l7_down, _, _ = _eval_logits_and_nll(model, cal_val, k_per_layer={**base_k, 7: 8})
    swap_l7_to_l2, _, _ = _eval_logits_and_nll(model, cal_val, k_per_layer={**base_k, 2: 64, 7: 8})
    interventions = {
        "uniform_base_dnll": round(base_nll - dense_nll_va, 6),
        "isolated_L2_32_to_64_delta": round(only_l2_up - base_nll, 6),
        "isolated_L7_32_to_8_delta": round(only_l7_down - base_nll, 6),
        "sum_of_isolated_deltas": round((only_l2_up - base_nll) + (only_l7_down - base_nll), 6),
        "actual_equal_budget_swap_L7_to_L2_delta": round(swap_l7_to_l2 - base_nll, 6),
        "interaction_residual_swap_minus_sum": round((swap_l7_to_l2 - base_nll) - ((only_l2_up - base_nll) + (only_l7_down - base_nll)), 6),
    }

    # Clean 2x2 GPU Intervention Protocol to de-confound R7 Stage 4 vs Stage 4b on Qwen3.5-9B
    gpu_2x2_protocol = {
        "purpose": "De-confound L3->L11 K-swap from C={8K,16K}->C=32K expansion (Opus 5.5 audit finding)",
        "cells": [
            {"cell": "A_AutoK_LowC", "k": "L3=16K,L7=16K,L11=8K,rest=8K", "c": "Stage4 policy {3:16K,7:16K,15:8K,27:8K}", "status": "MEASURED in R7 Stage 4 (+0.0322, 11.051ms)"},
            {"cell": "B_AutoK_C32K", "k": "L3=16K,L7=16K,L11=8K,rest=8K", "c": "Uniform C=32K all leaders", "status": "GPU_NEEDED (~$0.35) — isolates pure C effect!"},
            {"cell": "C_SwapK_LowC", "k": "L3=8K,L7=16K,L11=16K,rest=8K", "c": "{3:8K,7:16K,15:8K,27:8K}", "status": "GPU_NEEDED (~$0.35) — isolates pure L3->L11 swap!"},
            {"cell": "D_SwapK_C32K", "k": "L3=8K,L7=16K,L11=16K,rest=8K", "c": "Uniform C=32K all leaders", "status": "MEASURED in R7 Stage 4b (-0.0097, 11.278ms)"},
        ],
        "isolated_single_layer_interventions": [
            "E_L3_only_16K_to_8K (total K drops 80K->72K, C fixed 32K)",
            "F_L11_only_8K_to_16K (total K rises 72K->80K, C fixed 32K)",
        ],
    }

    payload = {
        "schema": "hhsa_r11_causal_sensitivity_calibration_v1",
        "data_hygiene": "Strictly internal train_corpus_v2 split (32 fit, 12 cal_train, 12 cal_val); dev & sealed_test UNTOUCHED.",
        "tiny_lm_training": train_stats,
        "uniform_k32_unseen_val_dnll": round(uniform_dnll_va, 6),
        "methods_comparison": method_results,
        "swap_vs_isolated_intervention_decomposition": interventions,
        "qwen35_9b_2x2_deconfounding_gpu_protocol": gpu_2x2_protocol,
    }
    (out_dir / "r11_causal_sensitivity_calibration.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    res = run_r11_study(root / "runs" / "research_phase_20261221")
    print("Uniform K=32 unseen val ΔNLL:", res["uniform_k32_unseen_val_dnll"])
    for m, v in res["methods_comparison"].items():
        print(f"  {m:36s} | rho={v['weight_rank_corr_vs_val_knockout']:+.3f} | val_dNLL={v['unseen_val_joint_dnll']:+.5f} (vs unif {v['gain_vs_uniform_dnll']:+.5f}) | amp={v['cross_layer_amplification_ratio']:.3f}")
    print("Swap vs Isolated:", res["swap_vs_isolated_intervention_decomposition"])
