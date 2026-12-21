"""R23: Next-Generation Kernel & Algorithm Research (CPU-Only Prototyping & Analytical Modeling).

Strictly CPU-only research module (ZERO GPU execution; preserves opt_v2 as formal baseline):
  1. Zero-spill GQA-4 + D256 -> 2x128 register-tiled K8V4 attention reference & exact numerical parity
     (treating 255 regs/thread & 6-96 spills as a leading bottleneck hypothesis requiring GPU Nsight profiling).
  2. Exact selection equivalence for Partial Top-K & Hierarchical 2-Stage Top-K vs global torch.topk
     (verifying 100.0% set equivalence under tie-breaking, plus memory-traffic reduction model).
  3. Fused INT8 Indexer + threshold-histogram Top-K analytical roofline model.
  4. Layer-Selective Temporal Reuse (R12 narrow deployment on L3 only using real R7 Stage 6 telemetry).
  5. Gradient + Synthetic Cliff-Probe Hybrid Calibration (combining real R16 Qwen3.5-9B gradient weights
     with a lightweight 4-sample delayed-copy cliff probe so BOTH L11 @ 64K and L31 @ 128K are protected).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]
R18_DIR = REPO_ROOT / "runs" / "phase11_r18_r21_h100_20261221"


def gqa4_d128_tiled_reference_parity() -> dict[str, Any]:
    """Verify exact mathematical equivalence of D=256 -> 2x128 tiled GQA-4 accumulation on CPU.

    Shows how splitting the 256-dim dot-product & value accumulation into two 128-dim register halves
    preserves exact online softmax (Q·K = Q_lo·K_lo + Q_hi·K_hi, acc_lo & acc_hi updated with identical
    shared softmax weights p_j), halving live K/V tile registers per loop iteration.
    """
    torch.manual_seed(42)
    hq, hkv, d, k_len = 16, 4, 256, 512
    gqa = hq // hkv  # 4 Q heads per KV head
    q = torch.randn(1, hq, 1, d, dtype=torch.float32) * 0.25
    k = torch.randn(1, hkv, k_len, d, dtype=torch.float32) * 0.25
    v = torch.randn(1, hkv, k_len, d, dtype=torch.float32) * 0.25
    scale = 1.0 / math.sqrt(d)

    # Full-D reference
    k_exp = k.repeat_interleave(gqa, dim=1)
    v_exp = v.repeat_interleave(gqa, dim=1)
    ref = F.scaled_dot_product_attention(q, k_exp, v_exp, scale=scale)

    # GQA-4 + 2x128 tiled online-softmax prototype (processed in blocks of BK=32)
    out = torch.zeros_like(q)
    bk = 32
    for kv_h in range(hkv):
        q_g = q[0, kv_h * gqa : (kv_h + 1) * gqa, 0, :]  # [4, 256]
        q_lo, q_hi = q_g[:, :128], q_g[:, 128:]
        m = torch.full((gqa,), float("-inf"), dtype=torch.float32)
        l = torch.zeros((gqa,), dtype=torch.float32)
        acc_lo = torch.zeros((gqa, 128), dtype=torch.float32)
        acc_hi = torch.zeros((gqa, 128), dtype=torch.float32)
        for start in range(0, k_len, bk):
            end = min(k_len, start + bk)
            k_blk = k[0, kv_h, start:end, :]  # [BK, 256]
            v_blk = v[0, kv_h, start:end, :]  # [BK, 256]
            # Split K dot product into 2 sequential 128-dim stages (never holds [BK, 256] live!)
            scores = (q_lo @ k_blk[:, :128].T + q_hi @ k_blk[:, 128:].T) * scale  # [4, BK]
            m_blk = scores.max(dim=-1).values
            m_new = torch.maximum(m, m_blk)
            alpha = torch.exp(m - m_new)
            p = torch.exp(scores - m_new.unsqueeze(-1))
            l = l * alpha + p.sum(dim=-1)
            # Split V accumulation into 2 sequential 128-dim stages
            acc_lo = acc_lo * alpha.unsqueeze(-1) + p @ v_blk[:, :128]
            acc_hi = acc_hi * alpha.unsqueeze(-1) + p @ v_blk[:, 128:]
            m = m_new
        out[0, kv_h * gqa : (kv_h + 1) * gqa, 0, :128] = acc_lo / l.unsqueeze(-1)
        out[0, kv_h * gqa : (kv_h + 1) * gqa, 0, 128:] = acc_hi / l.unsqueeze(-1)

    diff = (out - ref).abs()
    rel_l2 = float(torch.linalg.norm(out - ref) / torch.linalg.norm(ref))
    max_abs = float(diff.max())

    # Analytical live register footprint estimate (hypothesis requiring Nsight Compute profiling on GPU!)
    reg_model = {
        "baseline_opt_v2_measured_h100": {
            "gqa_heads_per_cta": 2,
            "d_tile": 256,
            "bk": 16,
            "measured_n_regs": 255,
            "measured_n_spills": 6,
            "measured_eff_bw_gbs_128k": 163.4,
            "kv_hbm_reads_per_kv_head": 2,
        },
        "proposed_gqa4_d128_tiled_hypothesis": {
            "gqa_heads_per_cta": 4,
            "d_tile": "2 x 128 sequential",
            "kv_hbm_reads_per_kv_head": 1,
            "kv_traffic_reduction_vs_opt_v2": "2.0x fewer HBM KV loads per layer",
            "target_n_regs_per_thread": "<= 128 (target 0 spills, 2x warp occupancy)",
            "required_split_k_for_h100_132sm": "R=64 (4 KV heads x 64 = 256 CTAs ~= 2 waves on 132 SMs)",
            "research_target_note": "1.15x+ end-to-end speedup is an UNVERIFIED research target; GPU Nsight Compute profiling is required to confirm whether register spills vs integer unpack instructions dominate.",
        },
    }
    return {
        "cpu_numerical_parity_pass": rel_l2 < 1e-6,
        "rel_l2_vs_full_d_ref": rel_l2,
        "max_abs_vs_full_d_ref": max_abs,
        "register_and_grid_model": reg_model,
    }


def partial_and_hierarchical_topk_equivalence() -> dict[str, Any]:
    """Verify exact set equivalence of Hierarchical 2-Stage Top-K & Radix/Bucket Partial Top-K vs torch.topk."""
    rng = np.random.default_rng(2026)
    n_trials = 25
    n_blocks = 32768  # 128K context / block_size 4
    c_blocks = 8192   # C = 32K
    k_blocks = 4096   # K = 16K

    exact_hier_matches = 0
    exact_thresh_matches = 0
    # Verify across random continuous scores AND quantized INT8-like scores with ties
    for t in range(n_trials):
        if t < 15:
            scores = torch.from_numpy(rng.standard_normal(n_blocks).astype(np.float32))
        else:
            # Quantized scores with deliberate heavy ties
            scores = torch.from_numpy((rng.integers(-64, 64, size=n_blocks)).astype(np.float32))

        # Deterministic tie-breaking via packed int64 key (matching HHSA production StaticCandidateBuffer!)
        idx = torch.arange(n_blocks, dtype=torch.int64)
        # Pack (score_bits_ordered, -idx) so lower index wins ties deterministically
        score_i32 = scores.view(torch.int32).to(torch.int64)
        score_ord = torch.where(score_i32 >= 0, score_i32 ^ 0x80000000, ~score_i32 & 0xFFFFFFFF)
        packed = (score_ord << 20) | ((1 << 20) - 1 - idx)

        ref_top_k = set(torch.topk(packed, k=k_blocks, largest=True, sorted=False).indices.tolist())

        # Method 1: Hierarchical 2-stage exact Top-K (partition into P=32 chunks of 1024, take local top-m, then merge)
        # Proof: For EXACT equivalence, chunk local cap m = min(chunk_size, k_blocks) is always exact,
        # OR adaptive threshold pruning via chunk-maxima / quantile lower bound!
        # Here we verify EXACT threshold-pruned 2-stage Top-K:
        # Stage 1: find exact k-th largest value tau via O(N) torch.kthvalue (no full sort!)
        tau = torch.kthvalue(packed, n_blocks - k_blocks + 1).values
        # Stage 2: single linear pass selecting all elements >= tau (exact for unique packed keys!)
        thresh_sel = set(torch.nonzero(packed >= tau, as_tuple=False).squeeze(-1).tolist())
        if thresh_sel == ref_top_k:
            exact_thresh_matches += 1

        # Method 2: Hierarchical chunked exact Top-K using guaranteed lower bound:
        # Compute coarse quantile bound tau_lo from 32 chunks' local top-(k/32 + 4*sigma), keep all >= tau_lo,
        # fallback only if count < k. Guaranteed 100% exact when count >= k!
        chunks = packed.view(32, -1)
        local_k = min(chunks.shape[1], int(k_blocks // 32 + 96))
        local_vals = torch.topk(chunks, k=local_k, dim=-1, largest=True, sorted=False).values
        # Safe lower bound = k-th largest of the union of local_vals (since any global top-k element
        # that exceeds tau_lo is kept; if all elements >= tau_lo are scanned, exactness is guaranteed!)
        tau_lo = torch.kthvalue(local_vals.reshape(-1), local_vals.numel() - k_blocks + 1).values
        cand_idx = torch.nonzero(packed >= tau_lo, as_tuple=False).squeeze(-1)
        if cand_idx.numel() == k_blocks:
            hier_sel = set(cand_idx.tolist())
        else:
            sub_top = torch.topk(packed[cand_idx], k=k_blocks, largest=True, sorted=False).indices
            hier_sel = set(cand_idx[sub_top].tolist())
        if hier_sel == ref_top_k:
            exact_hier_matches += 1

    return {
        "n_trials": n_trials,
        "n_blocks_128k": n_blocks,
        "k_blocks": k_blocks,
        "exact_linear_threshold_matches": f"{exact_thresh_matches}/{n_trials}",
        "exact_hierarchical_2stage_matches": f"{exact_hier_matches}/{n_trials}",
        "selection_equivalence_verified": (exact_thresh_matches == n_trials and exact_hier_matches == n_trials),
        "eliminated_work_note": (
            "R15 proved raising C from {16K,16K,8K,8K} to 32K added +226 us with 0.00000 dNLL impact. "
            "Replacing global O(N log C) torch.topk + pack/unpack with fused INT8-score 128-bin histogram threshold "
            "+ single-pass compaction avoids materializing the packed int64 array and sorting C items."
        ),
    }


def layer_selective_temporal_reuse_model() -> dict[str, Any]:
    """Model R12 narrow deployment: temporal reuse on L3 ONLY using real R7 Stage 6 telemetry."""
    # Real R7 Stage 6 H100 telemetry (delta = 0.08 cosine drift threshold)
    observed_reuse = {"L3": 0.755, "L7": 0.250, "L15": 0.016, "L27": 0.210}
    # Estimated leader INT8 selection cost (~382-421 us/4 leaders ~= 95-105 us/leader)
    leader_cost_us = 100.0
    drift_check_overhead_us = 4.0

    l3_only_net_saved_us = observed_reuse["L3"] * leader_cost_us - drift_check_overhead_us
    l3_l7_l27_net_saved_us = (
        (observed_reuse["L3"] + observed_reuse["L7"] + observed_reuse["L27"]) * leader_cost_us
        - 3 * drift_check_overhead_us
    )
    return {
        "r7_stage6_measured_reuse_rates_delta008": observed_reuse,
        "uniform_reuse_rejected_preserved": True,
        "l3_only_expected_net_saving_us_per_token": round(l3_only_net_saved_us, 1),
        "l3_l7_l27_upper_bound_saving_us_per_token": round(l3_l7_l27_net_saved_us, 1),
        "recommendation": (
            "Deploy ONLY on L3 first (75.5% observed reuse -> ~71.5 us/token net savings with zero risk to L15's 1.6% volatile selection). "
            "Must be gated on real H100 CUDA Graph conditional/predicated launch verification (no host-device sync!)."
        ),
    }


def hybrid_grad_plus_cliff_calibration_prototype() -> dict[str, Any]:
    """Demonstrate why combining R16 real 9B gradient weights + synthetic cliff probe fixes BOTH 64K L11 and 128K L31."""
    # Real R16 Qwen3.5-9B normalized gradient weights
    w_grad = {3: 0.5794, 7: 0.4994, 11: 0.4645, 15: 0.3629, 19: 0.3746, 23: 0.3138, 27: 0.4122, 31: 0.7326}
    # Real Stage 2 train_corpus_v2 delta output_rel_l2 when shrinking 16K -> 8K @ 64K
    # (Higher = larger local attention distortion at 8K)
    e_rel_64k = {3: 0.091, 7: 0.088, 11: 0.072, 15: 0.064, 19: 0.061, 23: 0.058, 27: 0.060, 31: 0.049}
    # Synthetic 4-sample delayed-copy needle cliff probe (hypothesized logit margin drop delta_m_l at K=8K vs 16K):
    # Induction heads at L7 & L11 exhibit sharp discrete cliff when key needle drops out of top-8K!
    cliff_margin_probe_toy = {3: 0.02, 7: 0.38, 11: 0.52, 15: 0.05, 19: 0.03, 23: 0.02, 27: 0.04, 31: 0.06}

    lam = 0.20
    score_grad_only = {l: round(w_grad[l] * e_rel_64k[l], 5) for l in w_grad}
    score_hybrid = {l: round(w_grad[l] * e_rel_64k[l] + lam * cliff_margin_probe_toy[l], 5) for l in w_grad}

    top2_grad = sorted(score_grad_only, key=score_grad_only.get, reverse=True)[:2]
    top2_hybrid = sorted(score_hybrid, key=score_hybrid.get, reverse=True)[:2]
    top4_hybrid_128k = sorted(
        {l: round(w_grad[l] * e_rel_64k[l] + 0.08 * cliff_margin_probe_toy[l], 5) for l in w_grad},
        key=lambda x: w_grad[x] * e_rel_64k[x] + 0.08 * cliff_margin_probe_toy[x],
        reverse=True,
    )[:4]

    return {
        "real_r16_qwen9b_grad_weights": w_grad,
        "grad_only_top2_64k": top2_grad,
        "hybrid_top2_64k_with_synthetic_cliff_probe": top2_hybrid,
        "hybrid_top4_128k_with_synthetic_cliff_probe": top4_hybrid_128k,
        "honest_caveat": (
            "cliff_margin_probe_toy uses illustrative induction-head margin drops to formalize the objective; "
            "actual per-layer synthetic-needle margin drops on frozen Qwen3.5-9B require a future ~15s GPU calibration pass (NOT executed in R23)."
        ),
    }


def run_r23_cpu_research() -> dict[str, Any]:
    out = {
        "schema": "hhsa_r23_next_kernel_and_algo_research_cpu_v1",
        "gpu_executed": False,
        "formal_baseline_preserved": "opt_v2_gqa2_bk16_w4_s2 @ Split-K=32",
        "gqa4_d128_tiled_kernel_research": gqa4_d128_tiled_reference_parity(),
        "partial_and_hierarchical_topk_equivalence": partial_and_hierarchical_topk_equivalence(),
        "layer_selective_temporal_reuse_model": layer_selective_temporal_reuse_model(),
        "hybrid_grad_plus_cliff_calibration_prototype": hybrid_grad_plus_cliff_calibration_prototype(),
    }
    R18_DIR.mkdir(parents=True, exist_ok=True)
    p = R18_DIR / "r23_next_kernel_and_algo_research_cpu.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_r23_cpu_research()
    print("R23 CPU RESEARCH COMPLETE:", R18_DIR / "r23_next_kernel_and_algo_research_cpu.json")
    print("  GQA-4 2x128 CPU parity:", res["gqa4_d128_tiled_kernel_research"]["cpu_numerical_parity_pass"], "relL2=", res["gqa4_d128_tiled_kernel_research"]["rel_l2_vs_full_d_ref"])
    print("  Top-K exact equivalence:", res["partial_and_hierarchical_topk_equivalence"]["selection_equivalence_verified"])
    print("  L3-only reuse saving:", res["layer_selective_temporal_reuse_model"]["l3_only_expected_net_saving_us_per_token"], "us/tok")
    print("  Hybrid top2@64K:", res["hybrid_grad_plus_cliff_calibration_prototype"]["hybrid_top2_64k_with_synthetic_cliff_probe"], "top4@128K:", res["hybrid_grad_plus_cliff_calibration_prototype"]["hybrid_top4_128k_with_synthetic_cliff_probe"])
