"""R3 — Sparsity x Quantization Interaction Analysis (CPU reference + 7 stress distributions).

Evaluates the COMPLETE 9-arm matrix (distinct IDs R3-A..R3-I so existing P3 A–G definitions
remain untouched):
  R3-A  : Dense BF16 (exact FP32 ground truth vs BF16 reference)
  R3-B1 : Dense + KIVI K8V4 KV
  R3-B2 : Dense + KIVI K4V4 KV
  R3-C  : HHSA BF16 + BF16 Indexer
  R3-D  : HHSA BF16 + INT8 Indexer
  R3-E  : HHSA K8V4 + BF16 Indexer
  R3-F  : HHSA K8V4 + INT8 Indexer
  R3-G  : HHSA K4V4 + BF16 Indexer
  R3-H  : HHSA K4V4 + INT8 Indexer

Tests 7 distinct adversarial/realistic distributions:
  1. isotropic_gaussian
  2. heavy_tail_student_t
  3. channel_outliers_50x     (LLM-like persistent key-channel outliers)
  4. low_entropy_needle       (sharp sparse attention, 1-2 blocks dominate)
  5. high_entropy_diffuse     (flat long-range attention, like Qwen3.5 L27/L31)
  6. near_tie_topk_boundary   (logits clustered around the Top-K cutoff!)
  7. extreme_value_norms      (1% tokens carry 100x ||v||)

Separately decomposes:
  - Sparse selection error E_sparse
  - KV quantization error on fixed support E_kv
  - Indexer INT8 quantization error (ranking swap rate, Jaccard, output delta E_idx)
  - Compound interaction term I = E_joint - (E_sparse + E_kv + E_idx)
    (negative -> sub-additive / partial cancellation; positive -> super-additive amplification)
  - Tightness ratio of theoretical triangle upper bound: empirical / theoretical_bound
  - Split-K numerical reduction error across R in {1, 4, 8, 16, 32}
  - Multi-layer (8-layer) cross-layer error propagation under residual connections
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def _kivi_quant_dequant_k_per_channel(k: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    """KIVI per-channel Key quantization along token groups of size `group_size` (FP16-safe scale >= 1e-4)."""
    # k: [H, S, D] float32
    H, S, D = k.shape
    pad = (group_size - (S % group_size)) % group_size
    if pad:
        k_pad = F.pad(k, (0, 0, 0, pad))
    else:
        k_pad = k
    n_g = k_pad.shape[1] // group_size
    kg = k_pad.view(H, n_g, group_size, D)
    qmax = float((1 << bits) - 1)
    kmin = kg.amin(dim=2, keepdim=True)
    kmax = kg.amax(dim=2, keepdim=True)
    # Match production FP16-safe clamp_min(1e-4)
    scale = ((kmax - kmin) / qmax).clamp_min(1e-4).to(torch.float16).to(torch.float32)
    zp = kmin.clamp(-65504.0, 65504.0).to(torch.float16).to(torch.float32)
    q = torch.round((kg - zp) / scale).clamp(0.0, qmax)
    deq = (q * scale + zp).view(H, n_g * group_size, D)
    return deq[:, :S, :]


def _kivi_quant_dequant_v_per_token(v: torch.Tensor, bits: int) -> torch.Tensor:
    """KIVI per-token Value quantization across head_dim D (FP16-safe scale >= 1e-4)."""
    # v: [H, S, D] float32
    qmax = float((1 << bits) - 1)
    vmin = v.amin(dim=-1, keepdim=True)
    vmax = v.amax(dim=-1, keepdim=True)
    scale = ((vmax - vmin) / qmax).clamp_min(1e-4).to(torch.float16).to(torch.float32)
    zp = vmin.clamp(-65504.0, 65504.0).to(torch.float16).to(torch.float32)
    q = torch.round((v - zp) / scale).clamp(0.0, qmax)
    return q * scale + zp


def _int8_sym_quant_dequant(x: torch.Tensor) -> torch.Tensor:
    """Symmetric per-row INT8 quantization (matching StaticPrePaddedInt8KeyCache)."""
    scale = (x.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-6)
    q = torch.round(x / scale).clamp(-127.0, 127.0)
    return q * scale


def _generate_distribution(
    name: str,
    *,
    H: int = 8,
    S: int = 1024,
    D: int = 128,
    block_size: int = 4,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (q [H, 1, D], k [H, S, D], v [H, S, D], q_idx [4, D_idx], k_blk [S//r, D_idx])."""
    g = torch.Generator().manual_seed(seed)
    n_blk = S // block_size
    d_idx = 64
    q = torch.randn(H, 1, D, generator=g)
    k = torch.randn(H, S, D, generator=g)
    v = torch.randn(H, S, D, generator=g)

    if name == "isotropic_gaussian":
        pass
    elif name == "heavy_tail_student_t":
        # Student-t with df=2.5 via normal / sqrt(chi2 / df)
        chi_k = torch.randn(H, S, 3, generator=g).pow(2).sum(dim=-1, keepdim=True).clamp_min(0.15) / 2.5
        chi_v = torch.randn(H, S, 3, generator=g).pow(2).sum(dim=-1, keepdim=True).clamp_min(0.15) / 2.5
        k = k / chi_k.sqrt()
        v = v / chi_v.sqrt()
    elif name == "channel_outliers_50x":
        # Persistent massive outliers on 4 key channels (classic LLM smoothquant/KIVI regime)
        k[:, :, :4] = k[:, :, :4] * 50.0 + 35.0
        q[:, :, :4] = q[:, :, :4] * 0.25
    elif name == "low_entropy_needle":
        # 2 needle blocks aligned strongly with q, rest background noise
        k = k * 0.4
        needle_pos = [120, 121, 122, 123, 640, 641, 642, 643]
        for pos in needle_pos:
            k[:, pos, :] = q[:, 0, :] * 1.45 + 0.05 * torch.randn(H, D, generator=g)
        v[:, needle_pos, :] = v[:, needle_pos, :] * 3.0
    elif name == "high_entropy_diffuse":
        # Small logits -> near-uniform softmax across entire S (like Qwen3.5 L27/L31)
        q = q * 0.22
        k = k * 0.22
    elif name == "near_tie_topk_boundary":
        # Construct block scores tightly clustered right near the K=128 cutoff (margin ~ 0.004)
        q_dir = F.normalize(q[:, 0, :], dim=-1)  # [H, D]
        k = k * 0.15
        # Tokens 0..511 sit right near the boundary with tiny gap 0.004
        for blk in range(n_blk):
            amp = 2.0 + (0.004 if blk < 32 else (-0.004 if blk < 64 else -1.5))
            k[:, blk * block_size : (blk + 1) * block_size, :] += amp * q_dir.unsqueeze(1)
    elif name == "extreme_value_norms":
        # 1% of non-top-logit tokens have 100x value vector norms!
        extreme_pos = torch.arange(7, S, 100)
        v[:, extreme_pos, :] = v[:, extreme_pos, :] * 100.0
    else:
        raise ValueError(f"Unknown distribution {name}")

    # Build aligned Indexer representation (4 MQA heads, d_idx=64) correlated with true head-averaged block logits
    # so Indexer reflects realistic trained HHSA ranking (imperfect but strongly correlated with true block mass)
    true_logits = torch.matmul(q, k.transpose(-2, -1)).squeeze(1) / math.sqrt(D)  # [H, S]
    true_blk_score = true_logits.mean(dim=0).view(n_blk, block_size).mean(dim=-1)  # [n_blk]
    # Embed true_blk_score along a clean direction + orthogonal noise in d_idx=64
    q_idx = torch.randn(4, d_idx, generator=g) * 0.25
    dir_vec = F.normalize(q_idx.mean(dim=0), dim=0)  # [d_idx]
    k_blk = torch.randn(n_blk, d_idx, generator=g) * 0.12 + true_blk_score.unsqueeze(-1) * dir_vec.unsqueeze(0)
    # For channel outliers, also inject an outlier channel into k_blk to test INT8 Indexer sensitivity!
    if name == "channel_outliers_50x":
        k_blk[:, 0] = k_blk[:, 0] * 30.0
    return q, k, v, q_idx, k_blk


def _exact_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, keep_mask: torch.BoolTensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    D = q.shape[-1]
    logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)  # [H, 1, S]
    if keep_mask is not None:
        logits = logits.masked_fill(~keep_mask.view(1, 1, -1), float("-inf"))
    p = F.softmax(logits, dim=-1)
    out = torch.matmul(p, v)  # [H, 1, D]
    return out, p


def _splitk_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, keep_mask: torch.BoolTensor, num_splits: int) -> torch.Tensor:
    """Emulate Split-K Flash/Triton partial online-softmax accumulation in BF16 inputs + FP32 LSE reduction."""
    D = q.shape[-1]
    idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
    ks = k[:, idx, :].to(torch.bfloat16).to(torch.float32)
    vs = v[:, idx, :].to(torch.bfloat16).to(torch.float32)
    qs = q.to(torch.bfloat16).to(torch.float32)
    K_eff = int(idx.numel())
    chunks = torch.chunk(torch.arange(K_eff), min(num_splits, max(1, K_eff)))
    part_outs = []
    part_lses = []
    for ch in chunks:
        lg = torch.matmul(qs, ks[:, ch, :].transpose(-2, -1)) / math.sqrt(D)
        m = lg.amax(dim=-1, keepdim=True)
        ex = torch.exp(lg - m)
        l = ex.sum(dim=-1, keepdim=True)
        lse = m + torch.log(l.clamp_min(1e-30))
        po = torch.matmul(ex / l.clamp_min(1e-30), vs[:, ch, :])
        part_outs.append(po)
        part_lses.append(lse)
    lses = torch.stack(part_lses, dim=0)  # [R, H, 1, 1]
    outs = torch.stack(part_outs, dim=0)  # [R, H, 1, D]
    lse_max = lses.amax(dim=0, keepdim=True)
    w = torch.exp(lses - lse_max)
    w = w / w.sum(dim=0, keepdim=True).clamp_min(1e-30)
    return (w * outs).sum(dim=0)


def _select_blocks_from_indexer(
    q_idx: torch.Tensor,
    k_blk: torch.Tensor,
    *,
    k_blocks: int,
    block_size: int,
    S: int,
    int8_indexer: bool,
) -> tuple[torch.BoolTensor, torch.LongTensor]:
    """Select Top-K blocks via BF16 or INT8 Indexer scoring (ReLU weighted sum across MQA heads)."""
    if int8_indexer:
        q_use = _int8_sym_quant_dequant(q_idx)
        k_use = _int8_sym_quant_dequant(k_blk)
    else:
        q_use = q_idx.to(torch.bfloat16).to(torch.float32)
        k_use = k_blk.to(torch.bfloat16).to(torch.float32)
    scores = F.relu(torch.matmul(q_use, k_use.transpose(0, 1))).sum(dim=0)  # [n_blk]
    top_blk = torch.topk(scores, k=k_blocks, dim=0).indices
    mask = torch.zeros(S, dtype=torch.bool)
    for b in top_blk.tolist():
        mask[b * block_size : (b + 1) * block_size] = True
    return mask, top_blk


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(((a - b).norm() / b.norm().clamp_min(1e-8)).item())


def run_r3_analysis(out_dir: Path) -> dict[str, Any]:
    """Execute complete R3 9-arm x 7-distribution + Split-K + 8-layer propagation analysis."""
    out_dir.mkdir(parents=True, exist_ok=True)
    distributions = [
        "isotropic_gaussian",
        "heavy_tail_student_t",
        "channel_outliers_50x",
        "low_entropy_needle",
        "high_entropy_diffuse",
        "near_tie_topk_boundary",
        "extreme_value_norms",
    ]
    S, D, H, block_size, k_blocks = 1024, 128, 8, 4, 32  # K = 128 tokens (12.5% of S=1024)
    n_trials = 6

    per_dist: dict[str, Any] = {}
    for dname in distributions:
        arm_errs: dict[str, list[float]] = {
            k: [] for k in ("R3-A_dense_bf16", "R3-B1_dense_k8v4", "R3-B2_dense_k4v4",
                            "R3-C_hhsa_bf16_bf16idx", "R3-D_hhsa_bf16_int8idx",
                            "R3-E_hhsa_k8v4_bf16idx", "R3-F_hhsa_k8v4_int8idx",
                            "R3-G_hhsa_k4v4_bf16idx", "R3-H_hhsa_k4v4_int8idx")
        }
        jaccards: list[float] = []
        swap_rates: list[float] = []
        inter_k8v4_int8: list[float] = []
        inter_k4v4_int8: list[float] = []
        tightness_k8v4_int8: list[float] = []
        tightness_k4v4_int8: list[float] = []
        splitk_errs: dict[int, list[float]] = {r: [] for r in (1, 4, 8, 16, 32)}

        for t in range(n_trials):
            q, k, v, q_idx, k_blk = _generate_distribution(dname, H=H, S=S, D=D, block_size=block_size, seed=3000 + t)
            out_fp32, p_dense = _exact_attention(q, k, v)

            # Quantized KV tensors
            k_bf16 = k.to(torch.bfloat16).to(torch.float32)
            v_bf16 = v.to(torch.bfloat16).to(torch.float32)
            q_bf16 = q.to(torch.bfloat16).to(torch.float32)
            k_k8 = _kivi_quant_dequant_k_per_channel(k, bits=8, group_size=64)
            k_k4 = _kivi_quant_dequant_k_per_channel(k, bits=4, group_size=64)
            v_v4 = _kivi_quant_dequant_v_per_token(v, bits=4)

            # Dense arms
            out_a, _ = _exact_attention(q_bf16, k_bf16, v_bf16)
            out_b1, _ = _exact_attention(q_bf16, k_k8, v_v4)
            out_b2, _ = _exact_attention(q_bf16, k_k4, v_v4)

            # Selection masks
            mask_bf16, blk_bf16 = _select_blocks_from_indexer(q_idx, k_blk, k_blocks=k_blocks, block_size=block_size, S=S, int8_indexer=False)
            mask_int8, blk_int8 = _select_blocks_from_indexer(q_idx, k_blk, k_blocks=k_blocks, block_size=block_size, S=S, int8_indexer=True)

            s_b = set(blk_bf16.tolist())
            s_i = set(blk_int8.tolist())
            jac = len(s_b & s_i) / max(1, len(s_b | s_i))
            swap = 1.0 - (len(s_b & s_i) / float(k_blocks))
            jaccards.append(jac)
            swap_rates.append(swap)

            # HHSA arms
            out_c, _ = _exact_attention(q_bf16, k_bf16, v_bf16, mask_bf16)
            out_d, _ = _exact_attention(q_bf16, k_bf16, v_bf16, mask_int8)
            out_e, _ = _exact_attention(q_bf16, k_k8, v_v4, mask_bf16)
            out_f, _ = _exact_attention(q_bf16, k_k8, v_v4, mask_int8)
            out_g, _ = _exact_attention(q_bf16, k_k4, v_v4, mask_bf16)
            out_h, _ = _exact_attention(q_bf16, k_k4, v_v4, mask_int8)

            e_a = _rel_l2(out_a, out_fp32)
            e_b1 = _rel_l2(out_b1, out_fp32)
            e_b2 = _rel_l2(out_b2, out_fp32)
            e_c = _rel_l2(out_c, out_fp32)
            e_d = _rel_l2(out_d, out_fp32)
            e_e = _rel_l2(out_e, out_fp32)
            e_f = _rel_l2(out_f, out_fp32)
            e_g = _rel_l2(out_g, out_fp32)
            e_h = _rel_l2(out_h, out_fp32)

            for nm, val in (
                ("R3-A_dense_bf16", e_a), ("R3-B1_dense_k8v4", e_b1), ("R3-B2_dense_k4v4", e_b2),
                ("R3-C_hhsa_bf16_bf16idx", e_c), ("R3-D_hhsa_bf16_int8idx", e_d),
                ("R3-E_hhsa_k8v4_bf16idx", e_e), ("R3-F_hhsa_k8v4_int8idx", e_f),
                ("R3-G_hhsa_k4v4_bf16idx", e_g), ("R3-H_hhsa_k4v4_int8idx", e_h),
            ):
                arm_errs[nm].append(val)

            # Isolated components for additive vs amplification decomposition:
            # E_sparse = ||out_c - out_fp32|| / ||out_fp32||
            # E_kv_on_S = ||out_e - out_c|| / ||out_fp32|| (for K8V4), ||out_g - out_c|| / ||out_fp32|| (for K4V4)
            # E_idx_on_bf16 = ||out_d - out_c|| / ||out_fp32||
            norm_ref = float(out_fp32.norm().clamp_min(1e-8).item())
            e_kv8_s = float((out_e - out_c).norm().item()) / norm_ref
            e_kv4_s = float((out_g - out_c).norm().item()) / norm_ref
            e_idx_s = float((out_d - out_c).norm().item()) / norm_ref
            sum_8 = e_c + e_kv8_s + e_idx_s
            sum_4 = e_c + e_kv4_s + e_idx_s
            inter_k8v4_int8.append(e_f - sum_8)
            inter_k4v4_int8.append(e_h - sum_4)

            # Analytical theoretical upper bound using EXACT swapped attention mass (symmetric difference of masks!)
            # + Lipschitz softmax bound 2*||Δlogits||_inf * ||V||_max:
            dropped_mass = float((p_dense * (~mask_bf16).view(1, 1, -1).float()).sum(dim=-1).mean().item())
            swapped_mask = mask_bf16 ^ mask_int8
            swapped_mass = float((p_dense * swapped_mask.view(1, 1, -1).float()).sum(dim=-1).mean().item())
            vmax_ratio = float((v.norm(dim=-1).amax() / out_fp32.norm(dim=-1).mean().clamp_min(1e-8)).item())
            dk8_inf = float((torch.matmul(q, (k_k8 - k).transpose(-2, -1)).abs().amax() / math.sqrt(D)).item())
            dk4_inf = float((torch.matmul(q, (k_k4 - k).transpose(-2, -1)).abs().amax() / math.sqrt(D)).item())
            dv4_ratio = float(((v_v4 - v).norm(dim=-1).amax() / out_fp32.norm(dim=-1).mean().clamp_min(1e-8)).item())
            bound_8 = max(1e-8, 2.0 * dropped_mass * vmax_ratio + 2.0 * dk8_inf * vmax_ratio + dv4_ratio + 2.0 * swapped_mass * vmax_ratio)
            bound_4 = max(1e-8, 2.0 * dropped_mass * vmax_ratio + 2.0 * dk4_inf * vmax_ratio + dv4_ratio + 2.0 * swapped_mass * vmax_ratio)
            tightness_k8v4_int8.append(e_f / bound_8)
            tightness_k4v4_int8.append(e_h / bound_4)

            # Split-K numerical error vs single-pass FP32 on identical K8V4 sparse support
            for R in (1, 4, 8, 16, 32):
                out_sk = _splitk_attention(q_bf16, k_k8, v_v4, mask_bf16, num_splits=R)
                splitk_errs[R].append(_rel_l2(out_sk, out_e))

        per_dist[dname] = {
            "mean_rel_l2": {k: round(float(np.mean(v)), 6) for k, v in arm_errs.items()},
            "max_rel_l2": {k: round(float(np.max(v)), 6) for k, v in arm_errs.items()},
            "int8_vs_bf16_indexer_jaccard": round(float(np.mean(jaccards)), 4),
            "int8_vs_bf16_topk_swap_rate": round(float(np.mean(swap_rates)), 4),
            "compound_interaction_k8v4_int8": round(float(np.mean(inter_k8v4_int8)), 6),
            "compound_interaction_k4v4_int8": round(float(np.mean(inter_k4v4_int8)), 6),
            "interaction_regime_k8v4_int8": (
                "sub_additive_or_cancellation" if float(np.mean(inter_k8v4_int8)) < -1e-4
                else ("super_additive_amplification" if float(np.mean(inter_k8v4_int8)) > 1e-4 else "nearly_additive")
            ),
            "theoretical_bound_tightness_k8v4_int8": round(float(np.mean(tightness_k8v4_int8)), 6),
            "theoretical_bound_tightness_k4v4_int8": round(float(np.mean(tightness_k4v4_int8)), 6),
            "splitk_rel_l2_vs_single_pass": {str(R): round(float(np.mean(vals)), 8) for R, vals in splitk_errs.items()},
        }

    # Multi-layer (8-layer) residual propagation test (does compound error grow linearly or exponentially across depth?)
    g = torch.Generator().manual_seed(999)
    D_prop = 128
    # Simulate 8 full-attention layers interleaved with residual scaling alpha=0.35 + LayerNorm
    x_dense = torch.randn(1, 1, D_prop, generator=g)
    x_k8v4_int8 = x_dense.clone()
    x_k4v4_int8 = x_dense.clone()
    x_bf16_sparse = x_dense.clone()
    depth_curve = []
    for layer in range(8):
        W_q = torch.randn(D_prop, D_prop, generator=g) / math.sqrt(D_prop)
        W_o = torch.randn(D_prop, D_prop, generator=g) / math.sqrt(D_prop)
        k_l = torch.randn(1, 512, D_prop, generator=g)
        v_l = torch.randn(1, 512, D_prop, generator=g)
        k_l[:, :, :4] = k_l[:, :, :4] * 25.0  # realistic channel outliers
        k_k8 = _kivi_quant_dequant_k_per_channel(k_l, bits=8, group_size=64)
        k_k4 = _kivi_quant_dequant_k_per_channel(k_l, bits=4, group_size=64)
        v_v4 = _kivi_quant_dequant_v_per_token(v_l, bits=4)

        def _step_state(x_in: torch.Tensor, k_use: torch.Tensor, v_use: torch.Tensor, sparse: bool, int8_idx: bool) -> torch.Tensor:
            xn = F.layer_norm(x_in, (D_prop,))
            ql = torch.matmul(xn, W_q)  # [1, 1, D]
            if not sparse:
                o, _ = _exact_attention(ql, k_use, v_use)
            else:
                q_s = _int8_sym_quant_dequant(ql[0]) if int8_idx else ql[0]
                k_blk_l = k_l[0].view(128, 4, D_prop).mean(dim=1)
                k_s = _int8_sym_quant_dequant(k_blk_l) if int8_idx else k_blk_l
                sc = torch.matmul(q_s, k_s.transpose(0, 1)).squeeze(0)
                top = torch.topk(sc, k=16).indices
                m = torch.zeros(512, dtype=torch.bool)
                for b in top.tolist():
                    m[b * 4 : (b + 1) * 4] = True
                o, _ = _exact_attention(ql, k_use, v_use, m)
            return x_in + 0.35 * torch.matmul(o, W_o)

        x_dense = _step_state(x_dense, k_l, v_l, sparse=False, int8_idx=False)
        x_bf16_sparse = _step_state(x_bf16_sparse, k_l, v_l, sparse=True, int8_idx=False)
        x_k8v4_int8 = _step_state(x_k8v4_int8, k_k8, v_v4, sparse=True, int8_idx=True)
        x_k4v4_int8 = _step_state(x_k4v4_int8, k_k4, v_v4, sparse=True, int8_idx=True)
        depth_curve.append({
            "layer": layer + 1,
            "hhsa_bf16_rel_l2": round(_rel_l2(x_bf16_sparse, x_dense), 5),
            "hhsa_k8v4_int8_rel_l2": round(_rel_l2(x_k8v4_int8, x_dense), 5),
            "hhsa_k4v4_int8_rel_l2": round(_rel_l2(x_k4v4_int8, x_dense), 5),
        })

    payload = {
        "schema": "hhsa_r3_sparsity_quant_interaction_v1",
        "setup": {"H": H, "S": S, "D": D, "block_size": block_size, "K": k_blocks * block_size, "n_trials": n_trials},
        "distributions": per_dist,
        "cross_layer_8layer_propagation_outliers": depth_curve,
    }
    (out_dir / "r3_interaction_analysis.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    res = run_r3_analysis(root / "runs" / "research_phase_20261221")
    for dname, info in res["distributions"].items():
        m = info["mean_rel_l2"]
        print(
            f"{dname:24s} | C(bf16)={m['R3-C_hhsa_bf16_bf16idx']:.4f} "
            f"F(K8V4+I8)={m['R3-F_hhsa_k8v4_int8idx']:.4f} "
            f"H(K4V4+I8)={m['R3-H_hhsa_k4v4_int8idx']:.4f} "
            f"B2(D+K4V4)={m['R3-B2_dense_k4v4']:.4f} | "
            f"Jac={info['int8_vs_bf16_indexer_jaccard']:.3f} "
            f"Int8={info['compound_interaction_k8v4_int8']:+.4f} "
            f"Tight8={info['theoretical_bound_tightness_k8v4_int8']:.4f}"
        )
    print("8-layer propagation:", res["cross_layer_8layer_propagation_outliers"])
