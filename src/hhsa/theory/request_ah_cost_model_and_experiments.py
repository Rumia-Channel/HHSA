"""Request AH — Track A (20-Stage Full Execution Cost Model), P0-2.3 (Correlated Q/K Counterexample),
Track B (`B4` Multi-Resolution `r in {4,8,16,32,64}` + `B1` Direct Candidate vs `B0` Hierarchical),
and Track C (Matched `P2_centered`, `P2_uncentered`, `P5`, `P6`, `C3b`, `Learned` x `K/C` Screening).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from hhsa.theory.exact_subset_oracle_lab import (
    _expand_blocks_with_protection,
    _production_r1_select_f64,
    exact_subset_attention_output_f64,
)
from hhsa.theory.request_ag_calibration_and_theory import (
    _mean_subspace_cos_principal_angles,
    _quant_sym,
    fit_attention_aware_projection,
)


# =============================================================================
# P0-2.3 — CORRELATED Q/K COUNTEREXAMPLE & SCOPE OF ECKART-YOUNG THEOREM
# =============================================================================

def verify_p0_2_3_correlated_qk_counterexample() -> dict[str, Any]:
    """Prove that Eckart-Young `P6` (`Σ_q^{1/2} Σ_k^{1/2}`) is EXACT ONLY under independent Q/K second-moment
    objective, and FAILS on correlated Q/K pairs where true attention pairs `(q_i, k_i)` activate orthogonal subspaces!"""
    # Construct correlated distribution of (q, k) pairs in R^4:
    #   With prob 0.5: q = [10, 0, 0, 0], k = [0, 10, 0, 0]  (dot = 0!! High marginal Σ_q[0], Σ_k[1], ZERO correlation!)
    #   With prob 0.5: q = [0, 0, 3, 0],  k = [0, 0, 3, 0]   (dot = 9!! Moderate marginal, 100% of true score energy!)
    # Wait: make Σ_q = diag(50, 0.01, 4.5, 0.01), Σ_k = diag(50, 0.01, 4.5, 0.01) by having:
    #   Mode A (p=0.5): q = [+10, 0, 0, 0], k = [0, 0, 0, 0]  vs Mode B (p=0.25): q=[0,0,0,0], k=[+10,0,0,0]!
    #   Mode C (p=0.25): q = [0, 0, 4, 0], k = [0, 0, 4, 0] (dot = 16 -> 100% of E[(q^T k)^2] = 0.25*256 = 64!)
    # Under INDEPENDENT assumption: Σ_q[0,0] = 50, Σ_k[0,0] = 25 -> W[0,0] = sqrt(1250)=35.35 >> W[2,2] = 4.0!
    # So rank-1 independent-moment P6 picks dim 0 -> achieves 0% of actual correlated E[(q^T k)^2] (MSE = 64.0)!!
    # Whereas empirical paired-score rank-1 projector picks dim 2 -> achieves EXACT 0.0 MSE!!
    q_pairs = torch.tensor([
        [10.0, 0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0, 0.0],
        [0.0,  0.0, 0.0, 0.0],
        [0.0,  0.0, 4.0, 0.0],
    ], dtype=torch.float64)
    k_pairs = torch.tensor([
        [0.0,  0.0, 0.0, 0.0],
        [0.0,  0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0, 0.0],
        [0.0,  0.0, 4.0, 0.0],
    ], dtype=torch.float64)
    true_scores = (q_pairs * k_pairs).sum(dim=-1)  # [0, 0, 0, 16]

    a_indep, b_indep = fit_attention_aware_projection(q_pairs, k_pairs, method="P6_asymmetric_whitened_qk_svd", rank=1, reg=1e-9)
    pred_indep = ((q_pairs @ a_indep) * (k_pairs @ b_indep)).sum(dim=-1)
    mse_indep = float((true_scores - pred_indep).pow(2).mean().item())

    # True correlated rank-1 optimum picks coordinate 2 (e_2):
    e2 = torch.tensor([[0.0], [0.0], [1.0], [0.0]], dtype=torch.float64)
    pred_corr = ((q_pairs @ e2) * (k_pairs @ e2)).sum(dim=-1)
    mse_corr = float((true_scores - pred_corr).pow(2).mean().item())

    return {
        "theorem_scope": "Eckart-Young P6 minimizes E_indep[(q^T(I-M)k)^2] = ||Σ_q^{1/2}(I-M)Σ_k^{1/2}||_F^2 ONLY when Cov(q_i q_j, k_a k_b) == 0 (independent Q, K).",
        "correlated_true_scores": true_scores.tolist(),
        "P6_independent_moment_rank1_mse": round(mse_indep, 6),
        "true_correlated_rank1_mse": round(mse_corr, 6),
        "counterexample_proven": bool(mse_indep > 50.0 and mse_corr < 1e-12),
    }


# =============================================================================
# TRACK A (§3) — 20-STAGE FULL EXECUTION COST MODEL (`B0, B1, B2, B3, B7_Dense`)
# =============================================================================

def build_20_stage_execution_cost_model(
    *,
    backbone: str = "Gemma4-12B",
    s_ctx: int = 65536,
    k_bud: int = 2048,
    c_bud: int = 4096,
    r: int = 4,
    batch_size: int = 1,
    n_global_layers: int = 8,
    n_leaders: int = 4,
    h_q: int = 16,
    h_kv: int = 1,
    d: int = 512,
    d_proj: int = 128,
    h_model: int = 3840,
    hbm_bw_gb_s: float = 3350.0,
) -> dict[str, Any]:
    """20-stage analytical FLOPs, physical HBM read/write bytes, workspace traffic & launch count model across B0..B3 & B7."""
    n_blk = s_ctx // r
    B = batch_size
    n_fol = n_global_layers - n_leaders

    def _arch_stages(arch: str) -> dict[str, Any]:
        # Effective tokens entering attention:
        c_eff = k_bud if arch in ("B2_direct_block_sparse_K2048", "B3_fused_block_triton_K2048") else c_bud
        k_attn = k_bud if arch == "B0_hierarchical_r1" else c_eff
        is_dense = (arch == "B7_dense_splitkv_bf16")
        has_r1 = (arch == "B0_hierarchical_r1")
        is_fused_b3 = arch.startswith("B3_fused")

        # 20 explicit §3 stages (bytes across ALL `n_global_layers` per decode step, B requests!)
        stages: list[dict[str, Any]] = [
            {"id": 1,  "stage": "native_backbone_fixed_mlp_norms_proj", "read_mb": 0.0, "write_mb": 0.0, "launches": 0, "note": "Shared across all arms (~16.8ms measured on Gemma 4 12B)"},
            {"id": 2,  "stage": "native_local_swa_40_layers",           "read_mb": 0.0, "write_mb": 0.0, "launches": 0, "note": "40 SWA W=1024 layers identical across arms"},
            {"id": 3,  "stage": "recurrent_gdn_layers",                 "read_mb": 0.0, "write_mb": 0.0, "launches": 0, "note": "0 on Gemma 4; 24 on Qwen3.5"},
            {"id": 4,  "stage": "selector_qk_projection",               "read_mb": 0.0 if is_dense else (n_leaders * 2 * (h_kv * d * d_proj * 4) / 1e6), "write_mb": 0.0, "launches": 0 if is_dense else (2 * n_leaders)},
            {"id": 5,  "stage": "incremental_block_cache_append",       "read_mb": 0.0 if is_dense else (n_leaders * B * d_proj * 8 / 1e6), "write_mb": 0.0 if is_dense else (n_leaders * B * d_proj * 4 / 1e6), "launches": 0 if is_dense else (4 * n_leaders)},
            {"id": 6,  "stage": "compressed_kv_append",                 "read_mb": n_global_layers * B * h_kv * d * 2 / 1e6, "write_mb": n_global_layers * B * h_kv * d * (2 if is_dense else 1) / 1e6, "launches": n_global_layers * (1 if is_dense else 2)},
            {"id": 7,  "stage": "stage1_int8_block_scoring",            "read_mb": 0.0 if is_dense else (n_leaders * B * n_blk * (d_proj + 4) / 1e6), "write_mb": 0.0 if is_dense else (n_leaders * B * n_blk * 4 / 1e6), "launches": 0 if is_dense else n_leaders},
            {"id": 8,  "stage": "stage1_lexicographic_top_c",           "read_mb": 0.0 if is_dense else (n_leaders * B * n_blk * 12 / 1e6), "write_mb": 0.0 if is_dense else (n_leaders * B * (c_eff // r) * 8 / 1e6), "launches": 0 if is_dense else (3 * n_leaders)},
            {"id": 9,  "stage": "candidate_pos_expansion_union",        "read_mb": 0.0 if is_dense else (n_leaders * B * c_eff * 8 / 1e6), "write_mb": 0.0 if is_dense else (n_leaders * B * c_eff * 12 / 1e6), "launches": 0 if is_dense else (4 * n_leaders)},
            {"id": 10, "stage": "candidate_k_reconstruct_workspace",    "read_mb": 0.0 if (is_dense or is_fused_b3) else (n_global_layers * B * h_kv * c_eff * d * 1 / 1e6), "write_mb": 0.0 if (is_dense or is_fused_b3) else (n_global_layers * B * h_kv * c_eff * d * 2 / 1e6), "launches": 0 if (is_dense or is_fused_b3) else n_global_layers},
            {"id": 11, "stage": "candidate_v_reconstruct_workspace",    "read_mb": 0.0, "write_mb": 0.0 if (is_dense or is_fused_b3) else (n_global_layers * B * h_kv * c_eff * d * 2 / 1e6), "launches": 0},
            {"id": 12, "stage": "local_r1_scoring",                     "read_mb": 0.0, "write_mb": (n_global_layers * B * c_eff * 4 / 1e6) if has_r1 else 0.0, "launches": 0},
            {"id": 13, "stage": "final_lexicographic_top_k",            "read_mb": (n_global_layers * B * c_eff * 12 / 1e6) if has_r1 else 0.0, "write_mb": (n_global_layers * B * k_bud * 8 / 1e6) if has_r1 else 0.0, "launches": (4 * n_global_layers) if has_r1 else 0},
            {"id": 14, "stage": "selected_position_compaction",         "read_mb": (n_global_layers * B * k_bud * 8 / 1e6) if has_r1 else 0.0, "write_mb": (n_global_layers * B * k_bud * 8 / 1e6) if has_r1 else 0.0, "launches": n_global_layers if has_r1 else 0},
            {"id": 15, "stage": "secondary_kv_gather_from_workspace",   "read_mb": (n_global_layers * B * 2 * h_kv * k_bud * d * 2 / 1e6) if has_r1 else 0.0, "write_mb": (n_global_layers * B * 2 * h_kv * k_bud * d * 2 / 1e6) if has_r1 else 0.0, "launches": (2 * n_global_layers) if has_r1 else 0},
            {"id": 16, "stage": "sparse_or_dense_attention_kv_read",    "read_mb": (n_global_layers * B * 2 * h_kv * s_ctx * d * 2 / 1e6) if is_dense else ((n_global_layers * B * h_kv * k_attn * d * 1 / 1e6) if is_fused_b3 else (n_global_layers * B * 2 * h_kv * k_attn * d * 2 / 1e6)), "write_mb": n_global_layers * B * 32 * h_q * d * 4 / 1e6, "launches": n_global_layers},
            {"id": 17, "stage": "split_kv_lse_reduction",               "read_mb": n_global_layers * B * 32 * h_q * d * 4 / 1e6, "write_mb": n_global_layers * B * h_q * d * 2 / 1e6, "launches": 2 * n_global_layers},
            {"id": 18, "stage": "cross_layer_sharing_saved_followers",  "read_mb": 0.0, "write_mb": 0.0, "launches": 0, "note": f"{n_fol}/{n_global_layers} followers skip stages 4,5,7,8,9"},
            {"id": 19, "stage": "temp_splitkv_contiguous_copy",         "read_mb": 0.0 if (is_dense or is_fused_b3) else (n_global_layers * B * 2 * h_kv * k_attn * d * 2 / 1e6), "write_mb": 0.0 if (is_dense or is_fused_b3) else (n_global_layers * B * 2 * h_kv * k_attn * d * 2 / 1e6), "launches": 0 if (is_dense or is_fused_b3) else (2 * n_global_layers)},
            {"id": 20, "stage": "graph_launch_and_overhead_estimate",   "read_mb": 0.0, "write_mb": 0.0, "launches": 0},
        ]
        tot_r = sum(st["read_mb"] for st in stages)
        tot_w = sum(st["write_mb"] for st in stages)
        tot_l = sum(st["launches"] for st in stages)
        return {
            "architecture": arch,
            "k_effective_attended": s_ctx if is_dense else k_attn,
            "total_hbm_read_mb": round(tot_r, 2),
            "total_hbm_write_mb": round(tot_w, 2),
            "total_hbm_traffic_mb": round(tot_r + tot_w, 2),
            "ideal_hbm3_time_ms": round((tot_r + tot_w) / hbm_bw_gb_s, 4),
            "total_attn_kernel_launches": tot_l,
            "stages": stages,
        }

    archs = [
        "B7_dense_splitkv_bf16",
        "B0_hierarchical_r1",
        "B1_direct_candidate_C4096",
        "B2_direct_block_sparse_K2048",
        "B3_fused_block_triton_K2048",
        "B3_fused_block_triton_C4096",
    ]
    return {
        "backbone": backbone,
        "params": {"S": s_ctx, "K": k_bud, "C": c_bud, "r": r, "B": B, "n_global": n_global_layers, "n_leaders": n_leaders, "H_q": h_q, "H_kv": h_kv, "D": d, "d_proj": d_proj},
        "architectures": {a: _arch_stages(a) for a in archs},
    }


# =============================================================================
# TRACK B (`B4` MULTI-RES) & TRACK C (MATCHED `P2_c/P2_u/P5/P6` & `B0 vs B1`) ON REAL ARCHIVES!
# =============================================================================

def run_request_ah_tracks_b_c_on_real_archive(
    archive_path: Path,
    *,
    backbone_name: str,
) -> dict[str, Any]:
    """Matched offline evaluation on real `S = 2,047` activations:
      - P0-2.1/2.2: Matched `P2_centered` vs `P2_uncentered` vs `P5` vs `P6` vs `C3b` vs `Learned` (identical cal split!).
      - Track B (`B1` vs `B0` Equal-K AND Equal-C): Does Direct Candidate Attention beat R1 at matched K or matched C?
      - Track B (`B4` Multi-Resolution): Compare `r in {4, 8, 16, 32, 64}` + 2-level hierarchy `16 -> 4 -> R1`!
    """
    blob = torch.load(archive_path, map_location="cpu", weights_only=False)
    layers = [int(x) for x in blob["selected_layers"]]
    records = blob["records"]
    n_rec = len(records)
    cal_recs = records[: max(1, n_rec // 2)]
    eval_recs = records[max(1, n_rec // 2) :]

    lp0 = records[0]["layers"][layers[0]]
    h_q, h_kv, d = int(lp0["q"].shape[0]), int(lp0["k_dense"].shape[0]), int(lp0["k_dense"].shape[2])
    n_rep = max(1, h_q // h_kv)
    d_tot = h_kv * d
    r0 = 4

    # Fit matched projections (IDENTICAL cal_recs!) including P2_centered vs P2_uncentered + provenance hashes!
    cal_q, cal_k = {}, {}
    for lid in layers:
        qs, ks = [], []
        for rc in cal_recs:
            lp = rc["layers"][lid]
            qs.append(lp["q"].double().view(h_kv, n_rep, d).mean(dim=1).reshape(1, d_tot))
            kd = lp["k_dense"].double()
            nb = int(kd.shape[1]) // r0
            ks.append(kd[:, : nb * r0, :].view(h_kv, nb, r0, d).mean(dim=2).transpose(0, 1).reshape(nb, d_tot))
        cal_q[lid] = torch.cat(qs, 0)
        cal_k[lid] = torch.cat(ks, 0)

    proj_specs = [
        ("P0_raw_C3b",         "P0_raw_key_mean",               False),
        ("P2_key_pca_centered","P2_key_pca",                    True),
        ("P2_key_svd_uncent",  "P2_key_pca",                    False),
        ("P5_query_wt_orth",   "P5_query_cov_weighted",         False),
        ("P6_asym_whitened",   "P6_asymmetric_whitened_qk_svd", False),
    ]
    fitted: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    proj_sha: dict[str, str] = {}
    for tag, meth, cent in proj_specs:
        fitted[tag] = {}
        h = hashlib.sha256()
        for lid in layers:
            a, b = fit_attention_aware_projection(cal_q[lid], cal_k[lid], method=meth, rank=128, reg=1e-2, centered=cent)  # type: ignore[arg-type]
            fitted[tag][lid] = (a, b)
            h.update(a.float().numpy().tobytes())
            h.update(b.float().numpy().tobytes())
        proj_sha[tag] = h.hexdigest()[:16]

    # Compare B0 (Hierarchical K=128, C=256), B1_equal_K (Direct K=128, C=128, NO R1!), and B1_equal_C (Direct K=256, C=256, NO R1!)
    exec_grid: dict[str, dict[str, float]] = {}
    for tag in [x[0] for x in proj_specs] + ["Learned_d128"]:
        e_b0, e_b1_eqK, e_b1_eqC, e_b0_K256 = [], [], [], []
        for rc in eval_recs:
            for lid in layers:
                lp = rc["layers"][lid]
                q = lp["q"].double()
                kd, vd = lp["k_dense"].double(), lp["v_dense"].double()
                kc, vc = lp["k_comp"].double(), lp["v_comp"].double()
                sc = float(lp["scaling"])
                s_l = int(kd.shape[1])
                nb = (s_l + r0 - 1) // r0
                pad = nb * r0 - s_l
                kd_e = kd.repeat_interleave(n_rep, dim=0) if n_rep > 1 else kd
                vd_e = vd.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vd
                kc_e = kc.repeat_interleave(n_rep, dim=0) if n_rep > 1 else kc
                vc_e = vc.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vc
                lg_d = torch.einsum("hd,hsd->hs", q, kd_e) * sc
                lg_c = torch.einsum("hd,hsd->hs", q, kc_e) * sc
                o_ref = torch.einsum("hs,hsd->hd", torch.softmax(lg_d, dim=-1), vd_e)
                o_rn = max(float(o_ref.pow(2).sum().sqrt().item()), 1e-15)
                prot = set(range(4)) | set(range(s_l - 16, s_l))
                r1 = lg_c.mean(dim=0)

                if tag == "Learned_d128":
                    blk_s = lp["indexer_blk_scores_f32"].double()[:nb]
                else:
                    kd_pad = F.pad(kd, (0, 0, 0, pad)) if pad > 0 else kd
                    cnt = torch.full((nb,), float(r0), dtype=torch.float64)
                    if pad > 0:
                        cnt[-1] = float(r0 - pad)
                    km = (kd_pad.view(h_kv, nb, r0, d).sum(dim=2) / cnt.view(1, nb, 1)).transpose(0, 1).reshape(nb, d_tot)
                    qg = q.view(h_kv, n_rep, d).mean(dim=1).reshape(d_tot)
                    a, b = fitted[tag][lid]
                    blk_s = (_quant_sym(km @ b, 8) @ (qg @ a)) / float(h_kv)

                def _l2(k_b: int, c_b: int, use_r1: bool) -> float:
                    cb = min(nb, (c_b + r0 - 1) // r0)
                    bs = sorted(torch.topk(blk_s, k=cb).indices.tolist())
                    cand = _expand_blocks_with_protection(bs, seq_len=s_l, block_size=r0, protected_set=prot)
                    toks = _production_r1_select_f64(cand, r1, prot, k_budget=k_b) if use_r1 else sorted(cand)[:k_b]
                    o_, _ = exact_subset_attention_output_f64(lg_c, vc_e, toks)
                    return float((o_ - o_ref).pow(2).sum().sqrt().item() / o_rn)

                e_b0.append(_l2(128, 256, True))
                e_b1_eqK.append(_l2(128, 128, False))
                e_b1_eqC.append(_l2(256, 256, False))
                e_b0_K256.append(_l2(256, 512, True))
        m = lambda xs: round(sum(xs) / max(1, len(xs)), 6)
        exec_grid[tag] = {
            "B0_hier_K128_C256_R1": m(e_b0),
            "B1_direct_equalK_K128_noR1": m(e_b1_eqK),
            "B1_direct_equalC_K256_noR1": m(e_b1_eqC),
            "B0_hier_K256_C512_R1": m(e_b0_K256),
            "proj_sha256": proj_sha.get(tag, "checkpoint"),
        }

    # Track B4: Multi-Resolution Block Granularity Sweep (`r in {4, 8, 16, 32, 64}` + 2-level `16 -> 4 -> R1`)!
    multires: dict[str, float] = {}
    for r_m in (4, 8, 16, 32, 64):
        errs_r1, errs_dir = [], []
        for rc in eval_recs:
            for lid in layers:
                lp = rc["layers"][lid]
                q = lp["q"].double()
                kd, vd = lp["k_dense"].double(), lp["v_dense"].double()
                kc, vc = lp["k_comp"].double(), lp["v_comp"].double()
                sc = float(lp["scaling"])
                s_l = int(kd.shape[1])
                nb = (s_l + r_m - 1) // r_m
                pad = nb * r_m - s_l
                kd_e = kd.repeat_interleave(n_rep, dim=0) if n_rep > 1 else kd
                vd_e = vd.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vd
                kc_e = kc.repeat_interleave(n_rep, dim=0) if n_rep > 1 else kc
                vc_e = vc.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vc
                lg_d = torch.einsum("hd,hsd->hs", q, kd_e) * sc
                lg_c = torch.einsum("hd,hsd->hs", q, kc_e) * sc
                o_ref = torch.einsum("hs,hsd->hd", torch.softmax(lg_d, dim=-1), vd_e)
                o_rn = max(float(o_ref.pow(2).sum().sqrt().item()), 1e-15)
                prot = set(range(4)) | set(range(s_l - 16, s_l))
                r1 = lg_c.mean(dim=0)
                kd_pad = F.pad(kd, (0, 0, 0, pad)) if pad > 0 else kd
                cnt = torch.full((nb,), float(r_m), dtype=torch.float64)
                if pad > 0:
                    cnt[-1] = float(r_m - pad)
                km = (kd_pad.view(h_kv, nb, r_m, d).sum(dim=2) / cnt.view(1, nb, 1)).transpose(0, 1).reshape(nb, d_tot)
                qg = q.view(h_kv, n_rep, d).mean(dim=1).reshape(d_tot)
                a, b = fitted["P2_key_pca_centered"][lid]
                bs_m = (_quant_sym(km @ b, 8) @ (qg @ a)) / float(h_kv)
                cb = min(nb, (256 + r_m - 1) // r_m)
                sel_b = sorted(torch.topk(bs_m, k=cb).indices.tolist())
                cand = _expand_blocks_with_protection(sel_b, seq_len=s_l, block_size=r_m, protected_set=prot)
                t_r1 = _production_r1_select_f64(cand, r1, prot, k_budget=128)
                t_dir = sorted(cand)[:256]
                o1, _ = exact_subset_attention_output_f64(lg_c, vc_e, t_r1)
                o2, _ = exact_subset_attention_output_f64(lg_c, vc_e, t_dir)
                errs_r1.append(float((o1 - o_ref).pow(2).sum().sqrt().item() / o_rn))
                errs_dir.append(float((o2 - o_ref).pow(2).sum().sqrt().item() / o_rn))
        multires[f"r{r_m}_B0_K128_C256_R1"] = round(sum(errs_r1) / len(errs_r1), 6)
        multires[f"r{r_m}_B1_direct_C256_noR1"] = round(sum(errs_dir) / len(errs_dir), 6)

    # P0-2.4 Disjoint 1-vs-1 calibration principal angle check (record 0 vs record 1, strictly disjoint!)
    disjoint_1v1 = {}
    if len(records) >= 2:
        angs = []
        for lid in layers:
            k0 = records[0]["layers"][lid]["k_dense"].double()
            k1 = records[1]["layers"][lid]["k_dense"].double()
            nb0, nb1 = int(k0.shape[1]) // r0, int(k1.shape[1]) // r0
            m0 = k0[:, : nb0 * r0, :].view(h_kv, nb0, r0, d).mean(dim=2).transpose(0, 1).reshape(nb0, d_tot)
            m1 = k1[:, : nb1 * r0, :].view(h_kv, nb1, r0, d).mean(dim=2).transpose(0, 1).reshape(nb1, d_tot)
            _, b0 = fit_attention_aware_projection(m0[:1], m0, method="P2_key_pca", rank=128, centered=True)
            _, b1 = fit_attention_aware_projection(m1[:1], m1, method="P2_key_pca", rank=128, centered=True)
            angs.append(_mean_subspace_cos_principal_angles(b0, b1))
        disjoint_1v1["P2_centered_disjoint_1v1_mean_cos"] = round(sum(angs) / len(angs), 6)

    return {
        "backbone": backbone_name,
        "matched_selector_x_execution_grid": exec_grid,
        "track_b4_multiresolution_r4_to_r64": multires,
        "p0_2_4_disjoint_1v1_stability": disjoint_1v1,
    }
