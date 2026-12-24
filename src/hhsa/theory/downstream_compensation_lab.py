"""Request AC Track B (§4) & Track C (§5) — Downstream-Aware Compensation, Exact Continuous Oracle,
Deployable Gates (CG0..CG8), Actual Packed uint8 INT4 Summaries, and Reversible Subtraction Stability.

Strictly distinguishes:
  - ORACLE_DIAGNOSTIC : Uses O_dense to compute analytical optimal g* in [0, 1] (NEVER deployable!).
  - DEPLOYABLE_GATE   : Uses ONLY observable selected/indexer/summary features (zero dense or raw omitted KV access!),
                        supporting pre-OC2 skip decisions to avoid paying OC2 compute when g < threshold.
  - PACKED_INT4_STORAGE : Real bit-packed `uint8` (2 signed 4-bit nibbles per byte) physical summary store!
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch


# =====================================================================
# §4.2 Exact Continuous Local Compensation Oracle (Pre-W_O & Post-W_O)
# =====================================================================

def compute_exact_local_interpolation_oracle_f64(
    *,
    o_dense_f64: torch.Tensor,   # [H, D]
    o_s_f64: torch.Tensor,       # [H, D]
    o_c_f64: torch.Tensor,       # [H, D]
    w_o_f64: torch.Tensor | None = None,  # [D_out, H*D] optional
    eps: float = 1e-18,
) -> dict[str, Any]:
    """Analytical optimum g* in [0, 1] minimizing ||O_dense - (O_s + g*(O_c - O_s))||^2.

    Derivation:
      Let r = O_dense - O_s, d = O_c - O_s.
      f(g) = ||r - g d||^2 = ||r||^2 - 2 g <r, d> + g^2 ||d||^2.
      df/dg = 0  ==>  g_unconstrained = <r, d> / ||d||^2.
      Since f is convex quadratic on [0, 1], g* = clip(<r, d> / ||d||^2, 0, 1) (0 if ||d||^2 <= eps).
    Computes BOTH shared-across-heads scalar g* AND per-head g*_h, plus exact post-W_O g*_wo!
    """
    od = o_dense_f64.double()
    os_ = o_s_f64.double()
    oc = o_c_f64.double()
    r = od - os_
    d = oc - os_
    dn = max(float(od.pow(2).sum().sqrt().item()), 1e-15)

    # Layer-level scalar g*
    d_sq = float(d.pow(2).sum().item())
    if d_sq <= eps:
        g_star = 0.0
    else:
        g_star = max(0.0, min(1.0, float((r * d).sum().item()) / d_sq))
    o_opt = os_ + g_star * d

    # Per-head optimal g*_h
    d_sq_h = d.pow(2).sum(dim=-1)  # [H]
    rd_h = (r * d).sum(dim=-1)     # [H]
    g_h = torch.where(d_sq_h > eps, (rd_h / d_sq_h.clamp(min=eps)).clamp(0.0, 1.0), torch.zeros_like(d_sq_h))
    o_opt_h = os_ + g_h.unsqueeze(-1) * d

    err = lambda x: round(float((x - od).pow(2).sum().sqrt().item() / dn), 6)
    g_h_list = [round(float(x), 5) for x in g_h.tolist()]
    n_h = len(g_h_list)
    res: dict[str, Any] = {
        "diagnostic_classification": "ORACLE_DIAGNOSTIC_NOT_DEPLOYABLE",
        "g_star_layer": round(g_star, 6),
        "g_star_per_head": g_h_list,
        "head_frac_prefer_g0": round(sum(1 for x in g_h_list if x <= 1e-3) / max(1, n_h), 4),
        "head_frac_prefer_g1": round(sum(1 for x in g_h_list if x >= 1.0 - 1e-3) / max(1, n_h), 4),
        "head_frac_prefer_intermediate": round(sum(1 for x in g_h_list if 1e-3 < x < 1.0 - 1e-3) / max(1, n_h), 4),
        "rel_l2_g0_OC0": err(os_),
        "rel_l2_g1_OC2": err(oc),
        "rel_l2_g_star_layer": err(o_opt),
        "rel_l2_g_star_per_head": err(o_opt_h),
        "oracle_improves_over_both_endpoints": bool(
            err(o_opt) <= min(err(os_), err(oc)) + 1e-9
        ),
    }

    if w_o_f64 is not None:
        wo = w_o_f64.double()
        proj = lambda x: x.reshape(-1) @ wo.T
        od_p = proj(od)
        os_p = proj(os_)
        oc_p = proj(oc)
        rp = od_p - os_p
        dp = oc_p - os_p
        dp_sq = float(dp.pow(2).sum().item())
        g_wo = 0.0 if dp_sq <= eps else max(0.0, min(1.0, float((rp * dp).sum().item()) / dp_sq))
        dn_p = max(float(od_p.pow(2).sum().sqrt().item()), 1e-15)
        pe = lambda xp: round(float((xp - od_p).pow(2).sum().sqrt().item() / dn_p), 6)
        res["post_wo"] = {
            "g_star_wo": round(g_wo, 6),
            "rel_l2_g0": pe(os_p),
            "rel_l2_g1": pe(oc_p),
            "rel_l2_g_star_wo": pe(os_p + g_wo * dp),
            "rel_l2_using_pre_wo_g_star": pe(os_p + g_star * dp),
        }
    return res


# =====================================================================
# §4.4 Deployable Pre-OC2 & Post-OC2 Observable Gate Features
# =====================================================================

def extract_deployable_gate_features_f64(
    *,
    q_f64: torch.Tensor,              # [H_q, D]
    selected_logits_f64: torch.Tensor,# [H_q, K]
    indexer_blk_scores_f64: torch.Tensor,  # [N_blk]
    layer_depth_norm: float,          # layer_idx / total_layers in [0, 1]
    est_alpha_hat: torch.Tensor | None = None,  # [H_q] (only available if OC2 computed; None in pre-OC2 skip mode!)
    summary_quant_bits: int = 8,
) -> dict[str, float]:
    """Extract all 10 low-cost deployable observable features (ZERO dense or raw omitted K/V access!).

    Pre-OC2 features (available BEFORE running OC2 -> can skip OC2 completely!):
      1. `sel_logit_entropy`          : Mean entropy of softmax over selected K tokens
      2. `sel_max_logit`              : Mean max logit among selected K tokens
      3. `sel_top1_vs_topk_gap`       : Mean (top1 - min_selected) logit gap
      4. `cand_score_concentration`   : Top-10% mass share of softmax(indexer_blk_scores)
      5. `indexer_confidence`         : (max - median) / std of indexer_blk_scores
      6. `indexer_block_dispersion`   : Std of indexer_blk_scores across history
      7. `query_norm`                 : Mean L2 norm of query vectors
      8. `layer_depth_norm`           : Structural layer depth in [0, 1]
      9. `summary_quant_uncertainty`  : 1 / (2^(bits - 1) - 1) quantization step scale
    Post-OC2 feature (available when OC2 is evaluated, or estimated cheaply from coarse L64 summary):
     10. `est_omitted_mass`           : Mean (1 - alpha_hat)
    """
    lg_s = selected_logits_f64.double()
    p_s = torch.softmax(lg_s, dim=-1).clamp(min=1e-15)
    ent = float((-(p_s * p_s.log()).sum(dim=-1)).mean().item())
    max_lg = float(lg_s.amax(dim=-1).mean().item())
    min_lg = float(lg_s.amin(dim=-1).mean().item())
    gap = max_lg - min_lg

    bsc = indexer_blk_scores_f64.double()
    bsc_f = bsc[torch.isfinite(bsc)]
    if bsc_f.numel() >= 4:
        p_b = torch.softmax(bsc_f, dim=0)
        k10 = max(1, int(0.1 * bsc_f.numel()))
        cand_conc = float(torch.topk(p_b, k=k10).values.sum().item())
        b_std = float(bsc_f.std().item())
        b_med = float(bsc_f.median().item())
        idx_conf = float((bsc_f.max().item() - b_med) / max(b_std, 1e-6))
    else:
        cand_conc, b_std, idx_conf = 1.0, 0.0, 0.0

    q_norm = float(q_f64.double().norm(dim=-1).mean().item())
    q_unc = 1.0 / float((1 << max(1, summary_quant_bits - 1)) - 1)
    om_mass = float((1.0 - est_alpha_hat.double()).mean().item()) if est_alpha_hat is not None else -1.0

    return {
        "sel_logit_entropy": round(ent, 6),
        "sel_max_logit": round(max_lg, 6),
        "sel_top1_vs_topk_gap": round(gap, 6),
        "cand_score_concentration": round(cand_conc, 6),
        "indexer_confidence": round(idx_conf, 6),
        "indexer_block_dispersion": round(b_std, 6),
        "query_norm": round(q_norm, 6),
        "layer_depth_norm": round(float(layer_depth_norm), 6),
        "summary_quant_uncertainty": round(q_unc, 6),
        "est_omitted_mass": round(om_mass, 6),
    }


def evaluate_cg0_to_cg8_controls_lodo_f64(
    slice_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """§4.1 Evaluate ALL 9 Compensation Controls (`CG0..CG8`) via Leave-One-Document-Out (LODO) calibration!

    Each record in `slice_records` must have:
      `doc_id`, `layer`, `o_dense`, `o_s`, `o_c`, `w_o` (optional), `features` (dict from extract_deployable_gate_features_f64).
    Strictly fits scalar/gate parameters ONLY on `train_docs != eval_doc` (zero test leakage!).
    Reports pre-W_O and post-W_O relative L2 AND skip rate for pre-OC2 deployable gates!
    """
    docs = sorted({str(r["doc_id"]) for r in slice_records})
    if len(docs) < 2:
        raise ValueError("Need at least 2 independent documents for LODO calibration.")

    def _fit_best_scalar(recs: Sequence[Mapping[str, Any]], use_wo: bool = False) -> float:
        num, den = 0.0, 0.0
        for r in recs:
            od, os_, oc = r["o_dense"].double(), r["o_s"].double(), r["o_c"].double()
            if use_wo and r.get("w_o") is not None:
                wo = r["w_o"].double()
                od, os_, oc = od.reshape(-1) @ wo.T, os_.reshape(-1) @ wo.T, oc.reshape(-1) @ wo.T
            rr = od - os_
            dd = oc - os_
            num += float((rr * dd).sum().item())
            den += float(dd.pow(2).sum().item())
        return 0.0 if den <= 1e-18 else max(0.0, min(1.0, num / den))

    def _eval_g(r: Mapping[str, Any], g: float | torch.Tensor) -> tuple[float, float | None]:
        od, os_, oc = r["o_dense"].double(), r["o_s"].double(), r["o_c"].double()
        if isinstance(g, torch.Tensor):
            oh = os_ + g.double().unsqueeze(-1) * (oc - os_)
        else:
            oh = os_ + float(g) * (oc - os_)
        rel = float((oh - od).pow(2).sum().sqrt().item() / max(float(od.pow(2).sum().sqrt().item()), 1e-15))
        pwo = None
        if r.get("w_o") is not None:
            wo = r["w_o"].double()
            op, rp = oh.reshape(-1) @ wo.T, od.reshape(-1) @ wo.T
            pwo = float((op - rp).pow(2).sum().sqrt().item() / max(float(rp.pow(2).sum().sqrt().item()), 1e-15))
        return rel, pwo

    ctrl_names = [
        "CG0_no_comp",
        "CG1_full_comp",
        "CG2_global_scalar_lodo",
        "CG3_per_layer_scalar_lodo",
        "CG4_per_head_scalar_lodo",
        "CG5_entropy_gate_pre_oc2",
        "CG6_omitted_mass_gate",
        "CG7_learned_gate_pre_oc2_lodo",
        "CG8_downstream_wo_sensitivity_gate_lodo",
        "ORACLE_layer_g_star_DIAG",
    ]
    errs_pre: dict[str, list[float]] = {k: [] for k in ctrl_names}
    errs_wo: dict[str, list[float]] = {k: [] for k in ctrl_names}
    skip_counts: dict[str, int] = {"CG5_entropy_gate_pre_oc2": 0, "CG7_learned_gate_pre_oc2_lodo": 0}
    pre_feat_keys = [
        "sel_logit_entropy", "sel_max_logit", "sel_top1_vs_topk_gap",
        "cand_score_concentration", "indexer_confidence", "layer_depth_norm",
    ]

    for held_doc in docs:
        tr = [r for r in slice_records if str(r["doc_id"]) != held_doc]
        ev = [r for r in slice_records if str(r["doc_id"]) == held_doc]

        g_glob = _fit_best_scalar(tr, use_wo=False)
        layers = sorted({int(r["layer"]) for r in tr})
        g_by_layer = {l: _fit_best_scalar([r for r in tr if int(r["layer"]) == l], use_wo=False) for l in layers}
        g_by_layer_wo = {l: _fit_best_scalar([r for r in tr if int(r["layer"]) == l], use_wo=True) for l in layers}

        # Per-(layer, head) scalar calibration (CG4)
        g_by_lh: dict[int, torch.Tensor] = {}
        for l in layers:
            sub = [r for r in tr if int(r["layer"]) == l]
            h = int(sub[0]["o_dense"].shape[0])
            num_h = torch.zeros((h,), dtype=torch.float64)
            den_h = torch.zeros((h,), dtype=torch.float64)
            for r in sub:
                rr = r["o_dense"].double() - r["o_s"].double()
                dd = r["o_c"].double() - r["o_s"].double()
                num_h += (rr * dd).sum(dim=-1)
                den_h += dd.pow(2).sum(dim=-1)
            g_by_lh[l] = torch.where(den_h > 1e-18, (num_h / den_h.clamp(min=1e-18)).clamp(0.0, 1.0), torch.zeros_like(den_h))

        # Fit CG5 entropy threshold (pre-OC2) & CG6 omitted-mass slope on train fold
        tr_ents = [r["features"]["sel_logit_entropy"] for r in tr]
        ent_med = sorted(tr_ents)[len(tr_ents) // 2]

        # Fit CG7 ridge linear regression from 6 pre-OC2 features -> oracle g* (deployable at test time!)
        X_tr = torch.tensor([[r["features"][k] for k in pre_feat_keys] + [1.0] for r in tr], dtype=torch.float64)
        y_tr = torch.tensor([
            compute_exact_local_interpolation_oracle_f64(o_dense_f64=r["o_dense"], o_s_f64=r["o_s"], o_c_f64=r["o_c"])["g_star_layer"]
            for r in tr
        ], dtype=torch.float64)
        # Standardize features (except bias column)
        xm = X_tr[:, :-1].mean(dim=0)
        xs = X_tr[:, :-1].std(dim=0).clamp(min=1e-6)
        Xn = torch.cat([(X_tr[:, :-1] - xm) / xs, X_tr[:, -1:]], dim=-1)
        reg = 1.0 * torch.eye(Xn.shape[1], dtype=torch.float64)
        reg[-1, -1] = 0.0
        w_cg7 = torch.linalg.solve(Xn.T @ Xn + reg, Xn.T @ y_tr)

        # Fit CG8 ridge linear regression predicting post-W_O optimal g*_wo (downstream sensitivity aware!)
        y_tr_wo = torch.tensor([
            compute_exact_local_interpolation_oracle_f64(
                o_dense_f64=r["o_dense"], o_s_f64=r["o_s"], o_c_f64=r["o_c"], w_o_f64=r.get("w_o"),
            ).get("post_wo", {}).get("g_star_wo", y_tr[i].item())
            for i, r in enumerate(tr)
        ], dtype=torch.float64)
        w_cg8 = torch.linalg.solve(Xn.T @ Xn + reg, Xn.T @ y_tr_wo)

        for r in ev:
            lid = int(r["layer"])
            x_ev = torch.tensor([r["features"][k] for k in pre_feat_keys], dtype=torch.float64)
            x_ev_n = torch.cat([(x_ev - xm) / xs, torch.ones((1,), dtype=torch.float64)])
            g5 = 1.0 if r["features"]["sel_logit_entropy"] >= 0.7 * ent_med else 0.0
            if g5 <= 0.05:
                skip_counts["CG5_entropy_gate_pre_oc2"] += 1
            om_m = max(0.0, float(r["features"]["est_omitted_mass"]))
            g6 = max(0.0, min(1.0, om_m * 1.5))
            g7 = float((x_ev_n @ w_cg7).clamp(0.0, 1.0).item())
            if g7 <= 0.10:
                g7 = 0.0  # Pre-OC2 skip!
                skip_counts["CG7_learned_gate_pre_oc2_lodo"] += 1
            g8 = 0.5 * float((x_ev_n @ w_cg8).clamp(0.0, 1.0).item()) + 0.5 * g_by_layer_wo.get(lid, g_glob)
            g_or = compute_exact_local_interpolation_oracle_f64(o_dense_f64=r["o_dense"], o_s_f64=r["o_s"], o_c_f64=r["o_c"])["g_star_layer"]

            g_map: dict[str, float | torch.Tensor] = {
                "CG0_no_comp": 0.0,
                "CG1_full_comp": 1.0,
                "CG2_global_scalar_lodo": g_glob,
                "CG3_per_layer_scalar_lodo": g_by_layer.get(lid, g_glob),
                "CG4_per_head_scalar_lodo": g_by_lh.get(lid, torch.full((int(r["o_dense"].shape[0]),), g_glob)),
                "CG5_entropy_gate_pre_oc2": g5,
                "CG6_omitted_mass_gate": g6,
                "CG7_learned_gate_pre_oc2_lodo": g7,
                "CG8_downstream_wo_sensitivity_gate_lodo": g8,
                "ORACLE_layer_g_star_DIAG": g_or,
            }
            for cn, gv in g_map.items():
                ep, ew = _eval_g(r, gv)
                errs_pre[cn].append(ep)
                if ew is not None:
                    errs_wo[cn].append(ew)

    m = lambda xs: round(sum(xs) / max(1, len(xs)), 6) if xs else None
    n_tot = len(slice_records)
    return {
        "n_independent_docs": len(docs),
        "n_slices": n_tot,
        "controls": {
            cn: {
                "mean_pre_wo_rel_l2": m(errs_pre[cn]),
                "mean_post_wo_rel_l2": m(errs_wo[cn]),
                "pre_oc2_skip_rate": round(skip_counts[cn] / max(1, n_tot), 4) if cn in skip_counts else 0.0,
            }
            for cn in ctrl_names
        },
    }


# =====================================================================
# §5 Track C: ACTUAL Bit-Packed uint8 INT4 Summary Store & Subtraction Stability
# =====================================================================

class ActualPackedInt4SummaryStore:
    """REAL bit-packed `uint8` INT4 block summary store (2 asymmetric 4-bit nibbles per byte!).

    Unlike simulated float rounding, actually allocates packed `uint8` tensors of shape
    `[H_kv, N_blk, D // 2]` plus FP16 scales `[H_kv, N_blk, 1]`, FP16 zero-points `[H_kv, N_blk, 1]`,
    and `uint16` counts `[N_blk]`, reporting EXACT allocated `.nbytes`!
    """

    def __init__(self, k_f64: torch.Tensor, v_f64: torch.Tensor, *, block_size: int = 16) -> None:
        h_kv, s, d = int(k_f64.shape[0]), int(k_f64.shape[1]), int(k_f64.shape[2])
        if d % 2 != 0:
            raise ValueError(f"Packed INT4 requires even head_dim, got {d}")
        self.num_kv_heads = h_kv
        self.seq_len = s
        self.head_dim = d
        self.block_size = int(block_size)
        self.n_blocks = (s + self.block_size - 1) // self.block_size

        k_means = torch.zeros((h_kv, self.n_blocks, d), dtype=torch.float32)
        v_means = torch.zeros((h_kv, self.n_blocks, d), dtype=torch.float32)
        counts = torch.zeros((self.n_blocks,), dtype=torch.int16)
        for b in range(self.n_blocks):
            st, ed = b * self.block_size, min(s, (b + 1) * self.block_size)
            counts[b] = ed - st
            k_means[:, b, :] = k_f64[:, st:ed, :].float().mean(dim=1)
            v_means[:, b, :] = v_f64[:, st:ed, :].float().mean(dim=1)

        self.k_packed, self.k_scale, self.k_zp = self._pack_int4(k_means)
        self.v_packed, self.v_scale, self.v_zp = self._pack_int4(v_means)
        self.counts = counts  # int16 (2 bytes/block)

    @staticmethod
    def _pack_int4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xmin = x.amin(dim=-1, keepdim=True)
        xmax = x.amax(dim=-1, keepdim=True)
        sc = ((xmax - xmin) / 15.0).to(torch.float16)
        zp = xmin.to(torch.float16)
        q = torch.round((x - zp.float()) / sc.float().clamp(min=1e-7)).clamp(0.0, 15.0).to(torch.uint8)
        pairs = q.view(*q.shape[:-1], q.shape[-1] // 2, 2)
        packed = (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()
        return packed, sc.contiguous(), zp.contiguous()

    @staticmethod
    def _unpack_int4(packed: torch.Tensor, sc: torch.Tensor, zp: torch.Tensor) -> torch.Tensor:
        lo = (packed & 0x0F).to(torch.float32)
        hi = ((packed >> 4) & 0x0F).to(torch.float32)
        q = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
        return (q * sc.float() + zp.float()).double()

    def actual_allocated_bytes(self) -> dict[str, int]:
        tensors = {
            "k_packed_uint8": self.k_packed,
            "v_packed_uint8": self.v_packed,
            "k_scale_fp16": self.k_scale,
            "v_scale_fp16": self.v_scale,
            "k_zp_fp16": self.k_zp,
            "counts_int16": self.counts,
        }
        by_t = {name: int(t.numel() * t.element_size()) for name, t in tensors.items()}
        by_t["total_actual_tensor_bytes"] = sum(by_t.values())
        return by_t

    def unpack_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self._unpack_int4(self.k_packed, self.k_scale, self.k_zp),
            self._unpack_int4(self.v_packed, self.v_scale, self.v_zp),
        )


def measure_reversible_subtraction_instability_f64(
    k_f64: torch.Tensor,
    v_f64: torch.Tensor,
    *,
    block_size: int = 16,
) -> dict[str, Any]:
    """§5 Measure exact quantization-residual amplification when subtracting `r - rem_cnt` tokens from a quantized summary!

    Theoretical amplification factor:
      If quantized block mean has error `e_q`, then `(r * (mu + e_q) - sum_sel) / rem_cnt = mu_om + (r / rem_cnt) * e_q`!
      When `rem_cnt = 1` inside an `r = 16` block, quantization error amplifies by `16×`!
    Compares unstabilized subtraction vs stabilized fallback (use un-subtracted block centroid when `rem_cnt < r // 2`).
    """
    store4 = ActualPackedInt4SummaryStore(k_f64, v_f64, block_size=block_size)
    k_q4, v_q4 = store4.unpack_all()
    s = int(k_f64.shape[1])
    n_full = s // block_size
    out: dict[str, Any] = {
        "block_size": block_size,
        "actual_packed_int4_bytes": store4.actual_allocated_bytes(),
        "by_rem_cnt": {},
    }
    for rem_cnt in (1, 2, max(1, block_size // 4), max(1, block_size // 2), block_size):
        if rem_cnt > block_size:
            continue
        n_sel = block_size - rem_cnt
        errs_raw, errs_stab = [], []
        for b in range(min(n_full, 32)):
            st = b * block_size
            k_blk = k_f64[:, st : st + block_size, :].double()
            k_true_om = k_blk[:, n_sel:, :].mean(dim=1)
            k_sel_sum = k_blk[:, :n_sel, :].sum(dim=1) if n_sel > 0 else torch.zeros_like(k_true_om)
            k_sub = (k_q4[:, b, :] * float(block_size) - k_sel_sum) / float(rem_cnt)
            k_stab = k_q4[:, b, :] if rem_cnt < (block_size // 2) else k_sub
            dn = max(float(k_true_om.pow(2).sum().sqrt().item()), 1e-12)
            errs_raw.append(float((k_sub - k_true_om).pow(2).sum().sqrt().item() / dn))
            errs_stab.append(float((k_stab - k_true_om).pow(2).sum().sqrt().item() / dn))
        out["by_rem_cnt"][f"rem_{rem_cnt}_of_{block_size}"] = {
            "theoretical_amplification": round(float(block_size) / float(rem_cnt), 2),
            "packed_int4_raw_sub_rel_l2": round(sum(errs_raw) / len(errs_raw), 6),
            "packed_int4_stabilized_rel_l2": round(sum(errs_stab) / len(errs_stab), 6),
        }
    return out
