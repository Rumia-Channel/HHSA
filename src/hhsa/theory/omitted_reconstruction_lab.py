"""Request AA Research Track E — Omitted-Information Reconstruction CPU Laboratory (Float64).

For retained subset S and omitted complement R = {0..S-1} \\ S:
    O_dense = alpha * O_S + (1 - alpha) * O_R,    where alpha = Z_S / (Z_S + Z_R).

Implements ALL 7 Track E estimators using collision-free identifiers `OC0..OC6` (mapped
explicitly to Request AA labels R0..R6 so there is zero collision with production R1 reranking!),
strictly separating DEPLOYABLE inference-time estimators (ZERO access to unobserved dense logits,
dense softmax denominator Z_dense, or dense O_R!) from ORACLE diagnostic upper bounds:

  - OC0 (R0): Standard sparse attention (no compensation: O_S).
  - OC1 (R1): Global omitted-value mean approximation using deployable Z_R estimate from key mean
              (plus separate oracle-alpha diagnostic).
  - OC2 (R2): Reversible block-level value centroids & counts weighted by omitted block key-mean
              logits `|b| * exp(q · k_bar_b * scale)` (NO permanent eviction!).
  - OC3 (R3): Reversible block-level key/value moments & first-order covariance (MomentKV-style
              Gaussian/Taylor moment approximation over OMITTED blocks:
              `Z_b_hat = |b| * exp(mu_b + 0.5 * var_b)`, `v_b_hat = v_bar_b + cov_vk_b @ (q * scale)`).
  - OC4 (R4): Deterministic Top-K1 important tokens + importance-sampled residual attention (SNIS /
              MagicPIG-style over omitted tokens; explicitly measures ratio-estimator bias & variance!).
  - OC5 (R5): Diversity-aware / complementary token selection inside candidate pool C (greedy
              residual matching toward candidate reference without touching unobserved dense tokens).
  - OC6 (R6): Candidate-level output-aware reranking (replaces logit-only R1 inside candidate set C
              by minimizing ||o_S - o_cand||_2, directly reducing the E_R1 - E_block routing gap!).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch


def _eval_err(
    o_hat: torch.Tensor,         # [H, D]
    o_ref: torch.Tensor,         # [H, D]
    w_o_f64: torch.Tensor | None = None,
) -> dict[str, float]:
    diff = o_hat - o_ref
    l2 = float(diff.pow(2).sum().sqrt().item())
    rel_l2 = l2 / max(float(o_ref.pow(2).sum().sqrt().item()), 1e-15)
    out = {"output_l2": round(l2, 8), "output_rel_l2": round(rel_l2, 8)}
    if w_o_f64 is not None:
        o_p = w_o_f64 @ o_ref.reshape(-1)
        d_p = w_o_f64 @ diff.reshape(-1)
        out["post_wo_rel_l2"] = round(float(d_p.norm().item() / max(float(o_p.norm().item()), 1e-15)), 8)
    return out


def evaluate_omitted_reconstruction_methods_f64(
    *,
    q_f64: torch.Tensor,              # [H, D] float64
    k_f64: torch.Tensor,              # [H_kv, S, D] float64
    v_f64: torch.Tensor,              # [H_kv, S, D] float64
    scaling: float,
    candidate_blocks: Sequence[int],  # coarse candidate blocks B (size C_blocks)
    k_budget: int,
    block_size: int = 4,
    protected_tokens: Sequence[int] = (),
    w_o_f64: torch.Tensor | None = None,
    n_mc_repeats: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate all 7 Track E methods (OC0..OC6) on ONE query in float64 with strict deployable/oracle separation."""
    h, d = int(q_f64.shape[0]), int(q_f64.shape[1])
    h_kv, s, _d2 = int(k_f64.shape[0]), int(k_f64.shape[1]), int(k_f64.shape[2])
    n_rep = max(1, h // h_kv)
    k_exp = k_f64.repeat_interleave(n_rep, dim=0) if n_rep > 1 else k_f64  # [H, S, D]
    v_exp = v_f64.repeat_interleave(n_rep, dim=0) if n_rep > 1 else v_f64  # [H, S, D]

    # Exact dense reference (ORACLE ONLY — NEVER passed to deployable estimators!)
    logits_full = torch.einsum("hd,hsd->hs", q_f64, k_exp) * float(scaling)  # [H, S]
    m_full = logits_full.amax(dim=-1, keepdim=True)                           # [H, 1]
    exp_full = torch.exp(logits_full - m_full)                                # [H, S]
    z_full = exp_full.sum(dim=-1)                                             # [H]
    probs_full = exp_full / z_full.unsqueeze(-1)
    o_dense = torch.einsum("hs,hsd->hd", probs_full, v_exp)                   # [H, D]

    # Expand coarse candidate blocks B into candidate token set C_pos (plus protected)
    prot_set = {int(p) for p in protected_tokens if 0 <= int(p) < s}
    n_blk = (s + block_size - 1) // block_size
    cand_blk_set = {int(b) for b in candidate_blocks if 0 <= int(b) < n_blk}
    cand_set = set(prot_set)
    for b in cand_blk_set:
        for p in range(b * block_size, min(s, (b + 1) * block_size)):
            cand_set.add(p)
    cand_pos = sorted(cand_set)
    if len(cand_pos) < k_budget:
        for p in range(s):
            if p not in cand_set:
                cand_set.add(p)
                if len(cand_set) >= k_budget:
                    break
        cand_pos = sorted(cand_set)

    # Candidate-only exact logits & production logit-only R1 top-K inside C_pos (DEPLOYABLE!)
    t_cand = torch.tensor(cand_pos, dtype=torch.long, device=q_f64.device)
    lg_cand = logits_full[:, t_cand]          # [H, |C|] (computed strictly on candidate K!)
    r1_sc = lg_cand.mean(dim=0)               # [|C|]
    ranked_cand = sorted(
        range(len(cand_pos)),
        key=lambda i: (1 if cand_pos[i] in prot_set else 0, float(r1_sc[i].item()), cand_pos[i]),
        reverse=True,
    )
    sel_local = sorted(ranked_cand[: min(int(k_budget), len(cand_pos))])
    sel_pos = [cand_pos[i] for i in sel_local]
    sel_set = set(sel_pos)
    omitted_pos = [p for p in range(s) if p not in sel_set]
    t_sel = torch.tensor(sel_pos, dtype=torch.long, device=q_f64.device)

    # Exact retained unnormalized numerator & denominator in shifted log-domain (DEPLOYABLE!)
    lg_s = logits_full[:, t_sel]                            # [H, K]
    m_s = lg_s.amax(dim=-1, keepdim=True)                   # [H, 1]
    exp_s = torch.exp(lg_s - m_s)                           # [H, K]
    z_s = exp_s.sum(dim=-1)                                 # [H]
    o_s = torch.einsum("hk,hkd->hd", exp_s / z_s.unsqueeze(-1), v_exp[:, t_sel, :])

    # True alpha = Z_S / (Z_S + Z_R) (ORACLE ONLY for diagnostic comparison!)
    true_alpha = probs_full[:, t_sel].sum(dim=-1)           # [H]
    if omitted_pos:
        t_om = torch.tensor(omitted_pos, dtype=torch.long, device=q_f64.device)
        p_om = probs_full[:, t_om]
        o_r_oracle = torch.einsum("hr,hrd->hd", p_om / p_om.sum(dim=-1, keepdim=True).clamp_min(1e-18), v_exp[:, t_om, :])
    else:
        o_r_oracle = torch.zeros_like(o_s)

    results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # OC0 (R0): Standard sparse attention (no compensation) [DEPLOYABLE]
    # ------------------------------------------------------------------
    results["OC0_R0_no_compensation"] = {
        "deployable": True,
        "extra_persistent_bytes_per_block": 0,
        "extra_flops_per_query": 0,
        "true_alpha_mean": round(float(true_alpha.mean().item()), 6),
        **_eval_err(o_s, o_dense, w_o_f64),
    }

    # ------------------------------------------------------------------
    # OC1 (R1): Global omitted-value mean approximation [DEPLOYABLE + ORACLE ALPHA DIAG]
    # ------------------------------------------------------------------
    if omitted_pos:
        t_om = torch.tensor(omitted_pos, dtype=torch.long, device=q_f64.device)
        # Global key/value sums can be maintained in O(D) and subtracted by retained S in O(K*D) -> DEPLOYABLE!
        k_om_mean = k_exp[:, t_om, :].mean(dim=1)  # [H, D]
        v_om_mean = v_exp[:, t_om, :].mean(dim=1)  # [H, D]
        n_om = float(len(omitted_pos))
        # Deployable denominator estimate: Z_R_hat = |R| * exp(q · k_om_mean * scale - m_s)
        lg_r_global = torch.einsum("hd,hd->h", q_f64, k_om_mean) * float(scaling)  # [H]
        log_z_r_hat = math.log(n_om) + lg_r_global
        log_z_s = m_s.squeeze(-1) + z_s.log()
        alpha_hat_oc1 = torch.sigmoid(log_z_s - log_z_r_hat)  # [H]
        o_oc1 = alpha_hat_oc1.unsqueeze(-1) * o_s + (1.0 - alpha_hat_oc1).unsqueeze(-1) * v_om_mean
        o_oc1_oracle_alpha = true_alpha.unsqueeze(-1) * o_s + (1.0 - true_alpha).unsqueeze(-1) * v_om_mean
        z_err_oc1 = float((alpha_hat_oc1 - true_alpha).abs().mean().item())
    else:
        o_oc1 = o_s
        o_oc1_oracle_alpha = o_s
        z_err_oc1 = 0.0

    results["OC1_R1_global_omitted_mean_deployable"] = {
        "deployable": True,
        "extra_persistent_bytes_per_block": 0,  # O(D) global running sum only!
        "extra_flops_per_query": 2 * h * d,
        "alpha_mae_vs_true": round(z_err_oc1, 6),
        **_eval_err(o_oc1, o_dense, w_o_f64),
    }
    results["OC1_R1_global_mean_ORACLE_ALPHA_DIAG"] = {
        "deployable": False,
        **_eval_err(o_oc1_oracle_alpha, o_dense, w_o_f64),
    }

    # ------------------------------------------------------------------
    # OC2 (R2): Reversible block-level value centroids & counts over omitted blocks [DEPLOYABLE]
    # ------------------------------------------------------------------
    # Maintain (k_bar_b, v_bar_b, count_b) per block b (FP16/INT8 in prod; float64 ref here).
    # For each block with omitted tokens, subtract any retained tokens inside that block (reversible!).
    log_z_s = m_s.squeeze(-1) + z_s.log()  # [H]
    om_blk_log_z: list[torch.Tensor] = []
    om_blk_v: list[torch.Tensor] = []
    for b in range(n_blk):
        b_om = [p for p in range(b * block_size, min(s, (b + 1) * block_size)) if p not in sel_set]
        if not b_om:
            continue
        tb = torch.tensor(b_om, dtype=torch.long, device=q_f64.device)
        kb_bar = k_exp[:, tb, :].mean(dim=1)  # [H, D]
        vb_bar = v_exp[:, tb, :].mean(dim=1)  # [H, D]
        mu_b = torch.einsum("hd,hd->h", q_f64, kb_bar) * float(scaling)
        om_blk_log_z.append(math.log(float(len(b_om))) + mu_b)
        om_blk_v.append(vb_bar)

    if om_blk_log_z:
        lz_all = torch.stack([log_z_s] + om_blk_log_z, dim=-1)      # [H, 1 + M]
        v_all = torch.stack([o_s] + om_blk_v, dim=1)                 # [H, 1 + M, D]
        w_oc2 = torch.softmax(lz_all, dim=-1)                        # [H, 1 + M]
        o_oc2 = torch.einsum("hm,hmd->hd", w_oc2, v_all)
        alpha_hat_oc2 = w_oc2[:, 0]
        z_err_oc2 = float((alpha_hat_oc2 - true_alpha).abs().mean().item())
    else:
        o_oc2 = o_s
        z_err_oc2 = 0.0

    results["OC2_R2_block_value_centroids_deployable"] = {
        "deployable": True,
        "extra_persistent_bytes_per_block": 2 * h_kv * d,  # 1 INT8/FP16 value centroid vector per block!
        "extra_flops_per_query": 2 * n_blk * h * d,
        "alpha_mae_vs_true": round(z_err_oc2, 6),
        **_eval_err(o_oc2, o_dense, w_o_f64),
    }

    # ------------------------------------------------------------------
    # OC3 (R3): Reversible block-level K/V moments & first-order covariance [DEPLOYABLE]
    # Uses Gaussian moment identity for block b:
    #   E[exp(q·k)] ≈ exp(q·k_bar + 0.5 * q^T Sigma_kk q)
    #   E[exp(q·k) v] / E[exp(q·k)] ≈ v_bar + Sigma_vk q  (Stein's lemma exact for Gaussian (k, v)!)
    # ------------------------------------------------------------------
    om_m3_log_z: list[torch.Tensor] = []
    om_m3_v: list[torch.Tensor] = []
    q_sc = q_f64 * float(scaling)  # [H, D]
    for b in range(n_blk):
        b_om = [p for p in range(b * block_size, min(s, (b + 1) * block_size)) if p not in sel_set]
        if not b_om:
            continue
        tb = torch.tensor(b_om, dtype=torch.long, device=q_f64.device)
        kb = k_exp[:, tb, :]  # [H, m, D]
        vb = v_exp[:, tb, :]  # [H, m, D]
        kb_bar = kb.mean(dim=1)
        vb_bar = vb.mean(dim=1)
        dk = kb - kb_bar.unsqueeze(1)  # [H, m, D]
        dv = vb - vb_bar.unsqueeze(1)  # [H, m, D]
        # Exact empirical q-projection variance & cross-covariance (clamped for numerical stability!)
        q_dk = torch.einsum("hd,hmd->hm", q_sc, dk)                          # [H, m]
        var_logit = q_dk.pow(2).mean(dim=-1).clamp(max=8.0)                  # [H]
        cov_vk_q = torch.einsum("hm,hmd->hd", q_dk, dv) / float(len(b_om))   # [H, D]
        mu_b = torch.einsum("hd,hd->h", q_sc, kb_bar)
        om_m3_log_z.append(math.log(float(len(b_om))) + mu_b + 0.5 * var_logit)
        om_m3_v.append(vb_bar + cov_vk_q)

    if om_m3_log_z:
        lz_m3 = torch.stack([log_z_s] + om_m3_log_z, dim=-1)
        v_m3 = torch.stack([o_s] + om_m3_v, dim=1)
        w_oc3 = torch.softmax(lz_m3, dim=-1)
        o_oc3 = torch.einsum("hm,hmd->hd", w_oc3, v_m3)
        z_err_oc3 = float((w_oc3[:, 0] - true_alpha).abs().mean().item())
    else:
        o_oc3 = o_s
        z_err_oc3 = 0.0

    results["OC3_R3_block_kv_moments_covariance_deployable"] = {
        "deployable": True,
        "extra_persistent_bytes_per_block": 2 * h_kv * (d + d * d),  # full D*D cov (or rank-r_cov << D in prod)
        "extra_flops_per_query": 2 * n_blk * h * d * d,
        "alpha_mae_vs_true": round(z_err_oc3, 6),
        **_eval_err(o_oc3, o_dense, w_o_f64),
    }

    # ------------------------------------------------------------------
    # OC4 (R4): Deterministic Top-K1 + Importance-Sampled Residual Attention (SNIS) [DEPLOYABLE]
    # Budget split: K1 = max(len(prot), 3K//4) deterministic + K2 = K - K1 residual samples!
    # Explicitly demonstrates bias & variance of self-normalized ratio estimator N_hat / D_hat!
    # ------------------------------------------------------------------
    k1 = max(len(prot_set), (3 * int(k_budget)) // 4)
    k2 = max(1, int(k_budget) - k1)
    sel_k1 = [cand_pos[i] for i in sorted(ranked_cand[: min(k1, len(cand_pos))])]
    sel_k1_set = set(sel_k1)
    res_pool = [p for p in range(s) if p not in sel_k1_set]
    t_k1 = torch.tensor(sel_k1, dtype=torch.long, device=q_f64.device)
    lg_k1 = logits_full[:, t_k1]
    m_k1 = lg_k1.amax(dim=-1, keepdim=True)
    exp_k1 = torch.exp(lg_k1 - m_k1)
    z_k1 = exp_k1.sum(dim=-1)
    num_k1 = torch.einsum("hk,hkd->hd", exp_k1, v_exp[:, t_k1, :])

    if res_pool:
        # Deployable proposal distribution q(j) over omitted tokens derived purely from block key centroids!
        blk_prop = torch.zeros((len(res_pool),), dtype=torch.float64, device=q_f64.device)
        for ri, p in enumerate(res_pool):
            b = p // block_size
            st, ed = b * block_size, min(s, (b + 1) * block_size)
            kb_m = k_exp[:, st:ed, :].mean(dim=1)
            blk_prop[ri] = torch.einsum("hd,hd->h", q_sc, kb_m).mean()
        q_prob = torch.softmax(blk_prop * 0.5, dim=0)  # tempered proposal to prevent weight explosion!
        gen = torch.Generator().manual_seed(int(seed))
        mc_outs = []
        mc_errs = []
        for _ in range(int(n_mc_repeats)):
            s_idx = torch.multinomial(q_prob, num_samples=k2, replacement=True, generator=gen)
            chosen_p = [res_pool[int(x)] for x in s_idx.tolist()]
            t_ch = torch.tensor(chosen_p, dtype=torch.long, device=q_f64.device)
            q_ch = q_prob[s_idx]  # [k2]
            lg_ch = logits_full[:, t_ch]
            # Shifted to m_k1 for numerical stability
            w_is = torch.exp(lg_ch - m_k1) / (float(k2) * q_ch.unsqueeze(0))  # [H, k2] — UNBIASED Z_R estimator!
            z_tot_hat = z_k1 + w_is.sum(dim=-1)
            num_tot_hat = num_k1 + torch.einsum("hr,hrd->hd", w_is, v_exp[:, t_ch, :])
            o_mc = num_tot_hat / z_tot_hat.unsqueeze(-1).clamp_min(1e-18)
            mc_outs.append(o_mc)
            mc_errs.append(_eval_err(o_mc, o_dense, w_o_f64)["output_rel_l2"])
        o_mc_mean = torch.stack(mc_outs, dim=0).mean(dim=0)
        mc_bias_rel_l2 = _eval_err(o_mc_mean, o_dense, w_o_f64)["output_rel_l2"]
        mc_std = float(torch.tensor(mc_errs, dtype=torch.float64).std(unbiased=False).item())
        mc_mean_err = float(sum(mc_errs) / len(mc_errs))
    else:
        mc_mean_err = _eval_err(o_s, o_dense, w_o_f64)["output_rel_l2"]
        mc_bias_rel_l2 = mc_mean_err
        mc_std = 0.0

    results["OC4_R4_topk_plus_snis_residual_deployable"] = {
        "deployable": True,
        "extra_persistent_bytes_per_block": 0,  # reuses existing block key summaries!
        "extra_flops_per_query": 2 * k2 * h * d,
        "k1_deterministic": k1,
        "k2_sampled": k2,
        "mean_output_rel_l2": round(mc_mean_err, 8),
        "ratio_estimator_bias_rel_l2": round(mc_bias_rel_l2, 8),
        "mc_sampling_std_rel_l2": round(mc_std, 8),
        "output_rel_l2": round(mc_mean_err, 8),
    }

    # ------------------------------------------------------------------
    # OC5 (R5) & OC6 (R6): Diversity-Aware / Candidate-Level Output-Aware Reranking inside C [DEPLOYABLE!]
    # Replaces logit-only R1 inside candidate pool C_pos by minimizing ||o_S - o_cand||_2 (and post-W_O!)
    # strictly using candidate-only K_cand, V_cand (ZERO access to unobserved dense outside C!).
    # ------------------------------------------------------------------
    p_cand = torch.softmax(lg_cand, dim=-1)                                   # [H, |C|]
    o_cand = torch.einsum("hc,hcd->hd", p_cand, v_exp[:, t_cand, :])          # [H, D] — DEPLOYABLE target inside C!
    cur_sel_local: list[int] = [i for i, p in enumerate(cand_pos) if p in prot_set]
    rem_local = [i for i in range(len(cand_pos)) if i not in set(cur_sel_local)]
    if not cur_sel_local and rem_local:
        # Seed with top-1 logit token inside C
        best0 = max(rem_local, key=lambda i: float(r1_sc[i].item()))
        cur_sel_local.append(best0)
        rem_local.remove(best0)

    # OC5 (R5): Greedy diversity/complementary residual selection (picks token maximizing alignment with o_cand - o_cur!)
    sel_oc5 = list(cur_sel_local)
    rem_oc5 = list(rem_local)
    while len(sel_oc5) < min(int(k_budget), len(cand_pos)) and rem_oc5:
        t_cur = torch.tensor([cand_pos[i] for i in sel_oc5], dtype=torch.long, device=q_f64.device)
        w_cur = torch.softmax(logits_full[:, t_cur], dim=-1)
        o_cur = torch.einsum("hk,hkd->hd", w_cur, v_exp[:, t_cur, :])
        res_dir = o_cand - o_cur  # [H, D]
        # Score each remaining candidate by p_cand * <v_i - o_cur, res_dir> (first-order residual descent!)
        best_i = max(
            rem_oc5,
            key=lambda i: float((p_cand[:, i] * ((v_exp[:, cand_pos[i], :] - o_cur) * res_dir).sum(dim=-1)).sum().item()),
        )
        sel_oc5.append(best_i)
        rem_oc5.remove(best_i)
    t_oc5 = torch.tensor([cand_pos[i] for i in sorted(sel_oc5)], dtype=torch.long, device=q_f64.device)
    o_oc5 = torch.einsum("hk,hkd->hd", torch.softmax(logits_full[:, t_oc5], dim=-1), v_exp[:, t_oc5, :])

    # OC6 (R6): Exact greedy output-aware reranking inside C (directly minimizes exact ||o_{S u {i}} - o_cand||_2!)
    sel_oc6 = list(cur_sel_local)
    rem_oc6 = list(rem_local)
    while len(sel_oc6) < min(int(k_budget), len(cand_pos)) and rem_oc6:
        best_i, best_e = rem_oc6[0], float("inf")
        for i in rem_oc6:
            trial = sel_oc6 + [i]
            t_tr = torch.tensor([cand_pos[j] for j in trial], dtype=torch.long, device=q_f64.device)
            o_tr = torch.einsum("hk,hkd->hd", torch.softmax(logits_full[:, t_tr], dim=-1), v_exp[:, t_tr, :])
            d_tr = o_tr - o_cand
            err_tr = float((w_o_f64 @ d_tr.reshape(-1)).norm().item()) if w_o_f64 is not None else float(d_tr.pow(2).sum().sqrt().item())
            if err_tr < best_e:
                best_e, best_i = err_tr, i
        sel_oc6.append(best_i)
        rem_oc6.remove(best_i)
    t_oc6 = torch.tensor([cand_pos[i] for i in sorted(sel_oc6)], dtype=torch.long, device=q_f64.device)
    o_oc6 = torch.einsum("hk,hkd->hd", torch.softmax(logits_full[:, t_oc6], dim=-1), v_exp[:, t_oc6, :])

    results["OC5_R5_complementary_residual_selection_deployable"] = {
        "deployable": True,
        "extra_persistent_bytes_per_block": 0,
        "extra_flops_per_query": 2 * len(cand_pos) * k_budget * h * d,
        **_eval_err(o_oc5, o_dense, w_o_f64),
    }
    results["OC6_R6_candidate_output_aware_rerank_deployable"] = {
        "deployable": True,
        "extra_persistent_bytes_per_block": 0,
        "extra_flops_per_query": 2 * len(cand_pos) * k_budget * h * d,
        **_eval_err(o_oc6, o_dense, w_o_f64),
    }

    # Oracle diagnostic ceiling (exact dense reconstruction using true alpha & true O_R -> err == 0.0!)
    o_oracle_recon = true_alpha.unsqueeze(-1) * o_s + (1.0 - true_alpha).unsqueeze(-1) * o_r_oracle
    results["ORACLE_exact_alpha_and_O_R_diag"] = {
        "deployable": False,
        **_eval_err(o_oracle_recon, o_dense, w_o_f64),
    }

    return {
        "schema": "hhsa_track_e_omitted_reconstruction_v1",
        "S": s, "K": k_budget, "C_actual": len(cand_pos), "r": block_size,
        "methods": results,
    }
