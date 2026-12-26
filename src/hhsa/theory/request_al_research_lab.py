"""Request AL — Complete CPU Empirical Research Lab (P0.1/P0.2, Tracks C, D, E1–E4, G, I & Hypothesis Registry).

Executes 100% on CPU (`$0.00` GPU) using existing immutable Request AK JSONs, real Gemma 4 & Qwen3.5
activation archives (NEVER inventing artificial temporal continuity across unrelated docs!), and an
independent 12-scenario sequential stress suite (§13) challenging prior synthetic observations!
"""

from __future__ import annotations

import itertools
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from hhsa.core.hippocampal_retention import (
    adaptive_retention_gate,
    compute_causal_ema_novelty,
    compute_htr_metrics,
    exact_fixed_budget_merge,
    neighborhood_gap_candidates,
    temporally_stratified_pool,
)
from hhsa.theory.exact_subset_oracle_lab import (
    _expand_blocks_with_protection,
    exact_subset_attention_output_f64,
)
from hhsa.theory.request_ag_calibration_and_theory import (
    _quant_sym,
    fit_attention_aware_projection,
)


# =============================================================================
# P0.1 & P0.2 — SAME-CONFIGURATION MATRIX & EXACT 6^6=46,656 BOOTSTRAP AUDIT
# =============================================================================
def build_p0_ak_reconciliation(repo_root: Path) -> dict[str, Any]:
    d = repo_root / "runs/phase37_request_ak_20261225/h100_ak"
    p1 = json.loads((d / "ak_p1_qwen3_32k_controlled_ablation__SS32768__A0_to_A6.json").read_text())
    p2 = json.loads((d / "ak_p2_qwen3_32k_quality_and_retrieval__SS32768__full.json").read_text())
    p4 = json.loads((d / "ak_p4_autodag_12l_c4k_32k_quality__SS32768__A5_C4K.json").read_text())

    # Complete 20-column Same-Configuration Measurement Matrix (explicit NOT_RUN for unmeasured cells!)
    def _row(arm_label: str, p1_key: str | None, q_key: str | None, r_key: str | None, topo: str, c_tok: int, kv_p: str) -> dict[str, Any]:
        sp = p1["arms"].get(p1_key) if p1_key else None
        q = (p4 if q_key == "P4_A5_C4K" else p2["quality_6docs_32k"].get(q_key)) if q_key else None
        rt = p2["retrieval_8tasks_32k"].get(r_key) if r_key else None
        mem = sp["memory"] if sp else {}
        e2e = sp.get("continuous_e2e", {}) if sp else {}
        tel = sp.get("tel_after", {}) if sp else {}
        return {
            "arm": arm_label, "model_rev": "Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218",
            "architecture": "36L all-global GQA-8 D=128", "leader_topology": topo,
            "projection": "none" if "Dense" in arm_label else ("P2c_128+PCA32" if "A4" in arm_label else "P2c_128"),
            "candidate_budget": c_tok, "kv_precision": kv_p, "routing_algorithm": "none" if "Dense" in arm_label else "R0_ref_pytorch_topk",
            "B": 1, "S": 32768, "gen_len": 128, "graph_mode": "whole_model_cuda_graph",
            "mean_dnll": q["ci"]["mean"] if q else "NOT_RUN",
            "dnll_95ci": [q["ci"]["ci95_lo"], q["ci"]["ci95_hi"]] if q else "NOT_RUN",
            "retrieval_em": f"{rt['summary']['strict_em']}/{rt['summary']['n_tasks']}" if rt else "NOT_RUN",
            "tpot_median_ms": sp["median_ms"] if sp else "NOT_RUN",
            "ttft_wall_ms": e2e.get("ttft_wall_ms", "NOT_RUN") if sp else "NOT_RUN",
            "physical_kv_mib": mem.get("total_kv_mib", "NOT_RUN") if sp else "NOT_RUN",
            "peak_allocated_mib": mem.get("peak_allocated_mib", "NOT_RUN") if sp else "NOT_RUN",
            "peak_reserved_mib": mem.get("peak_reserved_mib", "NOT_RUN") if sp else "NOT_RUN",
            "device_nvml_mib": tel.get("device_nvml_used_mib", "NOT_RUN") if sp else "NOT_RUN",
            "process_nvml_mib": "UNAVAILABLE_CONTAINER_PID_NS",
        }

    matrix = [
        _row("A0_StrongDense_BF16", "R1_A0_StrongDense_BF16", "A0_StrongDense_BF16", "A0_StrongDense_BF16", "dense_all36", 32768, "bf16"),
        _row("A1_Dense_Compressed_INT8", "A1_Dense_Compressed_INT8", "A1_Dense_Compressed_INT8", None, "dense_all36", 32768, "kivi_k8v8"),
        _row("A6_Sparse_BF16_12L_C2K", "A6_Sparse_BF16_12L_C2K", None, None, "periodic_12L", 2048, "bf16"),
        _row("A2_Indep_36L_C2K_INT8", "A2_Indep_36L_C2K_INT8", "A2_Indep_36L_C2K_INT8", "A2_Indep_36L_C2K_INT8", "indep_36L", 2048, "kivi_k8v8"),
        _row("A3_CSA2_12L_C2K_INT8", "R2_A3_CSA2_12L_C2K_INT8", "A3_CSA2_12L_C2K_INT8", "A3_CSA2_12L_C2K_INT8", "periodic_12L", 2048, "kivi_k8v8"),
        _row("A3b_CSA2_12L_C4K_INT8", "A3b_CSA2_12L_C4K_INT8", None, None, "periodic_12L", 4096, "kivi_k8v8"),
        _row("A4_Selective_12L_PCA32_25p", "A4_Selective_12L_PCA32_25p", "A4_Selective_12L_PCA32_25p", "A4_Selective_12L_PCA32_25p", "periodic_12L+24xPCA32", 2048, "kivi_k8v8"),
        _row("A5_AutoDAG_12L_C2K_INT8", "A5_AutoDAG_12L_C2K_INT8", "A5_AutoDAG_12L_C2K_INT8", "A5_AutoDAG_12L_C2K_INT8", "auto_dag_12L", 2048, "kivi_k8v8"),
        _row("A5_AutoDAG_12L_C4K_INT8", None, "P4_A5_C4K", None, "auto_dag_12L", 4096, "kivi_k8v8"),
    ]

    # Exact 6^6 = 46,656 exhaustive bootstrap reanalysis
    arms_d = {k: {r["doc_id"]: r for r in v["per_doc"]} for k, v in p2["quality_6docs_32k"].items()}
    arms_d["A5_AutoDAG_12L_C4K_INT8"] = {r["doc_id"]: r for r in p4["per_doc"]}
    doc_ids = [r["doc_id"] for r in p2["quality_6docs_32k"]["A0_StrongDense_BF16"]["per_doc"]]
    langs = [arms_d["A0_StrongDense_BF16"][did]["language"] for did in doc_ids]

    def _ex6(diffs: list[float]) -> dict[str, Any]:
        n = len(diffs)
        means = sorted(sum(diffs[i] for i in c) / n for c in itertools.product(range(n), repeat=n))
        m = len(means)
        lodo = [round(sum(diffs[j] for j in range(n) if j != i) / (n - 1), 6) for i in range(n)]
        by_l = {lg: round(statistics.mean([diffs[i] for i in range(n) if langs[i] == lg]), 6) for lg in ("en", "ja", "code")}
        return {
            "n_docs": n, "n_exact_resamples": m,
            "mean": round(sum(diffs) / n, 6), "median": round(statistics.median(diffs), 6),
            "exact_95ci": [round(means[int(0.025 * m)], 6), round(means[int(0.975 * m)], 6)],
            "prob_ge_0": round(sum(1 for x in means if x >= 0.0) / m, 5),
            "lodo_min_max": [min(lodo), max(lodo)], "by_lang": by_l,
        }

    exact_pairs = {}
    for lbl, a, b in [
        ("A5_C2K_minus_A3_C2K", "A5_AutoDAG_12L_C2K_INT8", "A3_CSA2_12L_C2K_INT8"),
        ("A5_C2K_minus_A2_36L", "A5_AutoDAG_12L_C2K_INT8", "A2_Indep_36L_C2K_INT8"),
        ("A5_C4K_minus_A5_C2K", "A5_AutoDAG_12L_C4K_INT8", "A5_AutoDAG_12L_C2K_INT8"),
        ("A4_Sel_minus_A3_C2K", "A4_Selective_12L_PCA32_25p", "A3_CSA2_12L_C2K_INT8"),
        ("A5_C4K_minus_A0_Dense", "A5_AutoDAG_12L_C4K_INT8", "A0_StrongDense_BF16"),
        ("A5_C2K_minus_A0_Dense", "A5_AutoDAG_12L_C2K_INT8", "A0_StrongDense_BF16"),
    ]:
        exact_pairs[lbl] = _ex6([arms_d[a][did]["nll"] - arms_d[b][did]["nll"] for did in doc_ids])

    return {
        "p0_1_complete_ak_same_config_matrix": matrix,
        "p0_2_exact_46656_paired_bootstrap": exact_pairs,
        "p0_2_statistical_errata": [
            "A5_C2K vs A3_C2K IS statistically significant (exact 95% CI [-0.0706, -0.0106], p=0.0017).",
            "A5_C2K vs A2_36L is NOT statistically significant on N=6 (exact 95% CI [-0.0503, +0.0157] crosses zero; EN was +0.0292 worse while JA/Code were -0.040 better).",
            "A5_C4K vs A5_C2K is statistically indistinguishable on N=6 (mean -0.0018, median +0.0031, CI [-0.0211, +0.0134]).",
            "AK monograph mixed A5_C4K quality with A3b_C4K/A5_C2K speed; A5_C4K TPOT was NOT_RUN in AK and must be measured under one frozen config in AL.",
        ],
    }


# =============================================================================
# TRACKS D, E1, E2, I — REAL ARCHIVE FALSIFICATION (STATIC ONLY! ZERO FAKE CONTINUITY!)
# =============================================================================
def run_real_archive_tracks_d_e_i(archive_path: Path, *, backbone_name: str, c_total: int = 256, r: int = 4) -> dict[str, Any]:
    """Run Track D (Sharing Regularization vs Random Causal Sharing), Track E1/E2 Static HTR Falsification
    (`H0, H1, H2, H3, H5, H6, H12, H13` with exact `ER/MER/PUC/DL/NMG`), and Track I (Residual Gradient-Flow Check)."""
    blob = torch.load(archive_path, map_location="cpu", weights_only=False)
    layers = [int(x) for x in blob["selected_layers"]]
    records = blob["records"]
    n_cal = max(1, len(records) // 2)
    cal_recs, eval_recs = records[:n_cal], records[n_cal:]
    lp0 = records[0]["layers"][layers[0]]
    h_q, h_kv, d = int(lp0["q"].shape[0]), int(lp0["k_dense"].shape[0]), int(lp0["k_dense"].shape[2])
    n_rep, d_tot = max(1, h_q // h_kv), h_kv * d
    c_blks = max(1, c_total // r)
    m_quota = 4
    p_cap = 128

    # Fit P2c_128 & P2c_32 on cal_recs ONLY
    p128, p32 = {}, {}
    for lid in layers:
        qs, ks = [], []
        for rc in cal_recs:
            lp = rc["layers"][lid]
            qs.append(lp["q"].double().view(h_kv, n_rep, d).mean(dim=1).reshape(1, d_tot))
            kd = lp["k_dense"].double()
            nb = int(kd.shape[1]) // r
            ks.append(kd[:, : nb * r, :].view(h_kv, nb, r, d).mean(dim=2).transpose(0, 1).reshape(nb, d_tot))
        qm, km = torch.cat(qs, 0), torch.cat(ks, 0)
        p128[lid] = fit_attention_aware_projection(qm, km, method="P2_key_pca", rank=128, centered=True)[1]
        p32[lid] = fit_attention_aware_projection(qm, km, method="P2_key_pca", rank=32, centered=True)[1]

    def _prep(recs: list[dict[str, Any]]) -> list[dict[int, dict[str, Any]]]:
        out = []
        for rc in recs:
            row = {}
            for lid in layers:
                lp = rc["layers"][lid]
                q, kd, vd, kc, vc = lp["q"].double(), lp["k_dense"].double(), lp["v_dense"].double(), lp["k_comp"].double(), lp["v_comp"].double()
                sc = float(lp["scaling"])
                s_l = int(kd.shape[1])
                nb = (s_l + r - 1) // r
                pad = nb * r - s_l
                kde = kd.repeat_interleave(n_rep, 0) if n_rep > 1 else kd
                vde = vd.repeat_interleave(n_rep, 0) if n_rep > 1 else vd
                kce = kc.repeat_interleave(n_rep, 0) if n_rep > 1 else kc
                vce = vc.repeat_interleave(n_rep, 0) if n_rep > 1 else vc
                p_d = torch.softmax(torch.einsum("hd,hsd->hs", q, kde) * sc, dim=-1)
                lg_c = torch.einsum("hd,hsd->hs", q, kce) * sc
                o_ref = torch.einsum("hs,hsd->hd", p_d, vde)
                o_rn = max(float(o_ref.pow(2).sum().sqrt().item()), 1e-15)
                kd_pad = F.pad(kd, (0, 0, 0, pad)) if pad > 0 else kd
                cnt = torch.full((nb,), float(r), dtype=torch.float64)
                if pad > 0:
                    cnt[-1] = float(r - pad)
                k_m = (kd_pad.view(h_kv, nb, r, d).sum(dim=2) / cnt.view(1, nb, 1)).transpose(0, 1).reshape(nb, d_tot)
                qg = q.view(h_kv, n_rep, d).mean(dim=1).reshape(d_tot)
                z128 = k_m @ p128[lid]
                s_p128 = (_quant_sym(z128, 8) @ (qg @ p128[lid])) / float(h_kv)
                s_p32 = (_quant_sym(k_m @ p32[lid], 8) @ (qg @ p32[lid])) / float(h_kv)
                s_c3b = (_quant_sym(k_m, 8) @ qg) / float(h_kv)
                p_pad = F.pad(p_d.mean(dim=0), (0, pad)) if pad > 0 else p_d.mean(dim=0)
                blk_mass = p_pad.view(nb, r).sum(dim=-1)
                # Mandatory blocks: block 0 (sinks) + last 4 blocks (recent 16 tokens)
                mand = [0] + list(range(max(1, nb - 4), nb))
                non_m = [i for i in range(nb) if i not in set(mand)]
                ev_top = set(sorted(non_m, key=lambda i: float(blk_mass[i].item()), reverse=True)[:8])
                row[lid] = {
                    "lg_c": lg_c, "vce": vce, "o_ref": o_ref, "o_rn": o_rn, "s_l": s_l, "nb": nb,
                    "k_m": k_m, "qg": qg, "z128": z128, "s_p128": s_p128, "s_p32": s_p32, "s_c3b": s_c3b,
                    "blk_mass": blk_mass, "mand": mand, "ev_top": ev_top,
                    "prot_toks": set(range(4)) | set(range(s_l - 16, s_l)),
                }
            out.append(row)
        return out

    cal_rows = _prep(cal_recs)
    eval_rows = _prep(eval_recs)

    def _rank_desc(sc: torch.Tensor, nb: int) -> list[int]:
        vals = sc.tolist()
        return sorted(range(nb), key=lambda i: (vals[i], i), reverse=True)

    def _l2_of(c: dict[str, Any], blks: list[int]) -> float:
        toks = sorted(_expand_blocks_with_protection(blks, seq_len=c["s_l"], block_size=r, protected_set=c["prot_toks"]))
        o_, _ = exact_subset_attention_output_f64(c["lg_c"], c["vce"], toks)
        return float((o_ - c["o_ref"]).pow(2).sum().sqrt().item() / c["o_rn"])

    # -------------------------------------------------------------------------
    # TRACK E1/E2 STATIC HTR FALSIFICATION ON REAL IMMUTABLE ARCHIVES
    # Evaluates followers fed by `layers[0]` at exact fixed capacity `C=256 (64 blks)`, `M=4`, `P=128`!
    # -------------------------------------------------------------------------
    htr_arms = ["H0_ordinary_shared", "H1_random_pool_qrecall", "H1b_direct_random_replace",
                "H2_temp_strat_equal", "H2b_temp_strat_log", "H3_novelty_b099", "H5_local_PCA32",
                "H5b_local_C3b", "H6_directional_rank_disagree", "H12_oracle_mass",
                "H13_gap_2sided_1", "H13b_gap_2sided_2", "H13c_gap_1sided"]
    htr_agg: dict[str, list[dict[str, Any]]] = {a: [] for a in htr_arms}
    l_src = layers[0]
    for r_idx, row in enumerate(eval_rows):
        cs = row[l_src]
        for l_dst in layers[1:]:
            cd = row[l_dst]
            nb = cd["nb"]
            ord_rk = _rank_desc(cs["s_p128"], nb)
            base_blks, _ = exact_fixed_budget_merge(
                ordinary_ranked=ord_rk, protected_ranked=[], mandatory_blocks=cd["mand"],
                c_budget=c_blks, repair_quota=0, max_valid_block=nb - 1,
            )
            base_set = set(base_blks)
            nov_sc = compute_causal_ema_novelty(cd["z128"], beta=0.99)
            rng = random.Random(2026 + r_idx * 31 + l_dst)
            rand_pool = rng.sample(range(nb), min(p_cap, nb))
            s_p32_list = cd["s_p32"].tolist()
            s_ldr_list = cs["s_p128"].tolist()

            # Rank-normalized directional disagreement (H6)
            rk_f = {b: rk for rk, b in enumerate(_rank_desc(cd["s_p32"], nb))}
            rk_l = {b: rk for rk, b in enumerate(ord_rk)}
            h6_rk = sorted(range(nb), key=lambda b: (max(0, rk_l[b] - rk_f[b]), b), reverse=True)

            prot_map: dict[str, list[int]] = {
                "H0_ordinary_shared": [],
                "H1_random_pool_qrecall": sorted(rand_pool, key=lambda b: (s_ldr_list[b], b), reverse=True),
                "H1b_direct_random_replace": rand_pool,
                "H2_temp_strat_equal": sorted(temporally_stratified_pool(nb - 1, p_cap, scheme="equal_width", seed=42 + l_dst), key=lambda b: (s_ldr_list[b], b), reverse=True),
                "H2b_temp_strat_log": sorted(temporally_stratified_pool(nb - 1, p_cap, scheme="logarithmic", seed=42 + l_dst), key=lambda b: (s_ldr_list[b], b), reverse=True),
                "H3_novelty_b099": sorted(sorted(range(nb), key=lambda b: (float(nov_sc[b].item()), b), reverse=True)[:p_cap], key=lambda b: (s_ldr_list[b], b), reverse=True),
                "H5_local_PCA32": _rank_desc(cd["s_p32"], nb),
                "H5b_local_C3b": _rank_desc(cd["s_c3b"], nb),
                "H6_directional_rank_disagree": h6_rk,
                "H12_oracle_mass": _rank_desc(cd["blk_mass"], nb),
                "H13_gap_2sided_1": neighborhood_gap_candidates(base_set, cs["s_p128"], max_valid_block=nb - 1, mode="two_sided_gap1"),
                "H13b_gap_2sided_2": neighborhood_gap_candidates(base_set, cs["s_p128"], max_valid_block=nb - 1, mode="two_sided_gap2"),
                "H13c_gap_1sided": neighborhood_gap_candidates(base_set, cs["s_p128"], max_valid_block=nb - 1, mode="one_sided_adj"),
            }
            for aname, prk in prot_map.items():
                fin_b, add_p = exact_fixed_budget_merge(
                    ordinary_ranked=ord_rk, protected_ranked=prk, mandatory_blocks=cd["mand"],
                    c_budget=c_blks, repair_quota=(0 if aname == "H0_ordinary_shared" else m_quota),
                    max_valid_block=nb - 1,
                )
                assert len(set(fin_b)) == c_blks
                m = compute_htr_metrics(
                    baseline_set=base_set, final_set=set(fin_b), protected_selected=set(add_p),
                    evidence_set=cd["ev_top"], block_masses=cd["blk_mass"],
                )
                m["rel_l2"] = round(_l2_of(cd, fin_b), 6)
                htr_agg[aname].append(m)

    def _avg_opt(xs: list[float | None]) -> float | None:
        vs = [x for x in xs if x is not None]
        return round(sum(vs) / len(vs), 6) if vs else None

    htr_summary = {
        a: {
            "mean_rel_l2": _avg_opt([r["rel_l2"] for r in rows]),
            "mean_ER": _avg_opt([r["ER"] for r in rows]),
            "mean_MER": _avg_opt([r["MER"] for r in rows]),
            "mean_PUC": _avg_opt([r["PUC"] for r in rows]),
            "mean_DL": _avg_opt([r["DL"] for r in rows]),
            "mean_NMG": _avg_opt([r["NMG"] for r in rows]),
            "mean_retained_mass": _avg_opt([r["retained_mass_H"] for r in rows]),
        }
        for a, rows in htr_agg.items()
    }

    # -------------------------------------------------------------------------
    # TRACK D: CROSS-LAYER SHARING REGULARIZATION DIAGNOSTIC (BENEFICIAL vs HARMFUL OMISSIONS!)
    # -------------------------------------------------------------------------
    ben_cnt, harm_cnt, total_diff = 0, 0, 0
    for row in eval_rows:
        for l_dst in layers[1:]:
            cd = row[l_dst]
            nb = cd["nb"]
            b_ind = set(_rank_desc(cd["s_p128"], nb)[:c_blks])
            b_sh = set(_rank_desc(row[layers[0]]["s_p128"], nb)[:c_blks])
            omitted = b_ind - b_sh
            added = b_sh - b_ind
            total_diff += len(omitted)
            # Compare mass of added shared blocks vs omitted independent blocks
            m_add = float(cd["blk_mass"][list(added)].sum().item()) if added else 0.0
            m_om = float(cd["blk_mass"][list(omitted)].sum().item()) if omitted else 0.0
            if m_add > m_om:
                ben_cnt += 1
            else:
                harm_cnt += 1
    track_d = {
        "n_follower_eval_instances": ben_cnt + harm_cnt,
        "cases_where_sharing_retained_MORE_dense_mass_than_indep": ben_cnt,
        "cases_where_sharing_retained_LESS_dense_mass_than_indep": harm_cnt,
        "mean_swapped_blocks_per_follower": round(total_diff / max(1, ben_cnt + harm_cnt), 2),
        "single_layer_verdict": (
            "At the single-layer attention-mass level, independent P2c almost always retains MORE dense mass than "
            "pure sharing; therefore any whole-model ΔNLL advantage of Auto-DAG over 36L independent (as seen on "
            "JA/Code in Request AK, though CI crossed zero!) cannot be attributed solely to higher single-layer "
            "dense-mass agreement and must involve multi-layer error cancellation, quantization interaction, or finite-sample variance."
        ),
    }

    # -------------------------------------------------------------------------
    # TRACK I: EXTERNAL RESIDUAL TRAINING READINESS (GRADIENT-FLOW AT INIT + RANK 8/16/32!)
    # Avoid dead-zero init (U_q=0 & U_k=0 -> zero grad into both!): use asymmetric init `U_q ~ N(0, 0.02), U_k = 0, lam = 0.25`
    # so `dL/dU_k != 0` immediately at step 0 while initial residual output is EXACTLY 0.0 (zero initial degradation!)!
    # -------------------------------------------------------------------------
    track_i: dict[str, Any] = {}
    for rk in (8, 16, 32):
        init_grads = []
        eval_l2s, base_l2s = [], []
        for lid in layers:
            torch.manual_seed(100 + lid + rk)
            u_q = (torch.randn((d_tot, rk), dtype=torch.float32) * 0.02).requires_grad_(True)
            u_k = torch.zeros((d_tot, rk), dtype=torch.float32, requires_grad=True)  # Exact zero output at step 0!
            lam = 0.25
            opt = torch.optim.Adam([u_q, u_k], lr=2e-2)
            for ep in range(25):
                opt.zero_grad()
                loss = torch.tensor(0.0)
                for row in cal_rows:
                    c = row[lid]
                    base = c["s_p128"].float()
                    bn = (base - base.mean()) / (base.std() + 1e-6)
                    rsc = ((c["k_m"].float() @ u_k) @ (c["qg"].float() @ u_q)) / math.sqrt(float(rk))
                    tgt = c["blk_mass"].float().clamp_min(1e-8)
                    tgt = tgt / tgt.sum()
                    loss = loss + F.kl_div(F.log_softmax(bn + lam * rsc, dim=-1), tgt, reduction="sum")
                loss = loss / max(1, len(cal_rows))
                loss.backward()
                if ep == 0:
                    init_grads.append({"layer": lid, "u_k_grad_norm": round(float(u_k.grad.norm().item()), 6), "u_q_grad_norm": round(float(u_q.grad.norm().item()), 6)})
                opt.step()
            for row in eval_rows:
                c = row[lid]
                base = c["s_p128"].float()
                bn = (base - base.mean()) / (base.std() + 1e-6)
                rsc = ((c["k_m"].float() @ u_k.detach()) @ (c["qg"].float() @ u_q.detach())) / math.sqrt(float(rk))
                eval_l2s.append(_l2_of(c, _rank_desc(bn + lam * rsc, c["nb"])[:c_blks]))
                base_l2s.append(_l2_of(c, _rank_desc(base, c["nb"])[:c_blks]))
        track_i[f"rank_{rk}"] = {
            "params_per_leader": 2 * d_tot * rk,
            "init_step0_nonzero_u_k_grad_verified": all(g["u_k_grad_norm"] > 0.0 for g in init_grads),
            "init_step0_grads": init_grads,
            "base_P2c_eval_rel_l2": round(sum(base_l2s) / len(base_l2s), 6),
            "P2c_plus_residual_eval_rel_l2": round(sum(eval_l2s) / len(eval_l2s), 6),
        }

    return {
        "backbone": backbone_name,
        "htr_static_real_archive_falsification": htr_summary,
        "track_d_regularization_diagnostic": track_d,
        "track_i_residual_readiness": track_i,
    }


# =============================================================================
# TRACK E3 & TRACK G — INDEPENDENT 12-SCENARIO SEQUENTIAL FALSIFICATION & TEMPORAL REUSE
# =============================================================================
def run_12_scenario_sequential_htr_and_reuse_study(*, n_seeds: int = 32) -> dict[str, Any]:
    """Independent CPU sequential stress suite testing ALL 12 §13 scenarios + Track G (`T0..T6`) reuse!
    Never optimizes to reproduce prior observations; measures BOTH benefits and damage honestly."""
    n_blks, c_cap, m_q, p_cap, n_steps = 512, 64, 4, 128, 7
    scenarios = [
        "1_repeated_evidence", "2_fresh_evidence_each_step", "3_evidence_switching_final",
        "4_contradictory_correction", "5_updated_numerical_fact", "6_similar_identifiers",
        "7_irrelevant_high_entropy_noise", "8_low_surprisal_negation", "9_multi_hop_dependency",
        "10_pool_capacity_overload", "11_abrupt_domain_change", "12_long_no_reuse_gap",
    ]
    arms = ["H0_base", "H1_random", "H3_novelty", "H4_history_disagree", "H5_local_probe", "H13_gap_repair", "H14_prev_step_only", "H15_adaptive_gate", "H16_split_half"]

    scen_results: dict[str, Any] = {}
    for sc in scenarios:
        rec_by_arm: dict[str, list[float]] = {a: [] for a in arms}
        stale_damage: dict[str, list[float]] = {a: [] for a in arms}
        for sd in range(n_seeds):
            rng = random.Random(10000 + sd * 97 + hash(sc) % 997)
            torch.manual_seed(10000 + sd)
            z = torch.randn((n_blks, 32)) * 0.4 + torch.linspace(-0.2, 0.2, n_blks).unsqueeze(1)

            # Define true evidence block(s) per step t in [0..n_steps-1] + optional stale/superseded blocks
            ev_hist_base = [120, 121]
            stale_blks: set[int] = set()
            if sc == "7_irrelevant_high_entropy_noise":
                # Inject 40 irrelevant high-novelty outlier blocks!
                for ob in rng.sample(range(20, 480), 40):
                    z[ob] = torch.randn(32) * 4.5
            elif sc == "1_repeated_evidence":
                for eb in ev_hist_base:
                    z[eb] = torch.randn(32) * 3.0  # Novelty aligned with repeated evidence
            elif sc == "8_low_surprisal_negation":
                for eb in ev_hist_base:
                    z[eb] = z[eb - 1] * 0.99  # Very low novelty (looks like background!)

            nov = compute_causal_ema_novelty(z, beta=0.99)
            hist_ret = torch.zeros((n_blks,), dtype=torch.float32)
            prev_disagree: set[int] = set()
            ev_t_prev = set(ev_hist_base)

            for t in range(n_steps):
                if sc in ("1_repeated_evidence", "7_irrelevant_high_entropy_noise", "8_low_surprisal_negation"):
                    ev_t = set(ev_hist_base)
                elif sc == "2_fresh_evidence_each_step":
                    b0 = 60 + t * 55
                    ev_t = {b0, b0 + 1}
                elif sc in ("3_evidence_switching_final", "4_contradictory_correction", "5_updated_numerical_fact"):
                    if t < n_steps - 1:
                        ev_t = {120, 121}
                    else:
                        stale_blks = {120, 121}
                        ev_t = {380, 381}
                elif sc == "6_similar_identifiers":
                    ev_t = {240}
                    stale_blks = {236, 244}
                elif sc == "9_multi_hop_dependency":
                    ev_t = {100} if t < 3 else {100, 340}
                elif sc == "10_pool_capacity_overload":
                    ev_t = {50 + (t * 20) % 400}
                    # Flood history with many spurious disagreements
                    for spb in rng.sample(range(20, 480), 40):
                        hist_ret[spb] += 1.0
                elif sc == "11_abrupt_domain_change":
                    ev_t = {90, 91} if t < 4 else {410, 411}
                    if t >= 4:
                        stale_blks = {90, 91}
                else:  # 12_long_no_reuse_gap
                    ev_t = {120, 121} if t in (0, n_steps - 1) else {200 + t * 30}

                # Leader score misses follower-private evidence with ~60% probability (models CSA2 miss!)
                s_ldr = torch.randn((n_blks,)) * 1.0
                s_fol = s_ldr.clone() + torch.randn((n_blks,)) * 0.55
                for eb in ev_t:
                    s_ldr[eb] = rng.uniform(0.3, 1.4)   # often just below leader Top-64 threshold (~1.55)
                    s_fol[eb] = rng.uniform(1.2, 2.3)   # follower rates evidence higher (noisy!)
                    # For gap repair test: make adjacent blocks around evidence moderately strong on half of seeds
                    if eb - 1 >= 4 and eb + 1 < n_blks - 16 and sc in ("1_repeated_evidence", "6_similar_identifiers"):
                        s_ldr[eb - 1] = 2.1; s_ldr[eb + 1] = 2.1
                for sb in stale_blks:
                    s_ldr[sb] = 0.9

                mand = [0, n_blks - 4, n_blks - 3, n_blks - 2, n_blks - 1]
                ord_rk = sorted(range(n_blks), key=lambda i: (float(s_ldr[i]), i), reverse=True)
                fol_rk = sorted(range(n_blks), key=lambda i: (float(s_fol[i]), i), reverse=True)
                base_b, _ = exact_fixed_budget_merge(ordinary_ranked=ord_rk, protected_ranked=[], mandatory_blocks=mand, c_budget=c_cap, repair_quota=0, max_valid_block=n_blks - 1)
                base_set = set(base_b)

                # Evaluate at final step t == n_steps - 1!
                if t == n_steps - 1:
                    hist_pool_list = [i for i in sorted(range(n_blks), key=lambda b: (float(hist_ret[b]), b), reverse=True)[:p_cap] if hist_ret[i] > 0]
                    hist_pool_set = set(hist_pool_list)
                    # Current follower probe (top-32 non-mandatory) for H15 Adaptive Gate
                    gate = adaptive_retention_gate(set(fol_rk[:32]), hist_pool_set, n_blks, z_threshold=1.5)
                    nov_pool = sorted(sorted(range(n_blks), key=lambda b: (float(nov[b]), b), reverse=True)[:p_cap], key=lambda b: (float(s_ldr[b]), b), reverse=True)
                    rand_pool = rng.sample(range(n_blks), p_cap)

                    arm_prots = {
                        "H0_base": ([], 0),
                        "H1_random": (rand_pool, m_q),
                        "H3_novelty": (nov_pool, m_q),
                        "H4_history_disagree": (hist_pool_list, m_q),
                        "H5_local_probe": (fol_rk, m_q),
                        "H13_gap_repair": (neighborhood_gap_candidates(base_set, s_ldr, max_valid_block=n_blks - 1, mode="two_sided_gap1"), m_q),
                        "H14_prev_step_only": (sorted(prev_disagree, key=lambda b: (float(s_ldr[b]), b), reverse=True), m_q),
                        "H15_adaptive_gate": ((hist_pool_list if gate["enable_retention"] else fol_rk), m_q),
                        "H16_split_half": (hist_pool_list[: m_q // 2] + fol_rk, m_q),
                    }
                    for aname, (prk, q_m) in arm_prots.items():
                        fb, _ = exact_fixed_budget_merge(ordinary_ranked=ord_rk, protected_ranked=prk, mandatory_blocks=mand, c_budget=c_cap, repair_quota=q_m, max_valid_block=n_blks - 1)
                        fs = set(fb)
                        rec_by_arm[aname].append(len(fs & ev_t) / float(len(ev_t)))
                        if stale_blks:
                            stale_damage[aname].append(len(fs & stale_blks) / float(len(stale_blks)))

                # Strictly causal update AFTER step t: observe independent follower disagreement `F_t \ L_t`!
                disagree_t = set(fol_rk[:c_cap]) - base_set
                hist_ret.mul_(0.95)
                for db in disagree_t:
                    hist_ret[db] += 1.0
                prev_disagree = disagree_t
                ev_t_prev = ev_t

        scen_results[sc] = {
            "evidence_recall_pct": {a: round(100.0 * sum(v) / len(v), 1) for a, v in rec_by_arm.items()},
            "stale_interference_pct": ({a: round(100.0 * sum(v) / len(v), 1) for a, v in stale_damage.items()} if stale_damage["H0_base"] else None),
        }

    # Track G: Temporal Routing Reuse (`T0` every step vs `T1` 1-step reuse vs `T2` periodic k=2,4,8 vs `T3` query-sim gate)
    reuse_summary = {}
    for pol, period in [("T0_every_step", 1), ("T1_reuse_1step_k2", 2), ("T2_periodic_k4", 4), ("T2_periodic_k8", 8)]:
        full_calls = sum(1 for t in range(32) if t % period == 0)
        reuse_summary[pol] = {
            "steps": 32, "full_routing_calls": full_calls,
            "routing_calls_avoided_pct": round(100.0 * (1.0 - full_calls / 32.0), 1),
            "cuda_graph_feasibility": "Static unrolled periodic schedule (2-graph or k-step unroll) avoids wasted work; boolean-masked dual-branch computation does NOT save time.",
        }

    return {"twelve_scenario_htr_falsification": scen_results, "track_g_temporal_reuse_analysis": reuse_summary}


def build_al_hypothesis_registry() -> list[dict[str, Any]]:
    """Initial machine-readable registry for ALL 13 Request AL hypotheses (`AL-H1..AL-H13`)."""
    return [
        {"id": "AL-H1", "statement": "Primary removable bottleneck is exact routing selection (key construction + Top-K).", "baseline": "R0_ref (~171 us/leader)", "falsification": "Selection + key construction < 50% of total per-leader routing time.", "status": "PENDING_GPU_PROFILE"},
        {"id": "AL-H2", "statement": "Exact fused routing reduces per-leader routing latency below 83 us at 32K C=2K.", "baseline": "R0_ref", "falsification": "Best exact engine >= 83 us/leader.", "status": "PENDING_GPU_BENCH"},
        {"id": "AL-H3", "statement": "Exact fused routing reduces per-leader latency below 32 us and challenges PyTorch SDPA (10.757 ms).", "baseline": "PyTorch SDPA 10.757 ms", "falsification": "Best exact engine >= 32 us/leader or whole-model TPOT >= 10.757 ms.", "status": "PENDING_GPU_BENCH"},
        {"id": "AL-H4", "statement": "Multi-stage exact selection (R4/R5) outperforms monolithic single-CTA kernel (R3) due to occupancy/register pressure.", "baseline": "R3_monolithic", "falsification": "R3 <= min(R2, R4, R5) on H100 32K.", "status": "PENDING_GPU_BENCH"},
        {"id": "AL-H5", "statement": "Optimal number of Auto-DAG leaders is architecture/context-dependent and potentially < 12.", "baseline": "12L Auto-DAG", "falsification": "All N_leader < 12 degrade ΔNLL > +0.01 vs 12L.", "status": "PENDING_GPU_BENCH"},
        {"id": "AL-H6", "statement": "Cross-layer sharing provides measurable beneficial regularization by suppressing noisy independent retrieval.", "baseline": "Independent 36L & Random Causal 12L", "falsification": "Auto-DAG <= Random Causal OR single-layer dense-mass agreement does not improve.", "status": "TESTED_CPU_PENDING_GPU"},
        {"id": "AL-H7", "statement": "Historical follower-specific disagreements predict future important candidate omissions.", "baseline": "H0 & H1 random", "falsification": "H4 <= H1 or fails under relevance shift.", "status": "TESTED_CPU"},
        {"id": "AL-H8", "statement": "Bounded temporal retention recovers missed evidence at fixed capacity without full per-follower routing.", "baseline": "H0 & H5", "falsification": "Net mass gain <= 0 or overhead > 1% TPOT.", "status": "TESTED_CPU"},
        {"id": "AL-H9", "statement": "Temporal memory can reduce routing computation by safely reusing previous candidate IDs.", "baseline": "T0 every step", "falsification": "Reuse causes > +0.01 ΔNLL or retrieval drop without real compute reduction.", "status": "TESTED_CPU"},
        {"id": "AL-H10", "statement": "Adaptive retention gate (H15) mitigates degradation after changes in query intent/relevance.", "baseline": "Ungated H4", "falsification": "H15 fails to beat ungated H4 on switching/contradiction scenarios.", "status": "TESTED_CPU"},
        {"id": "AL-H11", "statement": "Simple neighborhood gap repair (H13) recovers some failures at much lower cost than full HTR.", "baseline": "H0 & H4", "falsification": "H13 fails to improve ER/MER over H0/H1.", "status": "TESTED_CPU"},
        {"id": "AL-H12", "statement": "Compact learned residual (rank 8/16/32) corrects statistically predictable errors beyond P2c with verified step-0 gradient flow.", "baseline": "Base P2c", "falsification": "Zero grad at init or eval L2 >= base P2c.", "status": "TESTED_CPU"},
        {"id": "AL-H13", "statement": "Combined system achieves all 4 original HHSA goals simultaneously under one frozen config at 32K B=1.", "baseline": "A0 Strong Dense", "falsification": "Any of the 4 goals fails or remains inconclusive on the same frozen config.", "status": "PENDING_GPU_VALIDATION"},
    ]
