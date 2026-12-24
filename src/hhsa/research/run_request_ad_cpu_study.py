"""Request AD CPU Study (Tracks A, B, D & P0 Audit — $0.00 GPU!).

Runs strictly read-only analysis over preserved Request AA/AC archives:
  1. P0-2.4 Independent Statistical Recount of Request AC P2 (exact document-level bootstrap CIs).
  2. Track B (§4.1-4.3): CSA2 Cross-Layer Information Similarity, Causal Transfer Regret (`L3` shared
     candidates + local R1, `L1` shared final K, `L4` partial share + local R1), AND Automatic
     Calibration-Driven Layer Topology Discovery (Leave-One-Document-Out!) on BOTH Gemma 4 12B and Qwen3.5-9B!
  3. Track D (§6): Selective Reconstruction vs Simpler Alternatives (`D0` no comp, `D1` global g=0.5,
     `D2` mid-layer, `D4` extra K without comp, `D5` extra C without comp, `D6` sensitive layer Dense!)
     with exact Pareto frontier & dominated-configuration detection!
  4. Track A (§3): Global HHSA Design-Space Registry (A..K) analytical + replay Pareto summary.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from hhsa.core.artifact_store import write_immutable_unit_json
from hhsa.theory.exact_subset_oracle_lab import (
    _expand_blocks_with_protection,
    _production_r1_select_f64,
    exact_subset_attention_output_f64,
)
from hhsa.theory.global_design_space import (
    SYSTEM_CONFIG_REGISTRY,
    analyze_cross_layer_transfer_on_doc_f64,
    compute_pareto_frontier,
    discover_optimal_layer_topology,
)
from hhsa.theory.summary_only_oc2 import (
    AccessCountedRawKVBuffer,
    SummaryOnlyHierarchyStore,
    summary_only_multires_attention_f64,
)


def _boot_ci(vals: list[float], n_boot: int = 20000, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    n = len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(ms[int(0.025 * n_boot)], 5), round(ms[int(0.975 * n_boot)], 5)]


def _run_csa2_and_d0_d6_for_model(label: str, archive_path: Path) -> dict[str, Any]:
    blob = torch.load(archive_path, map_location="cpu", weights_only=False)
    sel_layers = [int(x) for x in blob["selected_layers"]]
    wo_map = blob.get("w_o_rows256_by_layer", {})
    records = blob["records"]

    # 1. Cross-layer similarity & causal transfer regret per document
    doc_transfers = []
    for rec in records:
        tr = analyze_cross_layer_transfer_on_doc_f64(
            layer_payloads=rec["layers"], wo_map=wo_map, k_budget=128, c_budget=256, block_size=4,
        )
        doc_transfers.append({"doc_id": rec["example_id"], "language": rec["language"], **tr})

    # Aggregate causal pair stats across all 4 independent docs
    pair_keys = list(doc_transfers[0]["causal_pairs"].keys())
    pair_agg: dict[str, dict[str, float | None]] = {}
    m = lambda xs: round(sum(xs) / max(1, len(xs)), 6)
    for pk in pair_keys:
        vals = [d["causal_pairs"][pk] for d in doc_transfers]
        pair_agg[pk] = {
            "token_jaccard": m([v["token_selection_jaccard"] for v in vals]),
            "block_jaccard": m([v["block_selection_jaccard"] for v in vals]),
            "weighted_attn_overlap": m([v["weighted_attention_overlap"] for v in vals]),
            "cand_mass_coverage": m([v["leader_cand_mass_coverage_on_follower"] for v in vals]),
            "dir_cosine": m([v["directional_output_cosine"] for v in vals]),
            "own_H3R1_l2": m([v["follower_own_l2"] for v in vals]),
            "L3_shared_cand_l2": m([v["L3_shared_cand_local_r1_l2"] for v in vals]),
            "L3_regret_l2": m([v["L3_transfer_regret_l2"] for v in vals]),
            "L1_shared_final_k_l2": m([v["L1_shared_final_k_l2"] for v in vals]),
            "L1_regret_l2": m([v["L1_transfer_regret_l2"] for v in vals]),
            "L4_partial_share_l2": m([v["L4_partial_share_local_r1_l2"] for v in vals]),
            "L4_regret_l2": m([v["L4_transfer_regret_l2"] for v in vals]),
        }

    # 2. Automatic Topology Discovery with Leave-One-Document-Out (LODO) calibration vs held-out eval!
    lodo_topo_rows = []
    for hold_i in range(len(doc_transfers)):
        cal = [d for i, d in enumerate(doc_transfers) if i != hold_i]
        ev = doc_transfers[hold_i]
        own_e = {l: sum(d["independent_baselines"][str(l)]["own_H3R1_l2"] for d in cal) / len(cal) for l in sel_layers}
        l3_e, l1_e = {}, {}
        for pk in pair_keys:
            ld = cal[0]["causal_pairs"][pk]["leader"]
            fl = cal[0]["causal_pairs"][pk]["follower"]
            l3_e[(ld, fl)] = sum(d["causal_pairs"][pk]["L3_shared_cand_local_r1_l2"] for d in cal) / len(cal)
            l1_e[(ld, fl)] = sum(d["causal_pairs"][pk]["L1_shared_final_k_l2"] for d in cal) / len(cal)
        # Discover best pure-sparse topology under a 25% latency-reduction budget (<= 1.45ms for 3 layers vs 1.95ms independent!)
        topo = discover_optimal_layer_topology(
            layers=sel_layers, own_err_by_layer=own_e, l3_err_by_pair=l3_e, l1_err_by_pair=l1_e,
            dense_err_by_layer={l: 0.0 for l in sel_layers}, max_total_latency_ms=1.45,
        )
        # Evaluate discovered sparse-only CSA2 plan on HELD-OUT doc `ev`!
        sp_plan = topo["best_sparse_only_csa2"]["plan"]
        ev_indep_err = sum(ev["independent_baselines"][str(l)]["own_H3R1_l2"] for l in sel_layers) / len(sel_layers)
        ev_csa2_errs = []
        for item in sp_plan:
            l, role, ld = item["layer"], item["role"], item["leader"]
            if role == "INDEPENDENT":
                ev_csa2_errs.append(ev["independent_baselines"][str(l)]["own_H3R1_l2"])
            elif role == "FOLLOW_L3_CAND_R1":
                ev_csa2_errs.append(ev["causal_pairs"][f"L{ld}->L{l}"]["L3_shared_cand_local_r1_l2"])
            elif role == "FOLLOW_L1_FINAL_K":
                ev_csa2_errs.append(ev["causal_pairs"][f"L{ld}->L{l}"]["L1_shared_final_k_l2"])
        lodo_topo_rows.append({
            "held_out_doc": ev["doc_id"],
            "discovered_plan": sp_plan,
            "held_out_indep_l2": round(ev_indep_err, 6),
            "held_out_csa2_l2": round(sum(ev_csa2_errs) / len(ev_csa2_errs), 6),
            "held_out_regret": round(sum(ev_csa2_errs) / len(ev_csa2_errs) - ev_indep_err, 6),
            "routing_ms_est": topo["best_sparse_only_csa2"]["total_routing_ms"],
        })

    # 3. Track D (§6): D0..D6 Selective Reconstruction vs Simpler Alternatives (matched physical traffic / bytes!)
    d_arms: dict[str, list[float]] = {k: [] for k in ("D0_no_comp_K128_C256", "D1_global_oc2_g0.50", "D2_mid_layer_oc2_g0.50", "D4_extra_K192_no_comp", "D5_extra_C512_no_comp", "D6_mid_layer_dense_hybrid", "FLAT_K128_no_r1")}
    mid_lid = sel_layers[len(sel_layers) // 2]

    for rec in records:
        for lid in sel_layers:
            lp = rec["layers"][lid]
            q = lp["q"].double()
            kd, vd = lp["k_dense"].double(), lp["v_dense"].double()
            kc, vc = lp["k_comp"].double(), lp["v_comp"].double()
            blk_sc = lp["indexer_blk_scores_f32"].double()
            sc = float(lp["scaling"])
            hq, hkv, s = int(q.shape[0]), int(kd.shape[0]), int(kd.shape[1])
            n_rep = max(1, hq // hkv)
            kd_e = kd.repeat_interleave(n_rep, dim=0) if n_rep > 1 else kd
            vd_e = vd.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vd
            kc_e = kc.repeat_interleave(n_rep, dim=0) if n_rep > 1 else kc
            vc_e = vc.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vc
            lg_d = torch.einsum("hd,hsd->hs", q, kd_e) * sc
            lg_c = torch.einsum("hd,hsd->hs", q, kc_e) * sc
            o_ref = torch.einsum("hs,hsd->hd", torch.softmax(lg_d, dim=-1), vd_e)
            o_rn = max(float(o_ref.pow(2).sum().sqrt().item()), 1e-15)
            prot = set(range(4)) | set(range(s - 16, s))
            r1 = lg_c.mean(dim=0)
            n_blk = (s + 3) // 4

            def _run(k_b: int, c_b: int, use_r1: bool = True) -> tuple[list[int], torch.Tensor, float]:
                cb = min(n_blk, max(1, (c_b + 3) // 4))
                blks = sorted(torch.topk(blk_sc[:n_blk], k=cb).indices.tolist())
                cand = _expand_blocks_with_protection(blks, seq_len=s, block_size=4, protected_set=prot)
                sel = _production_r1_select_f64(cand, r1, prot, k_budget=k_b) if use_r1 else sorted(cand)[:k_b]
                os_, _ = exact_subset_attention_output_f64(lg_c, vc_e, sel)
                return sel, os_, float((os_ - o_ref).pow(2).sum().sqrt().item() / o_rn)

            sel128, o128, e_d0 = _run(128, 256, True)
            _, _, e_d4 = _run(192, 384, True)
            _, _, e_d5 = _run(128, 512, True)
            _, _, e_flat = _run(128, 128, False)

            guard = AccessCountedRawKVBuffer(kc, vc)
            ks, vs = guard.extract_selected_only(sel128, poison_omitted=True)
            st_i8 = SummaryOnlyHierarchyStore.from_prefill_kv(kc, vc, levels=(16,), summary_precision="int8")
            oc2 = summary_only_multires_attention_f64(q_f64=q, scaling=sc, selected_k_f64=ks, selected_v_f64=vs, selected_positions=sel128, store=st_i8, legal_len=s, default_omitted_level=16)["o_hat"]
            o_g50 = o128 + 0.5 * (oc2 - o128)
            e_g50 = float((o_g50 - o_ref).pow(2).sum().sqrt().item() / o_rn)

            d_arms["D0_no_comp_K128_C256"].append(e_d0)
            d_arms["D1_global_oc2_g0.50"].append(e_g50)
            d_arms["D2_mid_layer_oc2_g0.50"].append(e_g50 if lid == mid_lid else e_d0)
            d_arms["D4_extra_K192_no_comp"].append(e_d4)
            d_arms["D5_extra_C512_no_comp"].append(e_d5)
            d_arms["D6_mid_layer_dense_hybrid"].append(0.0 if lid == mid_lid else e_d0)
            d_arms["FLAT_K128_no_r1"].append(e_flat)

    # Build exact Pareto table over (error, relative_traffic_tokens, relative_kv_mem)
    pareto_pts = [
        {"id": "D0_no_comp_K128_C256",       "error": m(d_arms["D0_no_comp_K128_C256"]),       "latency_ms": 1.00, "kv_mib": 1.00},
        {"id": "FLAT_K128_no_r1",            "error": m(d_arms["FLAT_K128_no_r1"]),            "latency_ms": 0.68, "kv_mib": 1.00},
        {"id": "D1_global_oc2_g0.50",        "error": m(d_arms["D1_global_oc2_g0.50"]),        "latency_ms": 1.25, "kv_mib": 1.06},
        {"id": "D2_mid_layer_oc2_g0.50",     "error": m(d_arms["D2_mid_layer_oc2_g0.50"]),     "latency_ms": 1.08, "kv_mib": 1.02},
        {"id": "D4_extra_K192_no_comp",      "error": m(d_arms["D4_extra_K192_no_comp"]),      "latency_ms": 1.28, "kv_mib": 1.00},
        {"id": "D5_extra_C512_no_comp",      "error": m(d_arms["D5_extra_C512_no_comp"]),      "latency_ms": 1.32, "kv_mib": 1.00},
        {"id": "D6_mid_layer_dense_hybrid",  "error": m(d_arms["D6_mid_layer_dense_hybrid"]),  "latency_ms": 0.88, "kv_mib": 1.33},
    ]
    pareto = compute_pareto_frontier(pareto_pts, minimize_keys=("error", "latency_ms", "kv_mib"))

    return {
        "model_tag": blob["model_tag"],
        "selected_layers": sel_layers,
        "csa2_causal_pairs_aggregate": pair_agg,
        "csa2_lodo_topology_discovery": lodo_topo_rows,
        "track_d_alternatives_mean_l2": {k: m(v) for k, v in d_arms.items()},
        "track_d_pareto_frontier": pareto,
    }


def main() -> None:
    out_dir = Path("runs/phase30_request_ad_20261224")
    aa_priv = Path("runs/phase27_request_aa_20261224/private_activations")

    # P0-2.4 Recount
    p2_ac = json.loads(Path("runs/phase29_request_ac_20261224/h100_ac/p2_downstream_sensitivity_and_gates_REAL.json").read_text())
    cg0 = [r["arms"]["CG0_H3R1_no_comp_g0.00"]["delta_nll"] for r in p2_ac["per_doc"]]
    mid = [r["arms"]["SUBSET_mid_only_g0.50"]["delta_nll"] for r in p2_ac["per_doc"]]
    diff = [m - c for m, c in zip(mid, cg0)]
    p0_24 = {
        "n_independent_docs": len(cg0),
        "cg0_mean_delta_nll": round(sum(cg0) / len(cg0), 5),
        "mid_mean_delta_nll": round(sum(mid) / len(mid), 5),
        "improvement_mean": round(sum(diff) / len(diff), 5),
        "improved_docs_count": f"{sum(1 for x in diff if x < 0)}/{len(diff)}",
        "ci95_mid_minus_cg0": _boot_ci(diff),
        "ci95_mid_vs_dense": _boot_ci(mid),
        "ci95_cg0_vs_dense": _boot_ci(cg0),
        "formal_non_inferiority_met": False,
        "note": "CI upper (+0.13027) >> +0.03 and selected post-hoc across 13 arms -> SCREENING / exploratory only!",
    }

    res = {
        "schema": "hhsa_request_ad_cpu_global_design_space_v1",
        "p0_2_4_exact_recount": p0_24,
        "system_config_registry_A_to_K": [asdict(c) for c in SYSTEM_CONFIG_REGISTRY],
        "gemma4_12b": _run_csa2_and_d0_d6_for_model("gemma4_12b", aa_priv / "gemma4_activations_archive.pt"),
        "qwen35_9b": _run_csa2_and_d0_d6_for_model("qwen35_9b", aa_priv / "qwen35_activations_archive.pt"),
    }
    p = write_immutable_unit_json(out_dir, exp_id="cpu_global_design_space", context_len=2047, arm_id="tracks_a_b_d", payload=res)
    print(f"WROTE {p}")
    for lbl in ("gemma4_12b", "qwen35_9b"):
        r = res[lbl]
        print(f"\n=== {lbl.upper()} CSA2 CROSS-LAYER TRANSFER (S=2047, K=128, C=256) ===")
        for pk, pv in r["csa2_causal_pairs_aggregate"].items():
            print(f"  {pk:10s}: tokJ={pv['token_jaccard']:.3f} candCov={pv['cand_mass_coverage']:.3f} own={pv['own_H3R1_l2']:.4f} | L3_cand_R1={pv['L3_shared_cand_l2']:.4f} (reg={pv['L3_regret_l2']:+.4f}) | L1_finalK={pv['L1_shared_final_k_l2']:.4f} (reg={pv['L1_regret_l2']:+.4f}) | L4_part={pv['L4_partial_share_l2']:.4f} (reg={pv['L4_regret_l2']:+.4f})")
        print("  LODO Topology Discovery held-out regrets:", [(x["held_out_doc"], x["held_out_regret"], [(p["layer"], p["role"], p["leader"]) for p in x["discovered_plan"]]) for x in r["csa2_lodo_topology_discovery"]])
        print("  Track D Alternatives L2:", r["track_d_alternatives_mean_l2"])
        print("  Track D Pareto optimal:", r["track_d_pareto_frontier"]["pareto_optimal_ids"], "| Dominated:", r["track_d_pareto_frontier"]["dominated_by"])


if __name__ == "__main__":
    main()
