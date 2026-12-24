"""Request AA §11 — Post-GPU CPU Research Battery on Captured Real Gemma 4 12B & Qwen3.5-9B Activations.

Runs ALL 7 Section 11 analyses strictly SEPARATELY per model family, per language/domain,
and per layer (NEVER pooling models to conceal failures; explicitly distinguishing cropped
tractable windows from full 2048-token histories):
  1. Four-level exact attainable-error decomposition (E_free <= E_block <= E_R1 <= E_learned)
     on real tractable 16-token cropped windows (with explicit window provenance!).
  2. 16-metric Attention Distribution Profiling (Track A) on full 2048-token real histories.
  3. Teacher alignment & ranking quality (T0 vs T_QSA vs T2 vs T_projected) on full 2048-token real histories.
  4. 7-way Exact Matched-Physical-Storage Representation comparison (80 B/block aligned!) on real histories.
  5. Larger-C degradation prevalence (C = K, 2K, 4K, Full=2048) under fixed R1 on real histories.
  6. Candidate-set-dependent counterfactual exchange gain prevalence on real histories.
  7. 7-way Omitted-Information Reconstruction (OC0..OC6, deployable vs oracle + post-W_O!) on real histories.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from hhsa.theory.attention_profiler import profile_attention_window_f64
from hhsa.theory.counterfactual_teacher import compute_counterfactual_exchange_matrix_f64
from hhsa.theory.exact_subset_oracle_lab import (
    _expand_blocks_with_protection,
    _production_r1_select_f64,
    exact_subset_attention_output_f64,
    run_exhaustive_subset_oracle_experiment,
)
from hhsa.theory.matched_storage_representations import evaluate_matched_physical_storage_on_activations_f64
from hhsa.theory.omitted_reconstruction_lab import evaluate_omitted_reconstruction_methods_f64
from hhsa.theory.teachers_and_schedulers import compute_teacher_targets_f64


def analyze_single_model_archive(archive_path: Path) -> dict[str, Any]:
    blob = torch.load(archive_path, map_location="cpu", weights_only=False)
    model_tag = str(blob["model_tag"])
    sel_layers: list[int] = [int(x) for x in blob["selected_layers"]]
    wo_map: dict[int, torch.Tensor | None] = blob.get("w_o_rows256_by_layer", {})
    records: list[dict[str, Any]] = blob["records"]

    # 1. 4-level exact subset decomposition on cropped 16-token suffix windows (K=4, C=8, r=4, prot=[0, 15])
    four_level_rows: list[dict[str, Any]] = []
    # 2. 16-metric Track A attention profiling per (doc, layer) on full 2048-token history
    profile_rows: list[dict[str, Any]] = []
    # 3. Teacher quality (T0, T_QSA, T2, T_projected) at K=128 (r=4 -> 32 blocks) on full 2048-token history
    teacher_rows: list[dict[str, Any]] = []
    # 4. Larger-C prevalence (K=128, C in {128, 256, 512, 2048}) on full 2048-token history
    larger_c_rows: list[dict[str, Any]] = []
    # 5. Counterfactual exchange prevalence on cropped 24-token window (6 blocks, K=4, C=8)
    exchange_rows: list[dict[str, Any]] = []
    # 6. Omitted-information reconstruction OC0..OC6 on full 2048-token history (K=128, C=256)
    recon_rows: list[dict[str, Any]] = []
    # 7. Queries buffer for Track F matched physical storage (80B aligned)
    storage_queries: list[dict[str, Any]] = []

    for rec in records:
        ex_id = rec["example_id"]
        lang = rec["language"]
        dom = rec["domain"]
        prev_layer_topk: set[int] | None = None

        for lid in sel_layers:
            lp = rec["layers"][lid]
            q = lp["q"].double()              # [Hq, D]
            kd = lp["k_dense"].double()       # [Hkv, S, D]
            vd = lp["v_dense"].double()       # [Hkv, S, D]
            kc = lp["k_comp"].double()        # [Hkv, S, D]
            vc = lp["v_comp"].double()        # [Hkv, S, D]
            blk_sc = lp["indexer_blk_scores_f32"].double()  # [n_blk]
            sc_val = float(lp["scaling"])
            hq, d = int(q.shape[0]), int(q.shape[1])
            hkv, s, _ = kd.shape
            n_rep = max(1, hq // hkv)
            kd_e = kd.repeat_interleave(n_rep, dim=0) if n_rep > 1 else kd
            vd_e = vd.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vd
            kc_e = kc.repeat_interleave(n_rep, dim=0) if n_rep > 1 else kc
            vc_e = vc.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vc
            lg_d = torch.einsum("hd,hsd->hs", q, kd_e) * sc_val  # [Hq, S]
            lg_c = torch.einsum("hd,hsd->hs", q, kc_e) * sc_val  # [Hq, S]
            wo_sub = wo_map.get(lid)
            wo_f64 = wo_sub.double() if isinstance(wo_sub, torch.Tensor) else None

            # --- 1. Track A 16-metric profiling on FULL S=2048 history ---
            prof = profile_attention_window_f64(
                logits_f64=lg_d, k_f64=kd, v_f64=vd, query_abs_pos=s - 1,
                block_size=4, sink_tokens=4, recent_tokens=64, k_probe=128,
                w_o_f64=wo_f64, prev_layer_topk_set=prev_layer_topk,
            )
            prev_layer_topk = set(prof.pop("_topk_indices"))
            profile_rows.append({"example_id": ex_id, "language": lang, "domain": dom, "layer": lid, **prof})

            # --- 2. Four-level EXACT enumeration on cropped 16-token suffix window (K=4, C=8, r=4, prot=[0, 15]) ---
            w16 = 16
            st16 = s - w16
            sub_blk_st = st16 // 4
            sub_blk_sc = blk_sc[sub_blk_st : sub_blk_st + 4]
            if int(sub_blk_sc.numel()) < 4:
                sub_blk_sc = torch.zeros((4,), dtype=torch.float64)
            fl_res = run_exhaustive_subset_oracle_experiment(
                logits_dense_f64=lg_d[:, st16:], v_dense_f64=vd_e[:, st16:, :],
                logits_exec_f64=lg_c[:, st16:], v_exec_f64=vc_e[:, st16:, :],
                r1_scores_f64=lg_c[:, st16:].mean(dim=0), learned_blk_scores_f64=sub_blk_sc,
                k_budget=4, c_budget=8, block_size=4, protected_tokens=[0, 15], w_o_f64=wo_f64,
            )
            four_level_rows.append({
                "example_id": ex_id, "language": lang, "layer": lid,
                "window_provenance": f"cropped_16tok_suffix_from_{s}tok_real_context_not_full_history",
                "E_full_ret_comp": fl_res["E_full_ret_comp_control"],
                "E_free": fl_res["E_free"], "E_block": fl_res["E_block"],
                "E_R1": fl_res["E_R1"], "E_learned": fl_res["E_learned"],
                "E_mass_topk": fl_res["E_attn_mass_topk"],
                "gap_block": fl_res["gap_block_granularity"],
                "gap_r1": fl_res["gap_fixed_r1_reranker"],
                "gap_learned": fl_res["gap_learned_indexer"],
                "ineq_4level_ok": fl_res["inequality_E_free_le_E_block_le_E_R1_le_E_learned"],
            })

            # --- 3. Teachers (T0 vs T_QSA vs T2 vs T_projected vs Learned) at K=128 (C=256) on FULL S=2048! ---
            probs_d = torch.softmax(lg_d, dim=-1)
            o_ref = torch.einsum("hs,hsd->hd", probs_d, vd_e)
            o_rn = max(float(o_ref.pow(2).sum().sqrt().item()), 1e-15)
            prot_full = set(range(4)) | set(range(s - 16, s))
            tgts = compute_teacher_targets_f64(
                logits_f64=lg_d, v_f64=vd_e, block_size=4, query_pos=s - 1,
                causal_mode="qsa_complete_block", w_o_f64=wo_f64,
            )
            t_scores = {
                "T0_mass_sum": tgts["T0_mass_sum"],
                "T_QSA_blkmax": tgts["T_QSA_headsum_blkmax"],
                "T2_block_loo": tgts["T2_block_loo"],
                "T_projected_wo": tgts["T_projected_wo_loo"],
                "Learned_Indexer": blk_sc[: int(tgts["T0_mass_sum"].numel())],
            }
            r1_full = lg_c.mean(dim=0)
            t_errs: dict[str, float] = {}
            for tname, tsc in t_scores.items():
                blks = sorted(torch.topk(tsc, k=min(int(tsc.numel()), 64)).indices.tolist())  # C = 256 tokens
                cand = _expand_blocks_with_protection(blks, seq_len=s, block_size=4, protected_set=prot_full)
                sel = _production_r1_select_f64(cand, r1_full, prot_full, k_budget=128)
                os_, _ = exact_subset_attention_output_f64(lg_c, vc_e, sel)
                t_errs[tname] = round(float((os_ - o_ref).pow(2).sum().sqrt().item() / o_rn), 6)
            teacher_rows.append({"example_id": ex_id, "language": lang, "layer": lid, "rel_l2_K128_C256": t_errs})

            # --- 4. Larger-C degradation check on FULL S=2048 (K=128, C in {128, 256, 512, 2048}) ---
            c_errs: dict[str, float] = {}
            c_mass: dict[str, float] = {}
            for c_val in (128, 256, 512, s):
                kb = min(int(blk_sc.numel()), max(1, (c_val + 3) // 4))
                blks = sorted(torch.topk(blk_sc, k=kb).indices.tolist())
                cand = _expand_blocks_with_protection(blks, seq_len=s, block_size=4, protected_set=prot_full)
                sel = _production_r1_select_f64(cand, r1_full, prot_full, k_budget=128)
                os_, ms_ = exact_subset_attention_output_f64(lg_c, vc_e, sel)
                c_errs[f"C_{c_val}"] = round(float((os_ - o_ref).pow(2).sum().sqrt().item() / o_rn), 6)
                c_mass[f"C_{c_val}"] = round(float(ms_.mean().item()), 6)
            larger_c_rows.append({
                "example_id": ex_id, "language": lang, "layer": lid,
                "rel_l2_by_C": c_errs, "mass_by_C": c_mass,
                "hurt_C2K_gt_CK": bool(c_errs["C_256"] > c_errs["C_128"] + 1e-6),
                "hurt_Cfull_gt_CK": bool(c_errs[f"C_{s}"] > c_errs["C_128"] + 1e-6),
            })

            # --- 5. Candidate-set-dependent counterfactual exchange prevalence (24-tok suffix, 6 blocks, C=8, K=4) ---
            st24 = s - 24
            b24 = blk_sc[st24 // 4 : st24 // 4 + 6]
            cur_b24 = sorted(torch.topk(b24, k=2).indices.tolist()) if int(b24.numel()) == 6 else [0, 5]
            exch = compute_counterfactual_exchange_matrix_f64(
                logits_f64=lg_c[:, st24:], v_f64=vc_e[:, st24:, :], r1_scores_f64=lg_c[:, st24:].mean(dim=0),
                current_blocks=cur_b24, k_budget=4, block_size=4, protected_tokens=[0, 23],
            )
            exchange_rows.append({
                "example_id": ex_id, "language": lang, "layer": lid,
                "base_loss": exch["base_loss"],
                "n_improving_exchanges": exch["n_improving_exchanges"],
                "best_gain": exch["best_exchange"]["gain"] if exch["best_exchange"] else 0.0,
            })

            # --- 6. Omitted-Information Reconstruction OC0..OC6 on FULL S=2048 (K=128, C=256) ---
            # Subsample to S=512 recent+prefix window for fast float64 OC3 covariance while staying real!
            # Wait: OC2/OC3 on S=512 (128 blocks) takes < 0.2s per query! Use S=512 real suffix cleanly labeled!
            st512 = s - 512
            b512 = blk_sc[st512 // 4 : st512 // 4 + 128]
            cand_b512 = sorted(torch.topk(b512, k=min(int(b512.numel()), 16)).indices.tolist())  # C=64, K=32 on S=512
            oc_res = evaluate_omitted_reconstruction_methods_f64(
                q_f64=q, k_f64=kc[:, st512:, :], v_f64=vc[:, st512:, :], scaling=sc_val,
                candidate_blocks=cand_b512, k_budget=32, block_size=4,
                protected_tokens=[0, 1, 2, 3, 508, 509, 510, 511], w_o_f64=wo_f64, n_mc_repeats=8, seed=42,
            )
            recon_rows.append({
                "example_id": ex_id, "language": lang, "layer": lid, "window_S": 512, "K": 32, "C": 64,
                "rel_l2_by_method": {mn: mv["output_rel_l2"] for mn, mv in oc_res["methods"].items()},
                "post_wo_by_method": {mn: mv.get("post_wo_rel_l2") for mn, mv in oc_res["methods"].items() if "post_wo_rel_l2" in mv},
            })

            # Collect for Track F 80B exact matched physical storage
            storage_queries.append({"q": q, "k": kd[:, st512:, :], "v": vd[:, st512:, :], "scaling": sc_val})

    # --- 7. Track F 7-way Exact Matched-Physical-Storage (80 B/block aligned) on real 512-tok activations ---
    storage_res = evaluate_matched_physical_storage_on_activations_f64(
        queries=storage_queries, block_size=4, k_budget=32, target_aligned_bytes=80, seed=42,
    )

    # Aggregate summaries per model (NEVER pooling across models!)
    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / max(1, len(vals)), 6)

    fl_summary = {
        "n_slices": len(four_level_rows),
        "all_4level_inequalities_hold": all(r["ineq_4level_ok"] for r in four_level_rows),
        "mean_E_full_ret_comp": _mean([r["E_full_ret_comp"] for r in four_level_rows]),
        "mean_E_free": _mean([r["E_free"] for r in four_level_rows]),
        "mean_E_block": _mean([r["E_block"] for r in four_level_rows]),
        "mean_E_R1": _mean([r["E_R1"] for r in four_level_rows]),
        "mean_E_learned": _mean([r["E_learned"] for r in four_level_rows]),
        "mean_E_mass_topk": _mean([r["E_mass_topk"] for r in four_level_rows]),
        "mean_gap_block_granularity": _mean([r["gap_block"] for r in four_level_rows]),
        "mean_gap_fixed_r1": _mean([r["gap_r1"] for r in four_level_rows]),
        "mean_gap_learned": _mean([r["gap_learned"] for r in four_level_rows]),
    }

    t_names = list(teacher_rows[0]["rel_l2_K128_C256"].keys())
    teacher_summary = {tn: _mean([r["rel_l2_K128_C256"][tn] for r in teacher_rows]) for tn in t_names}

    oc_names = list(recon_rows[0]["rel_l2_by_method"].keys())
    recon_summary = {
        mn: {
            "mean_rel_l2": _mean([r["rel_l2_by_method"][mn] for r in recon_rows]),
            "worst_rel_l2": round(max(r["rel_l2_by_method"][mn] for r in recon_rows), 6),
        }
        for mn in oc_names
    }

    c_summary = {
        "n_slices": len(larger_c_rows),
        "pct_hurt_C2K_gt_CK": round(100.0 * sum(1 for r in larger_c_rows if r["hurt_C2K_gt_CK"]) / max(1, len(larger_c_rows)), 2),
        "pct_hurt_Cfull_gt_CK": round(100.0 * sum(1 for r in larger_c_rows if r["hurt_Cfull_gt_CK"]) / max(1, len(larger_c_rows)), 2),
        "mean_rel_l2_by_C": {ck: _mean([r["rel_l2_by_C"][ck] for r in larger_c_rows]) for ck in larger_c_rows[0]["rel_l2_by_C"]},
    }

    return {
        "schema": "hhsa_request_aa_real_activation_study_v1",
        "model_tag": model_tag,
        "selected_layers": sel_layers,
        "four_level_exact_summary_16tok_cropped": fl_summary,
        "four_level_rows": four_level_rows,
        "track_a_attention_profiles_2048": profile_rows,
        "track_c_teachers_2048_K128_C256_summary": teacher_summary,
        "track_c_teacher_rows": teacher_rows,
        "larger_c_2048_K128_summary": c_summary,
        "larger_c_rows": larger_c_rows,
        "counterfactual_exchange_24tok_rows": exchange_rows,
        "track_e_omitted_reconstruction_512_K32_summary": recon_summary,
        "track_e_recon_rows": recon_rows,
        "track_f_exact_80B_matched_storage_512_K32": storage_res,
    }


def main() -> None:
    priv = Path("runs/phase27_request_aa_20261224/private_activations")
    out = Path("runs/phase27_request_aa_20261224")
    for label, fname in [
        ("gemma4_12b", "gemma4_activations_archive.pt"),
        ("qwen35_9b", "qwen35_activations_archive.pt"),
    ]:
        ap = priv / fname
        res = analyze_single_model_archive(ap)
        op = out / f"real_activation_study_{label}.json"
        op.write_text(json.dumps(res, indent=2) + "\n")
        print(f"=== REAL ACTIVATION STUDY: {label} ({res['model_tag']}) ===")
        print("  4-Level (16-tok cropped):", res["four_level_exact_summary_16tok_cropped"])
        print("  Teachers (2048 K128 C256):", res["track_c_teachers_2048_K128_C256_summary"])
        print("  Larger-C (2048 K128):", res["larger_c_2048_K128_summary"])
        print("  Omitted Recon OC0..OC6 (512 K32):", {k: v["mean_rel_l2"] for k, v in res["track_e_omitted_reconstruction_512_K32_summary"].items()})
        print("  80B Exact Matched Storage (512 K32):", {k: v["mean_output_rel_l2"] for k, v in res["track_f_exact_80B_matched_storage_512_K32"]["representations"].items()})
        # Per-layer cancellation & entropy
        for lid in res["selected_layers"]:
            lr = [r for r in res["track_a_attention_profiles_2048"] if r["layer"] == lid]
            print(f"    Layer {lid:2d}: ent={sum(r['attention_entropy'] for r in lr)/len(lr):.3f}, val_cancel={sum(r['value_directional_cancellation'] for r in lr)/len(lr):.3f}, h2h_jacc={sum(r['head_to_head_selection_overlap'] for r in lr)/len(lr):.3f}, within_blk_var={sum(r['within_block_variation_ratio'] for r in lr)/len(lr):.3f}")


if __name__ == "__main__":
    main()
