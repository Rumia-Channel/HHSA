"""Request AC Phase AC1 — CPU Private Real-Activation Replay & Audit (ZERO training on dev/eval archives!).

Executes strictly READ-ONLY evaluation/analysis over the 4 preserved private local archives:
  1. P0-2.5 Production Pooling Order Audit: `mean(project_k(h))` (Production) vs `project_k(mean(h))` (Request AB)
     using REAL Stage-4 Gemma 4 (`3648b13b`) and Qwen3.5 (`69074fb9`) checkpoints on real hidden states!
  2. Deliverable E (§4.2): Exact Continuous Local Compensation Oracle (`g*` pre-W_O & post-W_O, per-head fractions
     preferring g=0, g=1, intermediate) on BOTH Gemma 4 12B and Qwen3.5-9B real activations!
  3. Deliverable F (§4.1, §4.4): Leave-One-Document-Out (LODO) evaluation of ALL 9 Compensation Controls (`CG0..CG8`)
     checking whether learned/entropy gates outperform simple global (`CG2`) or per-layer (`CG3`) scalars!
  4. Deliverable H (Track C §5): Actual bit-packed `uint8` INT4 storage + reversible subtraction instability (`rem_cnt=1..16`)
     + Equal-Traffic Pareto comparing smaller-K + OC2 vs larger-K OC0 at MATCHED physical bytes read!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from hhsa.core.indexer_curriculum import UniversalBlockIndexer
from hhsa.theory.causal_training_factorial import audit_pooling_order_discrepancy
from hhsa.theory.downstream_compensation_lab import (
    ActualPackedInt4SummaryStore,
    compute_exact_local_interpolation_oracle_f64,
    evaluate_cg0_to_cg8_controls_lodo_f64,
    extract_deployable_gate_features_f64,
    measure_reversible_subtraction_instability_f64,
)
from hhsa.theory.exact_subset_oracle_lab import (
    _expand_blocks_with_protection,
    _production_r1_select_f64,
)
from hhsa.theory.summary_only_oc2 import (
    AccessCountedRawKVBuffer,
    SummaryOnlyHierarchyStore,
    compute_full_physical_memory_accounting,
    summary_only_multires_attention_f64,
)


from hhsa.core.checkpoint_provenance import load_fail_closed_indexer_checkpoint


def _load_indexer_raw(ckpt_path: Path) -> UniversalBlockIndexer:
    idx, _ = load_fail_closed_indexer_checkpoint(ckpt_path, device=torch.device("cpu"))
    return idx.eval()


def _audit_pooling_on_hidden_archive(hidden_path: Path, ckpt_path: Path) -> dict[str, Any]:
    blob = torch.load(hidden_path, map_location="cpu", weights_only=False)
    idx = _load_indexer_raw(ckpt_path)
    sel_layers = [int(x) for x in blob["selected_layers"]]
    rows = []
    for sample_name, lmap in blob["eval_samples"].items():
        for lid in sel_layers:
            fd = lmap[lid]
            h_in = fd["h_in"].float()
            q_pos = fd["q_pos"].long()
            res = audit_pooling_order_discrepancy(idx, lid, h_in, q_pos, block_size=4, k_top=32)
            rows.append({"sample": sample_name, "layer": lid, **res})
    m = lambda k: round(sum(r[k] for r in rows) / max(1, len(rows)), 6)
    return {
        "model_tag": blob["model_tag"],
        "normalization_config": idx.normalization_config(),
        "n_slices": len(rows),
        "mean_max_abs_score_diff": m("max_abs_score_diff"),
        "mean_abs_score_diff": m("mean_abs_score_diff"),
        "mean_cosine_similarity": m("score_cosine_similarity"),
        "mean_top32_overlap": m("mean_topk_overlap"),
        "any_exact_match": any(r["exact_match"] for r in rows),
        "rows": rows,
    }


def _analyze_compensation_and_multires(label: str, archive_path: Path, total_layers: int) -> dict[str, Any]:
    blob = torch.load(archive_path, map_location="cpu", weights_only=False)
    sel_layers = [int(x) for x in blob["selected_layers"]]
    wo_map = blob.get("w_o_rows256_by_layer", {})
    records = blob["records"]

    oracle_rows_l4, oracle_rows_l16 = [], []
    cg_slice_recs_l16 = []
    sub_instab_rows = []
    equal_traffic_rows = []

    for rec in records:
        doc_id = str(rec["example_id"])
        for lid in sel_layers:
            lp = rec["layers"][lid]
            q = lp["q"].double()
            kd, vd = lp["k_dense"].double(), lp["v_dense"].double()
            kc, vc = lp["k_comp"].double(), lp["v_comp"].double()
            blk_sc = lp["indexer_blk_scores_f32"].double()
            sc_val = float(lp["scaling"])
            hq, hkv, s, d = int(q.shape[0]), int(kd.shape[0]), int(kd.shape[1]), int(kd.shape[2])
            n_rep = max(1, hq // hkv)
            kd_e = kd.repeat_interleave(n_rep, dim=0) if n_rep > 1 else kd
            vd_e = vd.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vd
            kc_e = kc.repeat_interleave(n_rep, dim=0) if n_rep > 1 else kc
            vc_e = vc.repeat_interleave(n_rep, dim=0) if n_rep > 1 else vc
            lg_d = torch.einsum("hd,hsd->hs", q, kd_e) * sc_val
            lg_c = torch.einsum("hd,hsd->hs", q, kc_e) * sc_val
            o_dense = torch.einsum("hs,hsd->hd", torch.softmax(lg_d, dim=-1), vd_e)
            wo_sub = wo_map.get(lid)
            wo_f64 = wo_sub.double() if isinstance(wo_sub, torch.Tensor) else None

            prot = set(range(4)) | set(range(s - 16, s))
            r1 = lg_c.mean(dim=0)
            n_blk_all = (s + 3) // 4

            def _select_k(k_bud: int) -> tuple[list[int], torch.Tensor, torch.Tensor]:
                cb = min(n_blk_all, max(1, (2 * k_bud + 3) // 4))
                blks = sorted(torch.topk(blk_sc[:n_blk_all], k=cb).indices.tolist())
                cand = _expand_blocks_with_protection(blks, seq_len=s, block_size=4, protected_set=prot)
                sel = _production_r1_select_f64(cand, r1, prot, k_budget=k_bud)
                t_sel = torch.tensor(sel, dtype=torch.long)
                lg_s = lg_c[:, t_sel]
                o_s = torch.einsum("hk,hkd->hd", torch.softmax(lg_s, dim=-1), vc_e[:, t_sel, :])
                return sel, lg_s, o_s

            sel128, lg_s128, o_s128 = _select_k(128)
            guard = AccessCountedRawKVBuffer(kc, vc)
            ks128, vs128 = guard.extract_selected_only(sel128, poison_omitted=True)
            assert guard.omitted_read_attempts == 0

            store_i8 = SummaryOnlyHierarchyStore.from_prefill_kv(kc, vc, levels=(4, 16, 64), summary_precision="int8")
            oc2_l4 = summary_only_multires_attention_f64(
                q_f64=q, scaling=sc_val, selected_k_f64=ks128, selected_v_f64=vs128,
                selected_positions=sel128, store=store_i8, legal_len=s, default_omitted_level=4,
            )
            oc2_l16 = summary_only_multires_attention_f64(
                q_f64=q, scaling=sc_val, selected_k_f64=ks128, selected_v_f64=vs128,
                selected_positions=sel128, store=store_i8, legal_len=s, default_omitted_level=16,
            )

            or4 = compute_exact_local_interpolation_oracle_f64(o_dense_f64=o_dense, o_s_f64=o_s128, o_c_f64=oc2_l4["o_hat"], w_o_f64=wo_f64)
            or16 = compute_exact_local_interpolation_oracle_f64(o_dense_f64=o_dense, o_s_f64=o_s128, o_c_f64=oc2_l16["o_hat"], w_o_f64=wo_f64)
            oracle_rows_l4.append({"doc_id": doc_id, "layer": lid, **or4})
            oracle_rows_l16.append({"doc_id": doc_id, "layer": lid, **or16})

            feats = extract_deployable_gate_features_f64(
                q_f64=q, selected_logits_f64=lg_s128, indexer_blk_scores_f64=blk_sc[:n_blk_all],
                layer_depth_norm=float(lid) / float(total_layers), est_alpha_hat=oc2_l16["alpha_hat"],
                summary_quant_bits=8,
            )
            cg_slice_recs_l16.append({
                "doc_id": doc_id, "layer": lid, "o_dense": o_dense, "o_s": o_s128,
                "o_c": oc2_l16["o_hat"], "w_o": wo_f64, "features": feats,
            })

            # Track C: Equal-traffic Pareto!
            # K=128 BF16 + 128 L16_int8 entries (= ~64 BF16 token-equivalents) == ~192 BF16 tokens traffic!
            # Compare against K=192 OC0 AND K=256 OC0 (even MORE traffic!)
            _, _, o_s192 = _select_k(192)
            _, _, o_s256 = _select_k(256)
            dn = max(float(o_dense.pow(2).sum().sqrt().item()), 1e-15)
            def _e(x):
                r = float((x - o_dense).pow(2).sum().sqrt().item() / dn)
                pw = None
                if wo_f64 is not None:
                    xp, rp = x.reshape(-1) @ wo_f64.T, o_dense.reshape(-1) @ wo_f64.T
                    pw = float((xp - rp).pow(2).sum().sqrt().item() / max(float(rp.pow(2).sum().sqrt().item()), 1e-15))
                return r, pw
            e128_0, w128_0 = _e(o_s128)
            e128_16, w128_16 = _e(oc2_l16["o_hat"])
            e192_0, w192_0 = _e(o_s192)
            e256_0, w256_0 = _e(o_s256)
            equal_traffic_rows.append({
                "K128_OC0": e128_0, "K128_OC0_wo": w128_0 or 0.0,
                "K128_plus_L16_int8_192eq": e128_16, "K128_plus_L16_wo": w128_16 or 0.0,
                "K192_OC0_matched_traffic": e192_0, "K192_OC0_wo": w192_0 or 0.0,
                "K256_OC0_higher_traffic": e256_0, "K256_OC0_wo": w256_0 or 0.0,
            })

            if doc_id == records[0]["example_id"] and lid == sel_layers[1]:
                sub_instab_rows.append(measure_reversible_subtraction_instability_f64(kc, vc, block_size=16))

    cg_lodo = evaluate_cg0_to_cg8_controls_lodo_f64(cg_slice_recs_l16)

    m = lambda xs: round(sum(xs) / max(1, len(xs)), 6)
    def _or_sum(rows: list[dict[str, Any]]) -> dict[str, Any]:
        by_layer = {}
        for lid in sel_layers:
            sub = [r for r in rows if r["layer"] == lid]
            by_layer[str(lid)] = {
                "mean_g_star_layer": m([r["g_star_layer"] for r in sub]),
                "mean_g_star_wo": m([r["post_wo"]["g_star_wo"] for r in sub if "post_wo" in r]),
                "head_frac_g0": m([r["head_frac_prefer_g0"] for r in sub]),
                "head_frac_g1": m([r["head_frac_prefer_g1"] for r in sub]),
                "head_frac_mid": m([r["head_frac_prefer_intermediate"] for r in sub]),
            }
        return {
            "mean_g_star_layer": m([r["g_star_layer"] for r in rows]),
            "mean_g_star_wo": m([r["post_wo"]["g_star_wo"] for r in rows if "post_wo" in r]),
            "mean_head_frac_g0": m([r["head_frac_prefer_g0"] for r in rows]),
            "mean_head_frac_g1": m([r["head_frac_prefer_g1"] for r in rows]),
            "mean_head_frac_mid": m([r["head_frac_prefer_intermediate"] for r in rows]),
            "mean_rel_l2_g0": m([r["rel_l2_g0_OC0"] for r in rows]),
            "mean_rel_l2_g1": m([r["rel_l2_g1_OC2"] for r in rows]),
            "mean_rel_l2_g_star_layer": m([r["rel_l2_g_star_layer"] for r in rows]),
            "mean_rel_l2_g_star_per_head": m([r["rel_l2_g_star_per_head"] for r in rows]),
            "mean_wo_g0": m([r["post_wo"]["rel_l2_g0"] for r in rows if "post_wo" in r]),
            "mean_wo_g1": m([r["post_wo"]["rel_l2_g1"] for r in rows if "post_wo" in r]),
            "mean_wo_g_star_wo": m([r["post_wo"]["rel_l2_g_star_wo"] for r in rows if "post_wo" in r]),
            "by_layer": by_layer,
        }

    eq_sum = {k: m([r[k] for r in equal_traffic_rows]) for k in equal_traffic_rows[0]}
    return {
        "model_tag": blob["model_tag"],
        "deliverable_e_oracle_L4_int8": _or_sum(oracle_rows_l4),
        "deliverable_e_oracle_L16_int8": _or_sum(oracle_rows_l16),
        "deliverable_f_cg0_to_cg8_lodo_L16_int8": cg_lodo,
        "deliverable_h_equal_traffic_pareto": eq_sum,
        "deliverable_h_packed_int4_subtraction_instability": sub_instab_rows[0] if sub_instab_rows else {},
    }


def main() -> None:
    out_dir = Path("runs/phase29_request_ac_20261224")
    out_dir.mkdir(parents=True, exist_ok=True)
    aa_priv = Path("runs/phase27_request_aa_20261224/private_activations")
    ab_priv = Path("runs/phase28_request_ab_20261224/private_activations_ab")

    pool_g4 = _audit_pooling_on_hidden_archive(
        ab_priv / "gemma4_hidden_train_eval_archive.pt",
        Path("runs/phase24_request_x_20261223/h100_phase_e/phase_e_gemma4_long_curriculum_indexer.pt"),
    )
    pool_q35 = _audit_pooling_on_hidden_archive(
        ab_priv / "qwen35_hidden_eval_archive.pt",
        Path("runs/phase23_request_w_20261223/h100_phase_d/phase_d_qwen35_9b_indexer_N2a_T2_r4.pt"),
    )
    g4_comp = _analyze_compensation_and_multires("gemma4_12b", aa_priv / "gemma4_activations_archive.pt", total_layers=48)
    q35_comp = _analyze_compensation_and_multires("qwen35_9b", aa_priv / "qwen35_activations_archive.pt", total_layers=32)

    out = {
        "schema": "hhsa_request_ac_cpu_phase_ac1_v1",
        "p0_2_5_pooling_order_audit": {"gemma4_12b": pool_g4, "qwen35_9b": pool_q35},
        "gemma4_12b": g4_comp,
        "qwen35_9b": q35_comp,
    }
    op = out_dir / "request_ac_cpu_phase_ac1_study.json"
    op.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {op}")

    print("\n=== P0-2.5 POOLING ORDER AUDIT: mean(project_k(h)) [PROD] vs project_k(mean(h)) [AB] ===")
    for k, v in out["p0_2_5_pooling_order_audit"].items():
        print(f"  {k} ({v['normalization_config']}): max_diff={v['mean_max_abs_score_diff']}, cos={v['mean_cosine_similarity']}, top32_ov={v['mean_top32_overlap']}, exact={v['any_exact_match']}")

    for lbl in ("gemma4_12b", "qwen35_9b"):
        r = out[lbl]
        print(f"\n=== {lbl.upper()} ===")
        print("  Oracle L16_int8:", {k: r["deliverable_e_oracle_L16_int8"][k] for k in ("mean_g_star_layer", "mean_g_star_wo", "mean_head_frac_g0", "mean_head_frac_g1", "mean_head_frac_mid", "mean_rel_l2_g0", "mean_rel_l2_g1", "mean_rel_l2_g_star_layer", "mean_wo_g0", "mean_wo_g1", "mean_wo_g_star_wo")})
        print("  By-layer g*_wo:", {lk: lv["mean_g_star_wo"] for lk, lv in r["deliverable_e_oracle_L16_int8"]["by_layer"].items()})
        print("  CG0..CG8 LODO (pre_wo | post_wo | skip):")
        for cn, cv in r["deliverable_f_cg0_to_cg8_lodo_L16_int8"]["controls"].items():
            print(f"    {cn:42s}: pre={cv['mean_pre_wo_rel_l2']:.4f} | wo={cv['mean_post_wo_rel_l2']:.4f} | skip={cv['pre_oc2_skip_rate']:.2f}")
        print("  Equal-Traffic Pareto:", r["deliverable_h_equal_traffic_pareto"])
        print("  Packed INT4 Sub Instability (rem_1 vs rem_16):", {k: r["deliverable_h_packed_int4_subtraction_instability"]["by_rem_cnt"][k] for k in ("rem_1_of_16", "rem_4_of_16", "rem_8_of_16", "rem_16_of_16")})


if __name__ == "__main__":
    main()
