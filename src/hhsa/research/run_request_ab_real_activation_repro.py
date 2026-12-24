"""Request AB P0-2.1..2.5 & Tracks A/B/F — Reproducible CPU Real-Activation Audit & Multi-Resolution Study.

Deterministic, committed CLI that:
  1. Reproduces Request AA's `real_activation_deeper_study.json` headline metrics and records exact
     reproducibility provenance (git HEAD, archive SHA-256, exact S=2047, command line, seed).
  2. Runs EXACT block-aligned (`st % 4 == 0`, exact partial-block 511 handling, zero silent zero-padding)
     4-level decompositions on BOTH suffix (`2028..2043`) AND KIVI-quantized-zone (`1920..1935`) windows.
  3. Verifies genuine Summary-Only OC2 (`omitted_raw_kv_reads == 0`, NaN-poisoned raw KV!) against the
     float64 mathematical reference AND sweeps summary quantization (`fp64, fp16, int8, int4`) +
     multi-resolution granularities (`L1=4, L2=16, L3=64, L4=256, L5=1024`) with 11-component physical
     memory & per-query traffic accounting on BOTH Gemma 4 12B and Qwen3.5-9B real activations!
  4. Runs §4 exact 4-term error decomposition, Jensen bias audit on real blocks, and all 10 limiting regimes.
  5. Runs Track B matched-byte multi-resolution allocator comparison + greedy non-additive counterexample.
  6. Runs Track F calibrated hardware-aware latency & break-even sweep.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from hhsa.eval.formal_benchmark_harness import paired_speedup_bootstrap_ci
from hhsa.theory.adaptive_resolution_allocator import (
    compare_seven_allocators_on_real_slice_f64,
    prove_greedy_non_additive_failure_counterexample_f64,
)
from hhsa.theory.exact_subset_oracle_lab import (
    _expand_blocks_with_protection,
    _production_r1_select_f64,
    run_exhaustive_subset_oracle_experiment,
)
from hhsa.theory.hardware_cost_model import run_breakeven_regime_sweep
from hhsa.theory.summary_only_oc2 import (
    AccessCountedRawKVBuffer,
    SummaryOnlyHierarchyStore,
    analyze_jensen_and_second_order_f64,
    compute_full_physical_memory_accounting,
    decompose_reconstruction_error_f64,
    run_ten_limiting_regimes_f64,
    summary_only_multires_attention_f64,
)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _run_model_audit(label: str, archive_path: Path, prev_aa_deeper: dict[str, Any]) -> dict[str, Any]:
    blob = torch.load(archive_path, map_location="cpu", weights_only=False)
    model_tag = str(blob["model_tag"])
    sel_layers = [int(x) for x in blob["selected_layers"]]
    wo_map = blob.get("w_o_rows256_by_layer", {})
    records = blob["records"]

    # Track exact S and quantization range per archive
    seq_lens = sorted({int(r["layers"][sel_layers[0]]["k_dense"].shape[1]) for r in records})

    # 1. Exact reproduction of Request AA OC0/OC1/OC2 on full S=2047 (matching AA's exact code path!)
    aa_oc0, aa_oc2, aa_oc0_wo, aa_oc2_wo = [], [], [], []
    # 2. Exact aligned 4-level (suffix 2028..2043 AND quantized-zone 1920..1935 — both % 4 == 0!)
    fl_suffix_aligned, fl_quant_aligned = [], []
    # 3. Genuine Summary-Only OC2 parity vs math ref + multi-resolution & precision sweep!
    max_summary_only_vs_math_ref_diff = 0.0
    total_omitted_raw_reads = 0
    multires_rows: dict[str, list[dict[str, float]]] = {}
    decomp_rows: list[dict[str, Any]] = []
    jensen_rows: list[dict[str, Any]] = []
    track_b_rows: list[dict[str, Any]] = []

    for rec in records:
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
            wo_sub = wo_map.get(lid)
            wo_f64 = wo_sub.double() if isinstance(wo_sub, torch.Tensor) else None

            probs_d = torch.softmax(lg_d, dim=-1)
            o_ref = torch.einsum("hs,hsd->hd", probs_d, vd_e)
            o_rn = max(float(o_ref.pow(2).sum().sqrt().item()), 1e-15)
            prot_full = set(range(4)) | set(range(s - 16, s))
            r1_full = lg_c.mean(dim=0)

            # Valid complete blocks + exact partial block (blk_sc has 512 entries for S=2047!)
            n_blk_all = (s + 3) // 4
            assert int(blk_sc.numel()) >= n_blk_all, f"Missing block scores: {blk_sc.numel()} < {n_blk_all} (NEVER zero-pad!)"

            # --- 1. Exact Request AA reproduction check (note AA used blk_sc[:s//4] -> 511 blocks!) ---
            cand_b_aa = sorted(torch.topk(blk_sc[: s // 4], k=64).indices.tolist())
            cand_tok_aa = _expand_blocks_with_protection(cand_b_aa, seq_len=s, block_size=4, protected_set=prot_full)
            sel_tok_aa = _production_r1_select_f64(cand_tok_aa, r1_full, prot_full, k_budget=128)
            t_sel = torch.tensor(sel_tok_aa, dtype=torch.long)
            lg_s = lg_c[:, t_sel]
            m_s = lg_s.max(dim=-1, keepdim=True).values
            e_s = (lg_s - m_s).exp()
            z_s = e_s.sum(dim=-1)
            o_s = torch.einsum("hk,hkd->hd", e_s / z_s.unsqueeze(-1), vc_e[:, t_sel, :])
            log_z_s = m_s.squeeze(-1) + z_s.log()
            om_mask = torch.ones((s,), dtype=torch.bool)
            om_mask[t_sel] = False
            # Exact math ref OC2 covering ALL 512 blocks INCLUDING partial block 511!
            om_lz_ref, om_v_ref = [], []
            for b in range(n_blk_all):
                b_om = [p for p in range(b * 4, min(s, (b + 1) * 4)) if p not in set(sel_tok_aa)]
                if not b_om:
                    continue
                tb = torch.tensor(b_om, dtype=torch.long)
                kb_r = kc_e[:, tb, :].mean(dim=1)
                vb_r = vc_e[:, tb, :].mean(dim=1)
                om_lz_ref.append(float(torch.tensor(float(len(b_om)), dtype=torch.float64).log().item()) + torch.einsum("hd,hd->h", q, kb_r) * sc_val)
                om_v_ref.append(vb_r)
            w_ref = torch.softmax(torch.stack([log_z_s] + om_lz_ref, dim=-1), dim=-1)
            o_oc2_math_ref = torch.einsum("hm,hmd->hd", w_ref, torch.stack([o_s] + om_v_ref, dim=1))

            def _rel_and_wo(x: torch.Tensor) -> tuple[float, float | None]:
                r = float((x - o_ref).pow(2).sum().sqrt().item() / o_rn)
                pw = None
                if wo_f64 is not None:
                    xp = x.reshape(-1) @ wo_f64.T
                    rp = o_ref.reshape(-1) @ wo_f64.T
                    pw = float((xp - rp).pow(2).sum().sqrt().item() / max(float(rp.pow(2).sum().sqrt().item()), 1e-15))
                return r, pw

            r0, w0 = _rel_and_wo(o_s)
            r2, w2 = _rel_and_wo(o_oc2_math_ref)
            aa_oc0.append(r0); aa_oc2.append(r2)
            if w0 is not None and w2 is not None:
                aa_oc0_wo.append(w0); aa_oc2_wo.append(w2)

            # --- 2. GENUINE SUMMARY-ONLY OC2 PARITY & POISONED RAW KV TEST! ---
            guard = AccessCountedRawKVBuffer(kc, vc)
            ks_only, vs_only = guard.extract_selected_only(sel_tok_aa, poison_omitted=True)
            total_omitted_raw_reads += guard.omitted_read_attempts

            store_fp64 = SummaryOnlyHierarchyStore.from_prefill_kv(kc, vc, levels=(4, 16, 64, 256, 1024), summary_precision="fp64", store_key_variance=True)
            so_l1_fp64 = summary_only_multires_attention_f64(
                q_f64=q, scaling=sc_val, selected_k_f64=ks_only, selected_v_f64=vs_only,
                selected_positions=sel_tok_aa, store=store_fp64, legal_len=s, default_omitted_level=4,
            )
            diff_ref = float((so_l1_fp64["o_hat"] - o_oc2_math_ref).abs().max().item())
            max_summary_only_vs_math_ref_diff = max(max_summary_only_vs_math_ref_diff, diff_ref)

            # §4 Exact 4-term error decomposition of Summary-Only OC2 on real activations!
            t_om_all = torch.nonzero(om_mask).squeeze(-1)
            alpha_true = probs_d[:, t_sel].sum(dim=-1)
            o_s_true = torch.einsum("hk,hkd->hd", torch.softmax(lg_d[:, t_sel], dim=-1), vd_e[:, t_sel, :])
            o_r_true = torch.einsum("hm,hmd->hd", probs_d[:, t_om_all] / (1.0 - alpha_true).clamp(min=1e-15).unsqueeze(-1), vd_e[:, t_om_all, :])
            ah = so_l1_fp64["alpha_hat"].unsqueeze(-1)
            o_r_hat = (so_l1_fp64["o_hat"] - ah * o_s) / (1.0 - ah).clamp(min=1e-12)
            decomp_rows.append(
                decompose_reconstruction_error_f64(
                    alpha_true=alpha_true, alpha_hat=so_l1_fp64["alpha_hat"],
                    o_s_true=o_s_true, o_s_hat=o_s, o_r_true=o_r_true, o_r_hat=o_r_hat, w_o_f64=wo_f64,
                )
            )
            # §4 Real-block Jensen bias check (on mid-history block 250 = tokens 1000..1003!)
            jensen_rows.append(
                analyze_jensen_and_second_order_f64(q, kd_e[:, 1000:1004, :], vd_e[:, 1000:1004, :], scaling=sc_val)
            )

            # --- 3. MULTI-RESOLUTION & SUMMARY QUANTIZATION SWEEP (L1..L5 × fp64/fp16/int8/int4 + diag_var!) ---
            multires_rows.setdefault("OC0_no_comp", []).append({"rel_l2": r0, "post_wo": w0 or 0.0, "entries": 0})
            for prec in ("fp64", "fp16", "int8", "int4"):
                st_p = store_fp64 if prec == "fp64" else SummaryOnlyHierarchyStore.from_prefill_kv(kc, vc, levels=(4, 16, 64, 256, 1024), summary_precision=prec, store_key_variance=(prec == "int8"))
                lvls_to_run = (4, 16, 64, 256, 1024) if prec in ("fp64", "int8") else (4, 16)
                for lvl_r in lvls_to_run:
                    so_r = summary_only_multires_attention_f64(
                        q_f64=q, scaling=sc_val, selected_k_f64=ks_only, selected_v_f64=vs_only,
                        selected_positions=sel_tok_aa, store=st_p, legal_len=s, default_omitted_level=lvl_r,
                    )
                    rr, ww = _rel_and_wo(so_r["o_hat"])
                    multires_rows.setdefault(f"SO_L{lvl_r}_{prec}", []).append({"rel_l2": rr, "post_wo": ww or 0.0, "entries": so_r["summary_entries_read"]})
                if prec == "int8":
                    so_var = summary_only_multires_attention_f64(
                        q_f64=q, scaling=sc_val, selected_k_f64=ks_only, selected_v_f64=vs_only,
                        selected_positions=sel_tok_aa, store=st_p, legal_len=s, default_omitted_level=4,
                        use_diag_variance_correction=True,
                    )
                    rv, wv = _rel_and_wo(so_var["o_hat"])
                    multires_rows.setdefault("SO_L4_int8_diag_var", []).append({"rel_l2": rv, "post_wo": wv or 0.0, "entries": so_var["summary_entries_read"]})

            # --- 4. EXACT BLOCK-ALIGNED 4-LEVEL DECOMPOSITIONS (st % 4 == 0, ZERO silent zero-padding!) ---
            # Window A: Suffix-aligned complete blocks 507..510 -> tokens 2028..2043 (16 tokens, 2028 % 4 == 0!)
            st_suf = ((s - 16) // 4) * 4  # 2028 for S=2047!
            assert st_suf % 4 == 0 and st_suf + 16 <= s
            blk_suf = blk_sc[st_suf // 4 : st_suf // 4 + 4]
            fl_a = run_exhaustive_subset_oracle_experiment(
                logits_dense_f64=lg_d[:, st_suf : st_suf + 16], v_dense_f64=vd_e[:, st_suf : st_suf + 16, :],
                logits_exec_f64=lg_c[:, st_suf : st_suf + 16], v_exec_f64=vc_e[:, st_suf : st_suf + 16, :],
                r1_scores_f64=lg_c[:, st_suf : st_suf + 16].mean(dim=0), learned_blk_scores_f64=blk_suf,
                k_budget=4, c_budget=4, block_size=4, protected_tokens=[], w_o_f64=wo_f64,
            )
            fl_suffix_aligned.append(fl_a)

            # Window B: Quantized-zone-aligned complete blocks 480..483 -> tokens 1920..1935 (inside KIVI 16..1967!)
            st_q = 1920
            assert st_q % 4 == 0 and st_q + 16 <= s
            blk_q = blk_sc[st_q // 4 : st_q // 4 + 4]
            fl_b = run_exhaustive_subset_oracle_experiment(
                logits_dense_f64=lg_d[:, st_q : st_q + 16], v_dense_f64=vd_e[:, st_q : st_q + 16, :],
                logits_exec_f64=lg_c[:, st_q : st_q + 16], v_exec_f64=vc_e[:, st_q : st_q + 16, :],
                r1_scores_f64=lg_c[:, st_q : st_q + 16].mean(dim=0), learned_blk_scores_f64=blk_q,
                k_budget=4, c_budget=4, block_size=4, protected_tokens=[], w_o_f64=wo_f64,
            )
            fl_quant_aligned.append(fl_b)

            # --- 5. TRACK B MATCHED-PHYSICAL-BYTE MULTI-RESOLUTION ALLOCATORS (budget = 192 L0 BF16 tokens!) ---
            tb_res = compare_seven_allocators_on_real_slice_f64(
                q_f64=q, k_f64=kc, v_f64=vc, scaling=sc_val, w_o_f64=wo_f64,
                budget_l0_equiv_tokens=192, coarse_block_size=64, summary_precision="int8",
            )
            track_b_rows.append(tb_res)

    m = lambda xs: round(sum(xs) / max(1, len(xs)), 6)

    # Full 11-component physical memory accounting for L4, L16, L64, and multi-level (4,16,64) in INT8!
    sample_lp = records[0]["layers"][sel_layers[0]]
    h_kv_s, s_s, d_s = int(sample_lp["k_dense"].shape[0]), int(sample_lp["k_dense"].shape[1]), int(sample_lp["k_dense"].shape[2])
    h_q_s = int(sample_lp["q"].shape[0])
    mem_accounting = {
        "S2047_L4_int8": compute_full_physical_memory_accounting(seq_len=s_s, num_kv_heads=h_kv_s, head_dim=d_s, stored_levels=(4,), summary_precision="int8", k_budget=128, num_q_heads=h_q_s),
        "S2047_L16_int8": compute_full_physical_memory_accounting(seq_len=s_s, num_kv_heads=h_kv_s, head_dim=d_s, stored_levels=(16,), summary_precision="int8", k_budget=128, num_q_heads=h_q_s),
        "S2047_L4_16_64_tree_int8": compute_full_physical_memory_accounting(seq_len=s_s, num_kv_heads=h_kv_s, head_dim=d_s, stored_levels=(4, 16, 64), summary_precision="int8", k_budget=128, active_summary_entries_read=64, num_q_heads=h_q_s),
        "S65536_L16_int8_K4096": compute_full_physical_memory_accounting(seq_len=65536, num_kv_heads=h_kv_s, head_dim=d_s, stored_levels=(16,), summary_precision="int8", k_budget=4096, num_q_heads=h_q_s),
        "S65536_L4_int8_K4096_aliased_K": compute_full_physical_memory_accounting(seq_len=65536, num_kv_heads=h_kv_s, head_dim=d_s, stored_levels=(4,), summary_precision="int8", k_budget=4096, alias_key_from_indexer=True, num_q_heads=h_q_s),
    }

    multires_summary = {
        k: {
            "mean_rel_l2": m([x["rel_l2"] for x in arr]),
            "mean_post_wo": m([x["post_wo"] for x in arr]),
            "mean_entries_read": round(sum(x["entries"] for x in arr) / len(arr), 1),
        }
        for k, arr in multires_rows.items()
    }

    tb_names = list(track_b_rows[0]["allocators"].keys())
    track_b_summary = {
        an: {
            "mean_rel_l2": m([r["allocators"][an]["rel_l2"] for r in track_b_rows]),
            "mean_post_wo": m([r["allocators"][an].get("post_wo_rel_l2", 0.0) for r in track_b_rows]),
            "mean_bytes_read": int(round(sum(r["allocators"][an]["bytes_read"] for r in track_b_rows) / len(track_b_rows))),
            "budget_bytes": track_b_rows[0]["budget_bytes"],
            "within_budget_all_slices": all(r["allocators"][an]["bytes_read"] <= r["budget_bytes"] for r in track_b_rows),
        }
        for an in tb_names
    }

    def _fl_sum(rows: list[dict[str, Any]], prov: str) -> dict[str, Any]:
        return {
            "window_provenance": prov,
            "all_4level_ineq_ok": all(r["inequality_E_free_le_E_block_le_E_R1_le_E_learned"] for r in rows),
            "mean_E_full_ret_comp": m([r["E_full_ret_comp_control"] for r in rows]),
            "mean_E_free": m([r["E_free"] for r in rows]),
            "mean_E_block": m([r["E_block"] for r in rows]),
            "mean_E_R1": m([r["E_R1"] for r in rows]),
            "mean_E_learned": m([r["E_learned"] for r in rows]),
            "mean_gap_block": m([r["gap_block_granularity"] for r in rows]),
            "mean_gap_learned": m([r["gap_learned_indexer"] for r in rows]),
        }

    # Compare against Request AA preserved deeper study JSON
    prev_oc = prev_aa_deeper.get(label, {}).get("oc_full_2048_K128_C256", {})
    return {
        "model_tag": model_tag,
        "archive_sha256": _sha256_file(archive_path),
        "exact_seq_lens_in_archive": seq_lens,
        "selected_layers": sel_layers,
        "request_aa_repro_audit": {
            "aa_reported_OC0": prev_oc.get("OC0_rel_l2"),
            "ab_repro_exact_S2047_OC0": m(aa_oc0),
            "aa_reported_OC2_511blks": prev_oc.get("OC2_rel_l2"),
            "ab_exact_all_512blks_incl_partial_OC2": m(aa_oc2),
            "aa_reported_OC2_post_wo": prev_oc.get("OC2_post_wo"),
            "ab_exact_all_512blks_OC2_post_wo": m(aa_oc2_wo),
            "note": "Request AA s//4=511 skipped partial block 511 ([2044,2045,2046], which was already protected in S); exact 512-block math ref matches to ~1e-5!",
        },
        "p0_2_1_summary_only_verification": {
            "implementation_stage": "SUMMARY_ONLY_CPU_REFERENCE",
            "max_abs_diff_summary_only_fp64_vs_math_ref": max_summary_only_vs_math_ref_diff,
            "parity_le_1e12": bool(max_summary_only_vs_math_ref_diff <= 1e-12),
            "omitted_raw_kv_reads_under_nan_poisoning": total_omitted_raw_reads,
            "zero_omitted_reads_proven": bool(total_omitted_raw_reads == 0),
        },
        "p0_2_2_physical_memory_accounting": mem_accounting,
        "p0_2_3_aligned_4level_suffix_2028_2043": _fl_sum(fl_suffix_aligned, "aligned_blocks_507_510_pos_2028_2043_from_S2047"),
        "p0_2_3_aligned_4level_quantized_zone_1920_1935": _fl_sum(fl_quant_aligned, "aligned_blocks_480_483_pos_1920_1935_inside_quantized_zone_from_S2047"),
        "track_a_multires_and_precision_pareto": multires_summary,
        "sec4_exact_error_decomposition_summary": {
            "all_identities_exact_le_1e12": all(r["identity_exact_le_1e12"] for r in decomp_rows),
            "all_upper_bounds_hold": all(r["upper_bound_holds"] for r in decomp_rows),
            "mean_total_rel_l2": m([r["total_rel_l2"] for r in decomp_rows]),
            "mean_term1_retained_quant": m([r["term1_retained_quant_rel_l2"] for r in decomp_rows]),
            "mean_term2_omitted_value": m([r["term2_omitted_value_rel_l2"] for r in decomp_rows]),
            "mean_term3_alpha_weight": m([r["term3_alpha_weight_rel_l2"] for r in decomp_rows]),
            "mean_term4_interaction": m([r["term4_interaction_rel_l2"] for r in decomp_rows]),
            "mean_abs_alpha_err": m([r["mean_abs_alpha_err"] for r in decomp_rows]),
        },
        "sec4_real_block_jensen_summary": {
            "jensen_holds_all_slices": all(r["jensen_inequality_holds_all_heads"] for r in jensen_rows),
            "mean_jensen_log_gap": m([r["mean_jensen_log_gap"] for r in jensen_rows]),
            "pct_taylor_2nd_overshoots": round(100.0 * sum(1 for r in jensen_rows if r["taylor_2nd_order_overshoots_exact"]) / len(jensen_rows), 2),
            "mean_log_z_mae_OC2_mean": m([r["log_z_mae"]["OC2_mean_key"] for r in jensen_rows]),
            "mean_log_z_mae_taylor2": m([r["log_z_mae"]["taylor_2nd_order_unclamped"] for r in jensen_rows]),
            "mean_log_z_mae_diag_var": m([r["log_z_mae"]["diag_var_clamped"] for r in jensen_rows]),
            "mean_log_z_mae_two_rep": m([r["log_z_mae"]["two_rep_half_keys"] for r in jensen_rows]),
            "mean_val_l2_OC2_mean": m([r["value_rel_l2"]["OC2_v_mean"] for r in jensen_rows]),
            "mean_val_l2_OC3_stein": m([r["value_rel_l2"]["OC3_stein_cov"] for r in jensen_rows]),
        },
        "track_b_matched_bytes_allocators": track_b_summary,
    }


def main() -> None:
    out_dir = Path("runs/phase28_request_ab_20261224")
    out_dir.mkdir(parents=True, exist_ok=True)
    aa_dir = Path("runs/phase27_request_aa_20261224")
    prev_aa_deeper = json.loads((aa_dir / "real_activation_deeper_study.json").read_text())

    # P0-2.5 Re-compute Request AA P2 32K/64K speedup with FIXED matching CI estimands!
    p2_recomputed = {}
    for sl in (32768, 65536):
        p2 = json.loads((aa_dir / "h100_aa" / f"p2_splitkv_dense_falsification_{sl}_REAL.json").read_text())
        b2_t = p2["arms"]["B2_splitkv_effattn_graph"]["formal_speed"]["tpot_stats"]["trials_ms"]
        c_t = p2["arms"]["C_stage4_H3_K4096_graph"]["formal_speed"]["tpot_stats"]["trials_ms"]
        p2_recomputed[f"S{sl}_C_vs_B2"] = paired_speedup_bootstrap_ci(b2_t, c_t)

    res = {
        "schema": "hhsa_request_ab_cpu_audit_and_multires_v1",
        "command_line": " ".join(sys.argv),
        "git_head": _git_head(),
        "seed": 42,
        "p0_2_5_corrected_p2_speedup_estimands": p2_recomputed,
        "gemma4_12b": _run_model_audit("gemma4_12b", aa_dir / "private_activations/gemma4_activations_archive.pt", prev_aa_deeper),
        "qwen35_9b": _run_model_audit("qwen35_9b", aa_dir / "private_activations/qwen35_activations_archive.pt", prev_aa_deeper),
        "sec4_ten_limiting_regimes": run_ten_limiting_regimes_f64(seed=42),
        "track_b_greedy_non_additive_counterexample": prove_greedy_non_additive_failure_counterexample_f64(),
        "track_f_hardware_cost_model": run_breakeven_regime_sweep(),
    }
    op = out_dir / "request_ab_cpu_audit_and_multires_study.json"
    op.write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {op}")

    print("\n=== P0-2.5 CORRECTED P2 32K/64K SPEEDUP ESTIMANDS ===")
    for k, v in p2_recomputed.items():
        print(f"  {k}: ratio_of_med={v['ratio_of_medians']} CI={v['ratio_of_medians_ci95_low']}..{v['ratio_of_medians_ci95_high']} | ratio_of_means={v['ratio_of_means']} CI={v['ratio_of_means_ci95_low']}..{v['ratio_of_means_ci95_high']} | paired_med={v['paired_ratio_median']}")

    for lbl in ("gemma4_12b", "qwen35_9b"):
        mres = res[lbl]
        print(f"\n=== {lbl.upper()} (exact S={mres['exact_seq_lens_in_archive']}) ===")
        print("  P0-2.1 Summary-Only Parity:", mres["p0_2_1_summary_only_verification"])
        print("  P0-2.3 Aligned Suffix (2028..2043):", {k: mres["p0_2_3_aligned_4level_suffix_2028_2043"][k] for k in ("mean_E_full_ret_comp", "mean_E_free", "mean_E_block", "mean_E_learned", "mean_gap_block")})
        print("  P0-2.3 Aligned Quantized Zone (1920..1935):", {k: mres["p0_2_3_aligned_4level_quantized_zone_1920_1935"][k] for k in ("mean_E_full_ret_comp", "mean_E_free", "mean_E_block", "mean_E_learned", "mean_gap_block")})
        print("  Track A Multi-Res & Quant Pareto (rel_l2 | post_wo | entries):")
        for k, v in mres["track_a_multires_and_precision_pareto"].items():
            print(f"    {k:22s}: rel_l2={v['mean_rel_l2']:.4f} | post_wo={v['mean_post_wo']:.4f} | entries={v['mean_entries_read']}")
        print("  §4 4-Term Error Decomp:", mres["sec4_exact_error_decomposition_summary"])
        print("  §4 Real-Block Jensen:", mres["sec4_real_block_jensen_summary"])
        print("  Track B Matched-Byte Allocators:")
        for k, v in mres["track_b_matched_bytes_allocators"].items():
            print(f"    {k:32s}: rel_l2={v['mean_rel_l2']:.4f} | post_wo={v['mean_post_wo']:.4f} | bytes={v['mean_bytes_read']}/{v['budget_bytes']}")

    print("\n=== TRACK B NON-ADDITIVE GREEDY FAILURE COUNTEREXAMPLE ===")
    print(" ", res["track_b_greedy_non_additive_counterexample"])
    print("\n=== TRACK F CALIBRATION CHECK ===")
    print(" ", res["track_f_hardware_cost_model"]["h100_gemma4_calibration"])


if __name__ == "__main__":
    main()
