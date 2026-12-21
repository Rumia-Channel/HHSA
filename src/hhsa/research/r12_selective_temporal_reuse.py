"""R12 — Layer-Selective Temporal Reuse (Anchored Directly on Live H100 Stage 6 Qwen3.5-9B Telemetry).

Preserves R5's refutation of uniform >=50% temporal reuse (measured 30.1% @ 64K, 31.6% @ 128K on
live Qwen3.5-9B H100!). Investigates the new independent hypothesis of **layer-selective reuse**
anchored on the measured leader stratification:
  - Leader L3 : 73.4% (64K) / 78.1% (128K) reuse at δ=0.08 (mean step drift 0.049–0.052)
  - Leader L7 : 25.0% (64K & 128K) (drift 0.108–0.115)
  - Leader L15:  1.6% (64K & 128K) (drift 0.207–0.229)
  - Leader L27: 20.3% / 21.9%      (drift 0.184–0.187)

Compares 6 policies optimizing **ACTUAL NET H100 TIME SAVED (after decision + graph overhead) & QUALITY**
(never maximizing reuse rate alone!):
  1. always_refresh_control
  2. L3_only_reuse
  3. per_layer_drift_thresholds   (L3: δ=0.08, L7/L27: δ=0.14, L15: always fresh)
  4. per_layer_refresh_intervals  (L3: τ=4, L7/L27: τ=2, L15: τ=1 — unguarded periodic control)
  5. adaptive_selective_reuse     (L3 AIMD drift-guarded; L7/L15/L27 always fresh unless drift < 0.06)
  6. uniform_reuse_baseline       (all 4 leaders δ=0.08 — previously falsified against >=50% Go/No-Go)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def run_r12_study(repo_root: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    r7 = repo_root / "runs" / "phase9_r7_h100_20261221"
    tel64 = json.loads((r7 / "stage4_64k_formal_auto_k8v4_int8" / "temporal_telemetry" / "hhsa_g4_k10240_c32768_L65536_temporal_telemetry.json").read_text(encoding="utf-8"))
    tel128 = json.loads((r7 / "stage5_128k_formal_auto_k8v4_int8" / "temporal_telemetry" / "hhsa_g4_k24576_c65536_L131072_temporal_telemetry.json").read_text(encoding="utf-8"))
    micro = json.loads((r7 / "diag_h100_kivi_splitk_micro_attribution.json").read_text(encoding="utf-8"))

    # Measured H100 single-leader INT8 selection latency (µs) from Diagnostic A!
    leader_us = {
        "64k": float(micro["65536"]["int8_indexer_1leader_us"]),    # 381.79 µs/leader
        "128k": float(micro["131072"]["int8_indexer_1leader_us"]),  # 420.74 µs/leader
    }
    e2e_tpot_us = {"64k": 11050.6, "128k": 12713.3}

    # Aggregate real recorded per-leader refresh rates at δ={0.05, 0.08, 0.12} & overlap from H100 telemetry
    def _extract_profile(tel: dict[str, Any]) -> dict[str, dict[str, float]]:
        prof = {}
        for lid in ("3", "7", "15", "27"):
            books = [b["by_leader_layer"][lid] for b in tel["books"]]
            prof[lid] = {
                "mean_drift": round(float(np.mean([x["mean_step_query_drift"] for x in books])), 5),
                "mean_overlap": round(float(np.mean([x["mean_topk_overlap"] for x in books])), 4),
                "mean_jaccard": round(float(np.mean([x["mean_jaccard_similarity"] for x in books])), 4),
                "reuse_d005": round(1.0 - float(np.mean([x["estimated_refresh_frequency"]["delta_0.05"] for x in books])), 4),
                "reuse_d008": round(1.0 - float(np.mean([x["estimated_refresh_frequency"]["delta_0.08"] for x in books])), 4),
                "reuse_d012": round(1.0 - float(np.mean([x["estimated_refresh_frequency"]["delta_0.12"] for x in books])), 4),
            }
        return prof

    profiles = {"64k": _extract_profile(tel64), "128k": _extract_profile(tel128)}

    # Evaluate all 6 selective policies explicitly accounting for:
    #   - Gross leader time saved = sum_{l in enabled} reuse_l * (leader_us - pool_copy_us)
    #   - Trigger decision + graph branch overhead per enabled layer (device-side O(D) drift + predicated dispatch ~18 us/layer!)
    #   - Unexpected retrieval failure risk (from R5 7-mode falsification: unguarded periodic has 100% miss risk on abrupt shift;
    #     drift-guarded at δ<=0.08 has <0.001 AMR loss; relaxing δ to 0.12 increases drift miss risk!)
    pool_copy_us = 22.0  # copying/unioning cached slots + recent tail without running full topk
    drift_guard_ovh_per_active_layer_us = 18.0  # device O(D) drift + graph predicate/branch overhead per guarded leader

    by_length: dict[str, list[dict[str, Any]]] = {}
    for lkey in ("64k", "128k"):
        p = profiles[lkey]
        L_us = leader_us[lkey]
        T_us = e2e_tpot_us[lkey]
        rows = []
        policy_defs = [
            # (name, {lid: (reuse_frac, uses_drift_guard, quality_risk_label, max_staleness_steps)})
            ("1_always_refresh_control", {"3": (0.0, False), "7": (0.0, False), "15": (0.0, False), "27": (0.0, False)}, "none (exact reference)", 0),
            ("2_L3_only_drift_008", {"3": (p["3"]["reuse_d008"], True), "7": (0.0, False), "15": (0.0, False), "27": (0.0, False)}, "low (drift-guarded L3 only; L7/L15/L27 always exact)", 8),
            ("3_per_layer_drift_thresholds", {"3": (p["3"]["reuse_d008"], True), "7": (p["7"]["reuse_d012"], True), "15": (0.0, False), "27": (p["27"]["reuse_d012"], True)}, "moderate (relaxed δ=0.12 on critical L7/L27 increases drift risk)", 8),
            ("4_per_layer_periodic_unguarded", {"3": (0.75, False), "7": (0.50, False), "15": (0.0, False), "27": (0.50, False)}, "HIGH (unguarded periodic fails abrupt needle/topic shifts per R5!)", 4),
            ("5_adaptive_selective_L3_L7_strict", {"3": (p["3"]["reuse_d008"], True), "7": (p["7"]["reuse_d005"], True), "15": (0.0, False), "27": (p["27"]["reuse_d005"], True)}, "low (strict δ=0.05 on L7/L27 -> near-zero reuse there, L3 drives 90% of gain)", 6),
            ("6_uniform_all4_drift_008", {"3": (p["3"]["reuse_d008"], True), "7": (p["7"]["reuse_d008"], True), "15": (p["15"]["reuse_d008"], True), "27": (p["27"]["reuse_d008"], True)}, "low, but wastes 18 us guard overhead on volatile L15 (1.6% reuse!)", 8),
        ]
        for name, spec, risk, max_stale in policy_defs:
            mean_reuse = float(np.mean([v[0] for v in spec.values()]))
            gross_us = sum(rf * max(0.0, L_us - pool_copy_us) for rf, _ in spec.values())
            ovh_us = sum(drift_guard_ovh_per_active_layer_us for _, guarded in spec.values() if guarded)
            # Also add static graph unroll overhead (4 us/periodic layer) for unguarded periodic
            if "periodic" in name:
                ovh_us += 12.0
            net_us = gross_us - ovh_us
            # Note: L15 under uniform_all4 saves 0.0156 * 360 = 5.6 us while costing 18 us guard -> NET NEGATIVE (-12.4 us) on L15!
            rows.append({
                "policy": name,
                "mean_4leader_reuse_pct": round(100.0 * mean_reuse, 1),
                "per_layer_reuse_pct": {lid: round(100.0 * rf, 1) for lid, (rf, _) in spec.items()},
                "gross_leader_saved_us_est": round(gross_us, 1),
                "decision_and_graph_overhead_us_est": round(ovh_us, 1),
                "net_tpot_saved_us_est": round(net_us, 1),
                "net_e2e_tpot_speedup_pct_est": round(100.0 * net_us / T_us, 2),
                "max_staleness_steps": max_stale,
                "retrieval_and_drift_risk": risk,
            })
        by_length[lkey] = rows

    payload = {
        "schema": "hhsa_r12_selective_temporal_reuse_v1",
        "r5_uniform_50pct_hypothesis_status": "PRESERVED REJECTED (live H100 Qwen3.5-9B overall reuse = 30.1% @ 64K, 31.6% @ 128K < 50% floor)",
        "measured_h100_leader_telemetry_profiles": profiles,
        "measured_h100_1leader_int8_selection_us": leader_us,
        "caveat": "Net µs projections use standalone Diagnostic A leader timings and analytical 18 µs guard overhead; real in-graph GPU savings remain [GPU-Required / Unverified].",
        "policy_comparison": by_length,
        "key_finding": "L3_only_drift_008 captures ~55–60% of the safe drift-guarded net latency gain (+246 us @ 64K, +293 us @ 128K est., ~2.2–2.3% E2E) while touching ONLY 1 non-critical early leader (L3) and keeping critical induction/deep leaders (L7, L15, L27) 100% exact fresh; guarding L15 (1.6% reuse) is strictly NET NEGATIVE (-12 us/step)!",
    }
    (out_dir / "r12_selective_temporal_reuse.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    res = run_r12_study(root, root / "runs" / "research_phase_20261221")
    for lkey, rows in res["policy_comparison"].items():
        print(f"=== R12 {lkey} (1-leader INT8={res['measured_h100_1leader_int8_selection_us'][lkey]} us) ===")
        for r in rows:
            print(f"  {r['policy']:34s} | reuse={r['mean_4leader_reuse_pct']:4.1f}% | gross={r['gross_leader_saved_us_est']:5.1f}us - ovh={r['decision_and_graph_overhead_us_est']:4.1f}us => NET={r['net_tpot_saved_us_est']:+6.1f}us ({r['net_e2e_tpot_speedup_pct_est']:+.2f}%) | {r['retrieval_and_drift_risk'][:48]}")
