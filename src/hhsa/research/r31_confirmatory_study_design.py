"""R31 — Confirmatory Study Design & Clustered Statistical Power Modeling (Sealed Test Untouched).

Designs the final pre-registered confirmatory evaluation protocol WITHOUT accessing sealed `test.jsonl`:
  - Independent unseen document power modeling across n = 20..40 books (80% & 90% power, alpha=0.05 & 0.025)
  - Clustered document dependence modeling for the R22 250-trial retrieval protocol:
      Demonstrates that reusing 5 background haystacks across 250 trials (m=50 trials/doc) with
      intra-cluster correlation rho_ICC > 0 yields effective sample size:
          N_eff = N / (1 + (m - 1) * rho_ICC)
      and computes exact required number of INDEPENDENT haystacks D_docs x trials_per_doc m!
  - Explicitly separates reproducibility verification (R17 vs R18 = 0.00e+00 on identical dev books)
    from independent statistical hypothesis testing (requires new independent draws!).
  - Multiple comparison control (single pre-registered primary configuration vs Bonferroni/Holm family).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "runs" / "phase12_r24_r32_20261221"


def book_nll_power_grid(*, observed_sd: float = 0.031451, margin: float = 0.03) -> dict[str, Any]:
    """Exact noncentral-t power across n = 15, 20, 25, 30, 35, 40 unseen books and alpha in {0.05, 0.025}."""
    grid: dict[str, Any] = {}
    for alpha in (0.05, 0.025):
        a_key = f"alpha_{alpha:.3f}"
        grid[a_key] = {}
        for true_d in (0.0, 0.0034, 0.005, 0.0075, 0.010):
            gap = margin - true_d
            row: dict[str, float] = {}
            for n in (15, 20, 25, 30, 35, 40):
                t_cut = float(stats.t.ppf(1.0 - alpha, df=n - 1))
                nc = gap / (observed_sd / math.sqrt(n))
                pwr = float(1.0 - stats.nct.cdf(t_cut, df=n - 1, nc=nc))
                row[f"n{n}"] = round(pwr, 4)
            grid[a_key][f"true_delta_{true_d:.4f}"] = row
    return grid


def clustered_retrieval_effective_sample_size() -> dict[str, Any]:
    """Quantify why 250 trials reusing 5 background docs (m=50/doc) are NOT 250 independent samples."""
    total_trials = 250
    designs = [
        ("r22_naive_5docs_x_50trials", 5, 50),
        ("moderate_25docs_x_10trials", 25, 10),
        ("recommended_50docs_x_5trials", 50, 5),
        ("strict_250docs_x_1trial", 250, 1),
    ]
    iccs = (0.0, 0.01, 0.02, 0.05, 0.10, 0.20)
    out: dict[str, Any] = {}
    for name, n_docs, m_per_doc in designs:
        row: dict[str, Any] = {"n_independent_docs": n_docs, "trials_per_doc": m_per_doc, "total_trials": n_docs * m_per_doc, "by_icc": {}}
        for rho in iccs:
            deff = 1.0 + (m_per_doc - 1) * rho
            n_eff = total_trials / deff
            # Zero-failure one-sided 95% upper bound on true drop using N_eff
            ub_95_pp = (1.0 - 0.05 ** (1.0 / max(1.0, n_eff))) * 100.0
            row["by_icc"][f"rho_{rho:.2f}"] = {
                "design_effect_DEFF": round(deff, 3),
                "effective_independent_trials_N_eff": round(n_eff, 1),
                "zero_error_95pct_max_drop_pp": round(ub_95_pp, 2),
                "certifies_2pp_margin_at_0_errors": ub_95_pp <= 2.0,
            }
        out[name] = row
    return out


def build_r31_confirmatory_protocol() -> dict[str, Any]:
    protocol = {
        "schema": "hhsa_r31_confirmatory_study_design_v1",
        "sealed_test_status": "STRICTLY SEALED — ZERO ACCESS IN R1–R32",
        "reproducibility_vs_independent_inference": {
            "r17_vs_r18_armE_diff": "0.00e+00 across 8 identical PG-19 dev books",
            "what_this_proves": "Bit-exact computational & kernel reproducibility across separate H100 VMs and sessions.",
            "what_this_does_NOT_prove": "Independent statistical confirmation! Re-running the same 8 dev books adds ZERO new degrees of freedom (effective n remains 8, not 16).",
        },
        "pre_registered_primary_configuration": {
            "primary_arm_count": 1,
            "multiple_comparison_strategy": (
                "Fix ONE pre-registered primary configuration (Arm E*: Frozen Qwen3.5-9B + best parity-verified R25/R26 kernel + "
                "frozen train-only policy + expandable_segments:True) for confirmatory primary testing at unadjusted one-sided alpha=0.05 "
                "(no multiplicity penalty); treat all secondary/ablation arms strictly under Holm-Bonferroni family-wise control."
            ),
            "fixed_artifacts_before_unsealing": [
                "Model repo + exact commit revision (68c46c4b...)",
                "Indexer checkpoint SHA-256",
                "Frozen layer K/C JSON policy (strictly --strict-explicit-budgets)",
                "Exact kernel variant, Split-K, Top-K mode, and allocator config",
                "Exact code git SHA",
            ],
        },
        "nll_confirmatory_power_grid": book_nll_power_grid(),
        "recommended_nll_design": {
            "candidate_book_count": "25 to 30 independent unseen books (length >= 131,136 tokens)",
            "rationale": "At observed SD=0.0315 and true ΔNLL=+0.0034..+0.0075, n=25-30 achieves 96-99% power at alpha=0.05 (92-98% even at stricter alpha=0.025) and absorbs single-book heavy tails.",
            "inference_method": "Paired document-level cluster bootstrap (10,000 resamples, BCa & percentile 95% CI) + paired Student-t non-inferiority test (H0: mu >= +0.03).",
        },
        "clustered_retrieval_dependence_analysis": clustered_retrieval_effective_sample_size(),
        "recommended_retrieval_design": {
            "minimum_independent_haystacks": 50,
            "trials_per_haystack": 5,
            "total_paired_trials": 250,
            "why_50x5_not_5x50": (
                "Under plausible haystack correlation rho_ICC=0.05, 5 docs x 50 trials collapses from N=250 to N_eff=72.5 "
                "(zero-error 95% upper bound = 4.05 pp > 2.0 pp FAIL!). By contrast, 50 independent docs x 5 trials retains "
                "N_eff=208.3 (zero-error 95% upper bound = 1.43 pp <= 2.0 pp PASS!)."
            ),
            "alternative_retrieval_tasks": [
                "Single-key alphanumeric passkey needle (exact match)",
                "Multi-key JSON KV retrieval (distractor resistance)",
                "Two-hop cross-document entity link (delayed-importance stress test)",
                "Numeric table lookup / aggregation (V4 sharp-value sensitivity test)",
                "Long-range code symbol resolution (function-call definition lookup)",
            ],
            "inference_method": "Cluster-bootstrapped paired difference (resampling haystack clusters, NOT individual trials!) with one-sided 95% lower bound >= -2.0 pp.",
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "r31_confirmatory_study_design.json"
    out_p.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    return protocol


if __name__ == "__main__":
    p = build_r31_confirmatory_protocol()
    print("WROTE R31 CONFIRMATORY STUDY DESIGN:", OUT_DIR / "r31_confirmatory_study_design.json")
    print("5x50 @ rho=0.05:", p["clustered_retrieval_dependence_analysis"]["r22_naive_5docs_x_50trials"]["by_icc"]["rho_0.05"])
    print("50x5 @ rho=0.05:", p["clustered_retrieval_dependence_analysis"]["recommended_50docs_x_5trials"]["by_icc"]["rho_0.05"])
