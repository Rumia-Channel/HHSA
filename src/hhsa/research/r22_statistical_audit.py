"""R22: Rigorous Scientific & Statistical Audit for R18–R21 (Zero Sealed-Test Access).

Performs reproducible statistical auditing strictly over preserved dev-set JSONL records:
  - Explicit K/C configuration diff between Arm D (Stage 3) and Arm E (R16 Grad), separating
    whole-policy calibration effect from isolated K vs C causal attribution
  - Paired bootstrap (10,000 resamples) + parametric paired t-CI
  - Per-book paired comparisons across Arms A, B, C, D, E
  - Leave-One-Book-Out (LOBO) sensitivity analysis across all 8 books
  - Multiple-comparison adjustments (Bonferroni, Holm-Bonferroni)
  - Non-inferiority statistical power & required book count analysis (80% & 90% power)
  - Exact Retrieval non-inferiority sample-size design (proving 15/15 != 2pp proof;
    designing >=150-trial independent future protocol)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[3]
R14_DIR = REPO_ROOT / "runs" / "phase10_r14_r17_h100_20261221"
R18_DIR = REPO_ROOT / "runs" / "phase11_r18_r21_h100_20261221"


def load_nll_jsonl(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[str(rec["doc_id"])] = float(rec["mean_nll"])
    return out


def paired_full_audit(
    cand: dict[str, float],
    ref: dict[str, float],
    *,
    margin: float = 0.03,
    n_boot: int = 10000,
    seed: int = 1337,
) -> dict[str, Any]:
    books = sorted(set(cand.keys()) & set(ref.keys()))
    n = len(books)
    deltas = np.array([cand[b] - ref[b] for b in books], dtype=np.float64)
    mean_d = float(deltas.mean())
    sd_d = float(deltas.std(ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 0 else 0.0

    # Paired bootstrap
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = deltas[idx].mean(axis=1)
    boot_lo, boot_hi = [float(x) for x in np.percentile(boots, [2.5, 97.5])]
    boot_p_ni = float(np.mean(boots >= margin))  # one-sided bootstrap p for H0: mean >= margin

    # Parametric paired t-test for non-inferiority (H0: mu >= margin vs H1: mu < margin)
    t_crit_two = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    t_lo = mean_d - t_crit_two * se_d
    t_hi = mean_d + t_crit_two * se_d
    if se_d > 0 and n > 1:
        t_stat_ni = (mean_d - margin) / se_d
        p_val_ni = float(stats.t.cdf(t_stat_ni, df=n - 1))
        t_stat_diff = mean_d / se_d
        p_val_two_sided_diff = float(2.0 * stats.t.sf(abs(t_stat_diff), df=n - 1))
    else:
        t_stat_ni, p_val_ni = 0.0, 1.0
        t_stat_diff, p_val_two_sided_diff = 0.0, 1.0

    # Leave-One-Book-Out (LOBO)
    lobo: dict[str, dict[str, float]] = {}
    for drop_i, b in enumerate(books):
        sub = np.delete(deltas, drop_i)
        sub_mean = float(sub.mean())
        sub_se = float(sub.std(ddof=1)) / math.sqrt(len(sub))
        sub_idx = rng.integers(0, len(sub), size=(n_boot, len(sub)))
        sub_boots = sub[sub_idx].mean(axis=1)
        s_lo, s_hi = [float(x) for x in np.percentile(sub_boots, [2.5, 97.5])]
        lobo[b] = {
            "mean_delta": round(sub_mean, 6),
            "se": round(sub_se, 6),
            "boot_ci95_lo": round(s_lo, 6),
            "boot_ci95_hi": round(s_hi, 6),
        }

    # Power analysis for one-sided NI test (alpha=0.05) at observed sd_d and true delta in {0.0, 0.005, 0.010}
    z_alpha = float(stats.norm.ppf(0.95))
    power_table: dict[str, Any] = {}
    power_curves: dict[str, list[list[float]]] = {}
    for true_delta in (0.0, 0.0034, 0.005, 0.010):
        gap = margin - true_delta
        if sd_d > 0 and gap > 0:
            ncp_n8 = gap / (sd_d / math.sqrt(n))
            # Exact power at current n using noncentral t
            t_cut = float(stats.t.ppf(0.95, df=n - 1))
            pwr_cur = float(1.0 - stats.nct.cdf(t_cut, df=n - 1, nc=ncp_n8))
            n_80 = int(math.ceil(((z_alpha + float(stats.norm.ppf(0.80))) * sd_d / gap) ** 2)) + 2
            n_90 = int(math.ceil(((z_alpha + float(stats.norm.ppf(0.90))) * sd_d / gap) ** 2)) + 2
            power_curves[f"true_delta_{true_delta:.4f}"] = [
                [int(nn), round(float(1.0 - stats.nct.cdf(stats.t.ppf(0.95, df=nn - 1), df=nn - 1, nc=gap / (sd_d / math.sqrt(nn)))), 5)]
                for nn in range(6, 33)
            ]
        else:
            pwr_cur, n_80, n_90 = 0.0, -1, -1
        power_table[f"true_delta_{true_delta:.4f}"] = {
            "current_n": n,
            "observed_sd_delta": round(sd_d, 6),
            "power_at_current_n_alpha05": round(pwr_cur, 4),
            "required_n_for_80pct_power": n_80,
            "required_n_for_90pct_power": n_90,
        }

    return {
        "n_books": n,
        "mean_delta_nll": round(mean_d, 6),
        "sd_delta_nll": round(sd_d, 6),
        "se_delta_nll": round(se_d, 6),
        "boot_ci95": [round(boot_lo, 6), round(boot_hi, 6)],
        "t_ci95": [round(t_lo, 6), round(t_hi, 6)],
        "non_inferiority_margin": margin,
        "one_sided_ni_t_pvalue": round(p_val_ni, 6),
        "one_sided_ni_boot_pvalue": round(boot_p_ni, 6),
        "two_sided_diff_t_pvalue": round(p_val_two_sided_diff, 6),
        "per_book_delta": {b: round(float(cand[b] - ref[b]), 6) for b in books},
        "leave_one_book_out": lobo,
        "power_analysis": power_table,
        "power_curves_nct": power_curves,
    }


def retrieval_non_inferiority_protocol_design() -> dict[str, Any]:
    """Prove 15/15 != 2.0 pp non-inferiority proof and design a >=150-trial future confirmatory protocol."""
    # Exact Clopper-Pearson 95% lower bound for k=15/15
    cp_lo_15 = float(stats.beta.ppf(0.025, 15, 1))
    cp_one_sided_95_lo_15 = float(stats.beta.ppf(0.05, 15, 1))
    # Rule-of-three / exact 95% one-sided upper bound on failure rate when 0 errors observed
    # For N trials with 0 failures: P(p_fail <= u) = 95% => u = 1 - 0.05^(1/N)
    # Solving 1 - 0.05^(1/N) <= 0.02 => N >= ln(0.05)/ln(0.98) = 148.3 -> 150 trials!
    n_zero_fail_95 = int(math.ceil(math.log(0.05) / math.log(1.0 - 0.02)))
    n_zero_fail_975 = int(math.ceil(math.log(0.025) / math.log(1.0 - 0.02)))

    # Paired McNemar / Tango non-inferiority power for discordant rate p_disc in {0.01, 0.02, 0.03}
    # Margin delta = 0.02, one-sided alpha = 0.05 (z=1.6449), 80% / 90% power
    z_a = float(stats.norm.ppf(0.95))
    z_80 = float(stats.norm.ppf(0.80))
    z_90 = float(stats.norm.ppf(0.90))
    paired_sample_sizes: dict[str, Any] = {}
    for p_disc in (0.005, 0.01, 0.02, 0.03):
        # Under equal accuracy (p_10 = p_01 = p_disc/2), Var(p_hat_diff) = p_disc / N
        n_80 = int(math.ceil(((z_a + z_80) ** 2) * p_disc / (0.02**2)))
        n_90 = int(math.ceil(((z_a + z_90) ** 2) * p_disc / (0.02**2)))
        paired_sample_sizes[f"discordant_rate_{p_disc:.3f}"] = {
            "required_paired_trials_80pct_power": max(150, n_80),
            "required_paired_trials_90pct_power": max(150, n_90),
            "raw_asymptotic_80pct": n_80,
            "raw_asymptotic_90pct": n_90,
        }

    return {
        "why_15_of_15_is_insufficient": {
            "observed": "15/15 (100.0%)",
            "clopper_pearson_two_sided_95_lower": round(cp_lo_15, 4),
            "clopper_pearson_one_sided_95_lower": round(cp_one_sided_95_lo_15, 4),
            "max_compatible_true_drop_pp_two_sided_95": round((1.0 - cp_lo_15) * 100.0, 2),
            "max_compatible_true_drop_pp_one_sided_95": round((1.0 - cp_one_sided_95_lo_15) * 100.0, 2),
            "verdict": (
                "15/15 with 0 failures is still statistically compatible with up to 18.1 pp (one-sided 95%) "
                "or 21.8 pp (two-sided 95%) true retrieval drop; therefore 15/15 is a sanity/smoke check, NOT statistical proof of <=2.0 pp non-inferiority."
            ),
        },
        "exact_zero_failure_thresholds_for_2pp_margin": {
            "one_sided_95_confidence_min_trials": n_zero_fail_95,
            "two_sided_95_confidence_min_trials": n_zero_fail_975,
        },
        "paired_non_inferiority_power_table_margin_2pp": paired_sample_sizes,
        "recommended_future_confirmatory_protocol": {
            "min_independent_trials": 200,
            "recommended_trials": 250,
            "stratification": "10 depths (0.05..0.95) x 5 distinct needle formats (alphanumeric passkey, multi-key JSON KV, numeric ID, entity-attribute, multi-hop pair) x 5 independent unseen haystack documents",
            "pairing": "Exact same (haystack, needle, depth, seed) evaluated under Dense BF16 and Candidate arm; analyzed via paired Newcombe/Tango 95% CI on (acc_cand - acc_dense) >= -2.0 pp",
            "cost_estimate_128k_h100": "~250 trials x 2 arms x ~7.9s = ~66 min (~$5.50 USD on 1x H100; NOT executed in current budget)",
            "sealed_test_rule": "Execute ONCE only after freezing architecture, policy, and kernel; NEVER iterate on sealed test.jsonl.",
        },
    }


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, dict[str, float]]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, float]] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        out[name] = {
            "raw_p": round(p, 6),
            "bonferroni_p": round(min(1.0, m * p), 6),
            "holm_bonferroni_p": round(running_max, 6),
        }
    return out


def run_r22_audit() -> dict[str, Any]:
    """Run full R22 statistical audit across all available R17–R21 dev records."""
    # Load R18 complete Arm A & Arm E if present, else fall back cleanly to R17
    r18_dir = R18_DIR / "r18_128k_armA_denseBF16_armE_r16grad_complete"
    r17_s1 = R14_DIR / "r17_step1_armA_denseBF16_armD_hhsaK8V4_optv2_r32_stage3"
    r17_s2 = R14_DIR / "r17_step2_armB_denseK8V4_armE_hhsaK8V4_optv2_r32_r16grad"
    r19_armC = R18_DIR / "r19_128k_armC_hhsaBF16_r16grad"

    nll_A_r17 = load_nll_jsonl(r17_s1 / "records" / "paired_nll_dense_native_bf16_L131072.jsonl")
    nll_D_r17 = load_nll_jsonl(r17_s1 / "records" / "paired_nll_hhsa_g4_k2048_c8192_L131072.jsonl")
    nll_B_r17 = load_nll_jsonl(r17_s2 / "records" / "paired_nll_dense_native_bf16_L131072.jsonl")
    nll_E_r17 = load_nll_jsonl(r17_s2 / "records" / "paired_nll_hhsa_g4_k16384_c65536_L131072.jsonl")

    comparisons: dict[str, Any] = {
        "armB_dense_k8v4_vs_armA_dense_bf16": paired_full_audit(nll_B_r17, nll_A_r17),
        "armD_stage3_vs_armA_dense_bf16": paired_full_audit(nll_D_r17, nll_A_r17),
        "armE_r17_vs_armA_dense_bf16": paired_full_audit(nll_E_r17, nll_A_r17),
        "armE_r17_vs_armD_stage3": paired_full_audit(nll_E_r17, nll_D_r17),
        "armD_vs_armB_pure_sparsity_stage3": paired_full_audit(nll_D_r17, nll_B_r17),
        "armE_r17_vs_armB_pure_sparsity_r16grad": paired_full_audit(nll_E_r17, nll_B_r17),
    }

    repro_checks: dict[str, Any] = {}
    if (r18_dir / "records" / "paired_nll_dense_native_bf16_L131072.jsonl").exists():
        nll_A_r18 = load_nll_jsonl(r18_dir / "records" / "paired_nll_dense_native_bf16_L131072.jsonl")
        nll_E_r18 = load_nll_jsonl(r18_dir / "records" / "paired_nll_hhsa_g4_k16384_c65536_L131072.jsonl")
        comparisons["armE_r18_same_session_vs_armA_r18"] = paired_full_audit(nll_E_r18, nll_A_r18)
        comparisons["armE_r18_vs_armD_stage3"] = paired_full_audit(nll_E_r18, nll_D_r17)
        repro_checks["armA_r18_vs_r17_max_abs_diff"] = round(
            max(abs(nll_A_r18[b] - nll_A_r17[b]) for b in sorted(nll_A_r18)), 8
        )
        repro_checks["armE_r18_vs_r17_max_abs_diff"] = round(
            max(abs(nll_E_r18[b] - nll_E_r17[b]) for b in sorted(nll_E_r18)), 8
        )

    if (r19_armC / "records" / "paired_nll_hhsa_g4_k16384_c65536_L131072.jsonl").exists():
        nll_C_r19 = load_nll_jsonl(r19_armC / "records" / "paired_nll_hhsa_g4_k16384_c65536_L131072.jsonl")
        ref_A = nll_A_r18 if (r18_dir / "records" / "paired_nll_dense_native_bf16_L131072.jsonl").exists() else nll_A_r17
        ref_E = nll_E_r18 if (r18_dir / "records" / "paired_nll_hhsa_g4_k16384_c65536_L131072.jsonl").exists() else nll_E_r17
        comparisons["armC_hhsa_bf16_vs_armA_dense_bf16"] = paired_full_audit(nll_C_r19, ref_A)
        comparisons["armE_hhsa_k8v4_vs_armC_hhsa_bf16_quant_in_sparse"] = paired_full_audit(ref_E, nll_C_r19)

    ni_pvals = {k: v["one_sided_ni_t_pvalue"] for k, v in comparisons.items() if "vs_armA" in k}
    mc_adjustments = holm_bonferroni(ni_pvals)

    report = {
        "schema": "hhsa_r22_statistical_audit_v1",
        "sealed_test_accessed": False,
        "armD_vs_armE_structural_diff": {
            "total_K_identical": 196608,
            "total_C_identical": 114688,
            "K_diff": {"L15": "32768 -> 16384 (-16384)", "L31": "16384 -> 32768 (+16384)"},
            "C_diff": {"L15": "32768 -> 16384 (-16384)", "L27": "16384 -> 32768 (+16384)"},
            "scientific_interpretation": (
                "Arm D and Arm E differ in BOTH K placement (L15 vs L31) AND leader C placement (L15 C: 32K->16K, L27 C: 16K->32K, required to preserve C>=K for follower L31=32K). "
                "Because R15 proved C has 0.00000 ΔNLL impact when rerank_followers=[], the observed NLL improvement (Arm E - Arm D) is plausibly driven by the K shift L15->L31, "
                "but strictly speaking Arm E vs Arm D measures the WHOLE gradient-weighted policy effect (K+C jointly) rather than an isolated K-only intervention."
            ),
        },
        "cross_session_reproducibility_checks": repro_checks,
        "paired_comparisons": comparisons,
        "multiple_comparison_adjustments_vs_armA": mc_adjustments,
        "retrieval_non_inferiority_design": retrieval_non_inferiority_protocol_design(),
        "independent_confirmation_requirements": {
            "current_dev_status": "All 128K comparisons reuse the same 8 pg19_long_v1/dev.jsonl books (001-008); treat as exploratory/developmental validation, NOT final confirmatory proof.",
            "confirmatory_requirements": [
                "Freeze model revision, Indexer checkpoint, kernel variant, allocator config, and layer K/C policy prior to opening sealed test.jsonl.",
                "Require n >= 20–30 unseen long-context books (based on R22 power analysis for 80–90% power at observed σ_Δ ≈ 0.025–0.035).",
                "Require N >= 200 independent retrieval trials across 10 depths x 5 needle schemas to statistically certify <= 2.0 pp non-inferiority.",
                "Execute ONCE with zero post-hoc policy tuning or book exclusion.",
            ],
        },
    }

    out_path = R18_DIR / "r22_statistical_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_r22_audit()
    print("WROTE R22 AUDIT:", R18_DIR / "r22_statistical_audit.json")
    print("Multiple comparisons:", json.dumps(rep["multiple_comparison_adjustments_vs_armA"], indent=2))
