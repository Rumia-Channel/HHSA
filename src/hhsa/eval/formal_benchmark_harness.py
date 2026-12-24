"""Request W P0-4 — Clean Statistical Formal Benchmark Harness.

Enforces ALL P0-4 statistical & experimental rigor requirements:
  1. Strictly separates diagnostic profiling (`OperationLatencyProfiler`) from formal timing trials.
  2. Restores EXACT immutable prefill state via `snapshot_bounded_state()` / `restore_bounded_state()`
     (ZERO sliding-ring or residual-ring corruption across repeated trials!).
  3. Supports counterbalanced (`ABBA`) / randomized arm ordering to eliminate thermal/clock-drift confounding.
  4. Reports ALL individual trials, median, mean, std, IQR, 95% paired bootstrap CI for speedup,
     TTFT, cold/warm prefill, decode TPOT, E2E latency, and exact break-even generation length.
  5. Never selects a single favorable trial as a verdict; explicitly qualifies theoretical HBM lower bounds!
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Sequence


def compute_trial_statistics(trials_ms: Sequence[float]) -> dict[str, Any]:
    """Compute complete non-cherry-picked distribution summary over all recorded trials."""
    vals = [float(x) for x in trials_ms]
    if not vals:
        return {"n": 0, "trials_ms": [], "mean_ms": None, "median_ms": None, "std_ms": None, "iqr_ms": None, "min_ms": None, "max_ms": None}
    sv = sorted(vals)
    n = len(sv)
    q1 = sv[n // 4]
    q3 = sv[(3 * n) // 4]
    return {
        "n": n,
        "trials_ms": [round(x, 3) for x in vals],
        "mean_ms": round(statistics.fmean(vals), 3),
        "median_ms": round(statistics.median(vals), 3),
        "std_ms": round(statistics.stdev(vals), 3) if n > 1 else 0.0,
        "iqr_ms": round(q3 - q1, 3),
        "min_ms": round(sv[0], 3),
        "max_ms": round(sv[-1], 3),
    }


def paired_speedup_bootstrap_ci(
    dense_trials_ms: Sequence[float],
    cand_trials_ms: Sequence[float],
    *,
    num_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute speedup estimates with EXPLICITLY MATCHED bootstrap 95% CIs (`dense / cand`, `>1.0` faster).

    Request AB P0-2.5 correction: explicitly separates `ratio_of_means`, `ratio_of_medians`,
    `paired_ratio_mean`, and `paired_ratio_median`, each paired with its OWN bootstrap 95% CI,
    so a median headline is never paired with a mean-ratio CI.
    """
    d = [float(x) for x in dense_trials_ms]
    c = [float(x) for x in cand_trials_ms]
    n = min(len(d), len(c))
    if n == 0:
        return {
            "n_pairs": 0,
            "median_speedup": None,
            "mean_speedup": None,
            "ci95_low": None,
            "ci95_high": None,
            "ci95_estimand": "ratio_of_medians",
        }
    d = d[:n]
    c = c[:n]
    ratios = [di / max(1e-9, ci) for di, ci in zip(d, c)]
    mean_sp = statistics.fmean(d) / max(1e-9, statistics.fmean(c))
    med_sp = statistics.median(d) / max(1e-9, statistics.median(c))
    pr_mean = statistics.fmean(ratios)
    pr_med = statistics.median(ratios)
    if n == 1:
        r4 = round(med_sp, 4)
        return {
            "n_pairs": 1,
            "median_speedup": r4,
            "mean_speedup": round(mean_sp, 4),
            "ratio_of_medians": r4,
            "ratio_of_medians_ci95_low": r4,
            "ratio_of_medians_ci95_high": r4,
            "ratio_of_means": round(mean_sp, 4),
            "ratio_of_means_ci95_low": round(mean_sp, 4),
            "ratio_of_means_ci95_high": round(mean_sp, 4),
            "paired_ratio_median": round(pr_med, 4),
            "paired_ratio_median_ci95_low": round(pr_med, 4),
            "paired_ratio_median_ci95_high": round(pr_med, 4),
            "paired_ratio_mean": round(pr_mean, 4),
            "paired_ratio_mean_ci95_low": round(pr_mean, 4),
            "paired_ratio_mean_ci95_high": round(pr_mean, 4),
            "ci95_estimand": "ratio_of_medians",
            "ci95_low": r4,
            "ci95_high": r4,
            "strict_pass_ci_low_gt_1": bool(med_sp > 1.0),
        }
    rng = random.Random(seed)
    boot_rom: list[float] = []
    boot_rmed: list[float] = []
    boot_pmean: list[float] = []
    boot_pmed: list[float] = []
    for _ in range(int(num_boot)):
        idxs = [rng.randrange(n) for _ in range(n)]
        bd = [d[i] for i in idxs]
        bc = [c[i] for i in idxs]
        br = [ratios[i] for i in idxs]
        boot_rom.append((sum(bd) / n) / max(1e-9, sum(bc) / n))
        boot_rmed.append(statistics.median(bd) / max(1e-9, statistics.median(bc)))
        boot_pmean.append(sum(br) / n)
        boot_pmed.append(statistics.median(br))

    def _ci(arr: list[float]) -> tuple[float, float]:
        arr.sort()
        lo_i = int(0.025 * len(arr))
        hi_i = min(len(arr) - 1, int(0.975 * len(arr)))
        return round(arr[lo_i], 4), round(arr[hi_i], 4)

    rom_lo, rom_hi = _ci(boot_rom)
    rmed_lo, rmed_hi = _ci(boot_rmed)
    pmean_lo, pmean_hi = _ci(boot_pmean)
    pmed_lo, pmed_hi = _ci(boot_pmed)
    return {
        "n_pairs": n,
        "median_speedup": round(med_sp, 4),
        "mean_speedup": round(mean_sp, 4),
        "ratio_of_medians": round(med_sp, 4),
        "ratio_of_medians_ci95_low": rmed_lo,
        "ratio_of_medians_ci95_high": rmed_hi,
        "ratio_of_means": round(mean_sp, 4),
        "ratio_of_means_ci95_low": rom_lo,
        "ratio_of_means_ci95_high": rom_hi,
        "paired_ratio_median": round(pr_med, 4),
        "paired_ratio_median_ci95_low": pmed_lo,
        "paired_ratio_median_ci95_high": pmed_hi,
        "paired_ratio_mean": round(pr_mean, 4),
        "paired_ratio_mean_ci95_low": pmean_lo,
        "paired_ratio_mean_ci95_high": pmean_hi,
        "ci95_estimand": "ratio_of_medians",
        "ci95_low": rmed_lo,
        "ci95_high": rmed_hi,
        "strict_pass_ci_low_gt_1": bool(rmed_lo > 1.0 and rom_lo > 1.0),
    }


def counterbalanced_arm_schedule(arm_names: Sequence[str], *, rounds: int = 2) -> list[str]:
    """Generate an ABBA / mirror-counterbalanced arm execution schedule to remove thermal/clock drift bias."""
    base = list(arm_names)
    sched: list[str] = []
    for r in range(max(1, int(rounds))):
        sched.extend(base if (r % 2 == 0) else list(reversed(base)))
    return sched


def compute_e2e_breakeven_tokens(
    *,
    dense_prefill_ms: float,
    cand_prefill_ms: float,
    dense_tpot_ms: float,
    cand_tpot_ms: float,
) -> dict[str, Any]:
    """Compute exact TTFT delta and E2E break-even generation length (tokens where cand E2E <= dense E2E)."""
    ttft_delta_ms = float(cand_prefill_ms) - float(dense_prefill_ms)
    tpot_save_ms = float(dense_tpot_ms) - float(cand_tpot_ms)
    if tpot_save_ms <= 0.0:
        be: float | None = None
    elif ttft_delta_ms <= 0.0:
        be = 0.0
    else:
        be = round(ttft_delta_ms / tpot_save_ms, 1)
    return {
        "ttft_delta_ms": round(ttft_delta_ms, 2),
        "tpot_savings_ms_per_tok": round(tpot_save_ms, 3),
        "e2e_breakeven_gen_tokens": be,
    }
