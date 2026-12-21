"""R1 — Attention Budget Scaling Law Analysis (reproducible CPU analysis of historical artifacts).

Strictly separates:
- Measured historical GPU results (16K, 32K, 64K, 128K on Qwen3.5-9B-Base PG-19 dev)
- Screening PASS (mean ΔNLL <= 0.03, Retrieval drop <= 2pp) vs Strict PASS (+ Boot95 CI upper <= 0.03)
- Observed discrete passing budget K_hat_min(S) vs unobserved true continuous K_min(S)
- Per-layer Oracle AMR curves from `diag_root_cause_64k_128k.json` (64K & 128K)
- Extrapolations to 256K / 512K (explicitly labeled unverified with uncertainty bounds)

Evaluates candidate scaling hypotheses:
  H1: K(S) = c               (constant)
  H2: K(S) = a * log2(S) + b (logarithmic)
  H3: K(S) = a * sqrt(S) + b (square-root)
  H4: K(S) = a * S^alpha     (power law)
  H5: K(S) = a * S + b       (linear)
  H6: K(S) = a * S           (pure constant ratio K/S)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import curve_fit


@dataclass(frozen=True)
class HistoricalGateRow:
    run_id: str
    seq_len: int
    arm_id: str
    lineage: str
    checkpoint_sha12: str
    n_books: int
    nll_eval_tokens: int
    base_k: int
    base_c: int
    mean_k: float
    k_over_s: float
    is_adaptive: bool
    has_clamp: bool
    rerank_followers: tuple[int, ...]
    mean_delta_nll: float
    boot95_ci_lower: float | None
    boot95_ci_upper: float | None
    needle_correct: int | None
    needle_trials: int | None
    screening_pass: bool
    strict_pass: bool
    tpot_ms: float | None
    dense_tpot_ms: float | None
    peak_vram_mib: float | None
    dense_peak_vram_mib: float | None
    kv_cache_mib: float | None
    gpu_name: str
    speed_gen_tokens: int | None
    speed_repeats: int | None


def _classify_lineage(ckpt_path: str, run_rel: str) -> str:
    low = (ckpt_path + " " + run_rel).lower()
    if "arm8c" in low:
        return "arm8c_output_distill"
    if "arm8a" in low:
        return "arm8a_ranking_64k128k"
    if "stage3" in low:
        return "arm3_stage3_64k"
    if "stage0" in low:
        return "arm3_stage0_8k"
    return "other"


def extract_historical_gate_rows(repo_root: Path) -> list[HistoricalGateRow]:
    """Parse all verified Qwen3.5-9B `p8b_formal_gate_summary.json` files without modifying them."""
    rows: list[HistoricalGateRow] = []
    search_roots = [repo_root / "runs" / "phase8_modal", repo_root / "runs" / "phase8_lor_h100"]
    files = sorted(p for root in search_roots if root.is_dir() for p in root.rglob("p8b_formal_gate_summary.json"))

    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        cfg = d.get("config") or {}
        ckpt_info = d.get("checkpoint") or {}
        ckpt_path = str(ckpt_info.get("path", ""))
        ckpt_sha12 = str(ckpt_info.get("sha256", ""))[:12]
        ko = cfg.get("layer_k_override") or {}
        clamp = cfg.get("leader_rel_dist_clamp") or {}
        rerank = tuple(int(x) for x in (cfg.get("rerank_followers") or ()))
        gpu = str((d.get("model") or {}).get("gpu_name") or (d.get("environment") or {}).get("gpu_name") or "unknown")
        fa = [int(x) for x in (cfg.get("full_attention_layers") or [3, 7, 11, 15, 19, 23, 27, 31])]
        run_rel = str(p.parent.relative_to(repo_root / "runs"))
        lineage = _classify_lineage(ckpt_path, run_rel)

        for lkey, lres in (d.get("results_by_length") or {}).items():
            L = int(lkey)
            gate = (d.get("gates_by_length") or {}).get(lkey, {})
            nll_pair = (lres.get("paired_nll") or {}).get("pairwise_vs_reference") or {}
            ret_by = (lres.get("retrieval") or {}).get("by_arm") or {}
            spd_by = (lres.get("speed") or {}).get("by_arm") or {}
            dense_spd = spd_by.get("dense_native_bf16") or {}
            dense_ret = ret_by.get("dense_native_bf16") or {}
            dense_em_pct = dense_ret.get("em_pct")

            for arm_id, pstats in nll_pair.items():
                if arm_id == "dense_native_bf16":
                    continue
                bpd = pstats.get("book_level_paired_delta") or {}
                dnll = bpd.get("mean_delta")
                if dnll is None:
                    continue
                ci = bpd.get("book_cluster_bootstrap_ci95") or [None, None]
                ci_lo = float(ci[0]) if len(ci) >= 2 and ci[0] is not None else None
                ci_hi = float(ci[1]) if len(ci) >= 2 and ci[1] is not None else None
                rinfo = ret_by.get(arm_id) or {}
                sinfo = spd_by.get(arm_id) or {}
                ag = (gate.get("arm_gate_results") or {}).get(arm_id, {})
                arm_spec = next((a for a in (d.get("arms") or []) if a.get("arm_id") == arm_id), {})
                base_k = int(arm_spec.get("k_tokens") or 0)
                base_c = int(arm_spec.get("c_tokens") or 0)
                eff_k = {lid: int(ko.get(str(lid), base_k)) for lid in fa}
                mean_k = sum(eff_k.values()) / float(max(1, len(eff_k)))

                cand_em_pct = rinfo.get("em_pct")
                ret_ok = (
                    cand_em_pct is not None
                    and dense_em_pct is not None
                    and (float(dense_em_pct) - float(cand_em_pct)) <= 2.0 + 1e-9
                )
                screening_pass = bool(float(dnll) <= 0.03 + 1e-12 and ret_ok)
                strict_pass = bool(ag.get("passed"))

                rows.append(
                    HistoricalGateRow(
                        run_id=run_rel,
                        seq_len=L,
                        arm_id=arm_id,
                        lineage=lineage,
                        checkpoint_sha12=ckpt_sha12,
                        n_books=int(bpd.get("n_books") or 0),
                        nll_eval_tokens=int(cfg.get("nll_eval_tokens") or 32),
                        base_k=base_k,
                        base_c=base_c,
                        mean_k=round(mean_k, 2),
                        k_over_s=round(mean_k / float(L), 6),
                        is_adaptive=bool(ko),
                        has_clamp=bool(clamp),
                        rerank_followers=rerank,
                        mean_delta_nll=round(float(dnll), 6),
                        boot95_ci_lower=round(ci_lo, 6) if ci_lo is not None else None,
                        boot95_ci_upper=round(ci_hi, 6) if ci_hi is not None else None,
                        needle_correct=int(rinfo["correct"]) if "correct" in rinfo else None,
                        needle_trials=int(rinfo["n_trials"]) if "n_trials" in rinfo else None,
                        screening_pass=screening_pass,
                        strict_pass=strict_pass,
                        tpot_ms=(sinfo.get("tpot_ms") or {}).get("median"),
                        dense_tpot_ms=(dense_spd.get("tpot_ms") or {}).get("median"),
                        peak_vram_mib=sinfo.get("peak_vram_mib"),
                        dense_peak_vram_mib=dense_spd.get("peak_vram_mib"),
                        kv_cache_mib=sinfo.get("kv_cache_mib"),
                        gpu_name=gpu,
                        speed_gen_tokens=sinfo.get("gen_tokens"),
                        speed_repeats=sinfo.get("repeats"),
                    )
                )
    return rows


def fit_scaling_models(
    s_vals: np.ndarray,
    k_vals: np.ndarray,
    *,
    extrapolate_s: tuple[int, ...] = (262144, 524288),
) -> dict[str, dict[str, Any]]:
    """Fit H1–H6 scaling laws with residuals, R², AICc, LOOCV RMSE, and extrapolations."""
    s = np.asarray(s_vals, dtype=np.float64)
    k = np.asarray(k_vals, dtype=np.float64)
    n = len(s)
    if n < 3:
        raise ValueError("Need at least 3 context-length points to evaluate scaling models")

    models: dict[str, tuple[int, Any, Any]] = {
        "H1_constant": (
            1,
            lambda x, p: np.full_like(x, p[0], dtype=np.float64),
            lambda x, y: np.array([float(np.mean(y))]),
        ),
        "H2_log": (
            2,
            lambda x, p: p[0] * np.log2(x) + p[1],
            lambda x, y: np.polyfit(np.log2(x), y, 1),
        ),
        "H3_sqrt": (
            2,
            lambda x, p: p[0] * np.sqrt(x) + p[1],
            lambda x, y: np.polyfit(np.sqrt(x), y, 1),
        ),
        "H4_power": (
            2,
            lambda x, p: p[0] * np.power(x, p[1]),
            lambda x, y: _fit_power_law(x, y),
        ),
        "H5_linear": (
            2,
            lambda x, p: p[0] * x + p[1],
            lambda x, y: np.polyfit(x, y, 1),
        ),
        "H6_proportional": (
            1,
            lambda x, p: p[0] * x,
            lambda x, y: np.array([float(np.dot(x, y) / max(1e-12, float(np.dot(x, x))))]),
        ),
    }

    results: dict[str, dict[str, Any]] = {}
    ss_tot = float(np.sum((k - np.mean(k)) ** 2))
    for name, (n_params, predict_fn, fit_fn) in models.items():
        params = np.asarray(fit_fn(s, k), dtype=np.float64)
        pred = predict_fn(s, params)
        resid = k - pred
        sse = float(np.sum(resid**2))
        rmse = math.sqrt(sse / n)
        r2 = 1.0 - sse / max(ss_tot, 1e-12)
        # Small-sample Gaussian AICc includes residual variance parameter (k_eff = n_params + 1).
        # With n=4 and n_params=2, k_eff=3 => n - k_eff - 1 = 0, so AICc is undefined (None).
        k_eff = n_params + 1
        aic = n * math.log(max(sse / n, 1e-12)) + 2 * k_eff
        aicc = aic + (2 * k_eff * (k_eff + 1)) / (n - k_eff - 1) if n > k_eff + 1 else float("inf")

        # Leave-One-Out Cross-Validation (LOOCV) + forward-extrapolation error (hold out largest S)
        loocv_errs = []
        for i in range(n):
            mask = np.arange(n) != i
            if int(mask.sum()) >= n_params:
                p_loo = np.asarray(fit_fn(s[mask], k[mask]), dtype=np.float64)
                loocv_errs.append(float(k[i] - predict_fn(np.array([s[i]]), p_loo)[0]))
        loocv_rmse = math.sqrt(sum(e * e for e in loocv_errs) / max(1, len(loocv_errs)))

        # Forward extrapolation test: fit on first n-1 lengths, predict largest S
        p_fwd = np.asarray(fit_fn(s[:-1], k[:-1]), dtype=np.float64)
        fwd_pred = float(predict_fn(np.array([s[-1]]), p_fwd)[0])
        fwd_rel_err = (fwd_pred - float(k[-1])) / max(1e-12, float(k[-1]))

        extrap = {
            str(s_ext): round(float(predict_fn(np.array([float(s_ext)]), params)[0]), 1)
            for s_ext in extrapolate_s
        }
        extrap_ratio = {
            str(s_ext): round(float(predict_fn(np.array([float(s_ext)]), params)[0]) / float(s_ext), 4)
            for s_ext in extrapolate_s
        }
        results[name] = {
            "n_points": n,
            "n_params": n_params,
            "params": [round(float(x), 8) for x in params],
            "predictions": [round(float(x), 1) for x in pred],
            "residuals": [round(float(x), 1) for x in resid],
            "rmse_tokens": round(rmse, 2),
            "r2": round(r2, 6),
            "aic": round(aic, 3),
            "aicc": round(aicc, 3) if math.isfinite(aicc) else None,
            "loocv_rmse_tokens": round(loocv_rmse, 2),
            "forward_extrap_last_pred": round(fwd_pred, 1),
            "forward_extrap_last_actual": round(float(k[-1]), 1),
            "forward_extrap_rel_error": round(fwd_rel_err, 4),
            "unverified_extrapolated_k": extrap,
            "unverified_extrapolated_k_over_s": extrap_ratio,
        }
    return results


def _fit_power_law(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit K = a * S^alpha in log-log space then refine by nonlinear least squares on K."""
    log_x = np.log(x)
    log_y = np.log(np.maximum(y, 1.0))
    slope, intercept = np.polyfit(log_x, log_y, 1)
    p0 = [math.exp(float(intercept)), float(slope)]
    try:
        popt, _ = curve_fit(lambda t, a, alpha: a * np.power(t, alpha), x, y, p0=p0, maxfev=5000)
        return np.asarray(popt, dtype=np.float64)
    except Exception:
        return np.asarray(p0, dtype=np.float64)


def analyze_layer_oracle_amr(repo_root: Path) -> dict[str, Any]:
    """Analyze layer-wise Oracle AMR, concentration, recent mass, and knockout sensitivity from diag_root_cause_64k_128k.json."""
    diag_path = repo_root / "runs" / "phase8_lor_h100" / "diag_root_cause_64k_128k.json"
    if not diag_path.is_file():
        return {"available": False}
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {"available": True, "source": str(diag_path.relative_to(repo_root)), "cases": {}}
    for case_key, case in diag.items():
        knock = case.get("single_layer_dense_knockout") or {}
        oracle = case.get("oracle_mass_at_worst_step") or {}
        per_layer = {}
        for lid_str, om in sorted(oracle.items(), key=lambda kv: int(kv[0])):
            k_grid = []
            amr_grid = []
            for k_name, val in om.items():
                if k_name.startswith("oracle_amr_K"):
                    k_grid.append(int(k_name.replace("oracle_amr_K", "")))
                    amr_grid.append(float(val))
            order = np.argsort(k_grid)
            k_sorted = [k_grid[i] for i in order]
            amr_sorted = [amr_grid[i] for i in order]

            def _min_k_for_amr(target: float) -> int | None:
                for kv, av in zip(k_sorted, amr_sorted):
                    if av >= target:
                        return kv
                return None

            top5_mass = float(sum(om.get("top5_blk_mass") or []))
            per_layer[lid_str] = {
                "k_grid": k_sorted,
                "amr_grid": [round(x, 5) for x in amr_sorted],
                "min_k_amr_85": _min_k_for_amr(0.85),
                "min_k_amr_90": _min_k_for_amr(0.90),
                "min_k_amr_95": _min_k_for_amr(0.95),
                "top5_block_mass_sum": round(top5_mass, 5),
                "mass_recent_4k": om.get("mass_recent_4k"),
                "mass_sink_64": om.get("mass_sink_64"),
                "knockout_gain_dnll": (knock.get(lid_str) or {}).get("gain_vs_base"),
            }
        # Spearman rank correlation between AMR@8K deficit (1 - AMR@8K) and |knockout_gain|
        amr_def = []
        knock_abs = []
        for lid_str, info in per_layer.items():
            if info["knockout_gain_dnll"] is not None and 8192 in info["k_grid"]:
                idx8 = info["k_grid"].index(8192)
                amr_def.append(1.0 - info["amr_grid"][idx8])
                knock_abs.append(-float(info["knockout_gain_dnll"]))
        corr = None
        if len(amr_def) >= 4:
            from scipy.stats import spearmanr

            rho, pval = spearmanr(amr_def, knock_abs)
            corr = {"spearman_rho": round(float(rho), 4), "p_value": round(float(pval), 4), "n_layers": len(amr_def)}
        out["cases"][case_key] = {
            "per_layer": per_layer,
            "amr8k_deficit_vs_knockout_corr": corr,
        }
    return out


def run_r1_analysis(repo_root: Path, out_dir: Path) -> dict[str, Any]:
    """Execute complete R1 scaling analysis and emit JSON + self-contained Matplotlib figure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = extract_historical_gate_rows(repo_root)
    # Build matched no-clamp Uniform-K upper bounds for screening PASS (ΔNLL <= 0.03, EM drop <= 2pp)
    # and strict PASS (+ Boot95 CI upper <= 0.03), carefully separating exact bounds & failure brackets!
    lengths = sorted({r.seq_len for r in rows})
    brackets_uniform: dict[int, dict[str, Any]] = {}
    brackets_adaptive: dict[int, dict[str, Any]] = {}

    for L in lengths:
        u_rows = [r for r in rows if r.seq_len == L and not r.is_adaptive and not r.has_clamp]
        a_rows = [r for r in rows if r.seq_len == L and not r.has_clamp]

        def _bracket(sub: list[HistoricalGateRow]) -> dict[str, Any]:
            scr_pass = [r for r in sub if r.screening_pass]
            str_pass = [r for r in sub if r.strict_pass]
            scr_fail = [r for r in sub if not r.screening_pass]
            str_fail = [r for r in sub if not r.strict_pass]
            min_scr = min((r.mean_k for r in scr_pass), default=None)
            min_str = min((r.mean_k for r in str_pass), default=None)
            # Highest failing K below passing K (true continuous K_min lies in (max_fail_below, min_pass])
            max_scr_fail_below = max(
                (r.mean_k for r in scr_fail if min_scr is None or r.mean_k < min_scr), default=None
            )
            max_str_fail_below = max(
                (r.mean_k for r in str_fail if min_str is None or r.mean_k < min_str), default=None
            )
            return {
                "seq_len": L,
                "n_rows": len(sub),
                "n_books_set": sorted({r.n_books for r in sub}),
                "observed_min_k_screening_pass": min_scr,
                "highest_tested_k_screening_fail_below": max_scr_fail_below,
                "observed_min_k_strict_pass": min_str,
                "highest_tested_k_strict_fail_below": max_str_fail_below,
                "k_over_s_screening": round(min_scr / L, 5) if min_scr is not None else None,
                "k_over_s_strict": round(min_str / L, 5) if min_str is not None else None,
            }

        brackets_uniform[L] = _bracket(u_rows)
        brackets_adaptive[L] = _bracket(a_rows)

    # Fit models on:
    # (1) Uniform-K observed screening-PASS upper bounds (all 4 lengths: 16K, 32K, 64K, 128K)
    u_scr_s = np.array([L for L in lengths if brackets_uniform[L]["observed_min_k_screening_pass"] is not None], dtype=float)
    u_scr_k = np.array([brackets_uniform[L]["observed_min_k_screening_pass"] for L in u_scr_s], dtype=float)
    fits_uniform_screening = fit_scaling_models(u_scr_s, u_scr_k)

    # (2) Uniform-K interval midpoint estimate of continuous K_min (accounting for discrete grid censoring!)
    # Note: at 16K, K=1024 was tested in p8b_16k_32k_ablation (4 books: dNLL=+0.0124) while formal 9-book lowest tested was 2048.
    u_mid_k = []
    for L in u_scr_s:
        b = brackets_uniform[int(L)]
        hi = float(b["observed_min_k_screening_pass"])
        lo = float(b["highest_tested_k_screening_fail_below"]) if b["highest_tested_k_screening_fail_below"] is not None else hi * 0.5
        u_mid_k.append(0.5 * (lo + hi))
    fits_uniform_midpoint = fit_scaling_models(u_scr_s, np.array(u_mid_k, dtype=float))

    # (3) Best-Known (including Adaptive) observed screening-PASS mean_K across all 4 lengths
    a_scr_s = np.array([L for L in lengths if brackets_adaptive[L]["observed_min_k_screening_pass"] is not None], dtype=float)
    a_scr_k = np.array([brackets_adaptive[L]["observed_min_k_screening_pass"] for L in a_scr_s], dtype=float)
    fits_adaptive_screening = fit_scaling_models(a_scr_s, a_scr_k)

    # (4) Uniform-K Strict PASS across 3 strict-verified lengths (16K, 32K, 64K — 128K strict not yet achieved!)
    u_str_s = np.array([L for L in lengths if brackets_uniform[L]["observed_min_k_strict_pass"] is not None], dtype=float)
    u_str_k = np.array([brackets_uniform[L]["observed_min_k_strict_pass"] for L in u_str_s], dtype=float)
    fits_uniform_strict_3pt = fit_scaling_models(u_str_s, u_str_k) if len(u_str_s) >= 3 else {}

    layer_amr = analyze_layer_oracle_amr(repo_root)

    # Plot self-contained 2-panel scientific figure if matplotlib is available in this interpreter
    try:
        import matplotlib  # noqa: F401
        _plot_r1_figure(
            fig_dir / "r1_scaling_law_and_layer_amr.png",
            rows=rows,
            brackets_uniform=brackets_uniform,
            brackets_adaptive=brackets_adaptive,
            fits_uniform_screening=fits_uniform_screening,
            fits_adaptive_screening=fits_adaptive_screening,
            layer_amr=layer_amr,
        )
    except ImportError:
        pass

    payload = {
        "schema": "hhsa_r1_scaling_analysis_v1",
        "model": "Qwen/Qwen3.5-9B-Base (pinned 68c46c4b)",
        "dataset": "pg19_long_v1/dev.jsonl (9 books @ 16K/32K/64K; 4 books @ 128K — sample-size confound noted)",
        "n_historical_rows": len(rows),
        "caveats": [
            "Only 4 context lengths (16K, 32K, 64K, 128K) exist; 128K uses n=4 books vs n=9 books at 16K–64K.",
            "Different checkpoint lineages (stage0 @ 16K/32K, stage3/arm8a @ 64K, arm8a/arm8c @ 128K) confound pure S-scaling.",
            "Tested K grid is coarse (powers of 2 / 2K steps); observed_min_k is an UPPER BOUND on continuous K_min(S).",
            "128K strict PASS (CI95 upper <= 0.03) is NOT YET ACHIEVED (best CI95 upper = +0.03395 at K=32,768).",
            "All 256K and 512K numbers are UNVERIFIED EXTRAPOLATIONS, not measurements.",
        ],
        "brackets_uniform_no_clamp": {str(k): v for k, v in brackets_uniform.items()},
        "brackets_best_incl_adaptive_no_clamp": {str(k): v for k, v in brackets_adaptive.items()},
        "fits_uniform_screening_upper_bound": fits_uniform_screening,
        "fits_uniform_screening_interval_midpoint": fits_uniform_midpoint,
        "fits_best_incl_adaptive_screening": fits_adaptive_screening,
        "fits_uniform_strict_3pt_16k_64k": fits_uniform_strict_3pt,
        "layer_oracle_amr_and_knockout": layer_amr,
        "historical_rows": [asdict(r) for r in rows],
    }
    (out_dir / "r1_scaling_analysis.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _plot_r1_figure(
    out_path: Path,
    *,
    rows: list[HistoricalGateRow],
    brackets_uniform: dict[int, dict[str, Any]],
    brackets_adaptive: dict[int, dict[str, Any]],
    fits_uniform_screening: dict[str, dict[str, Any]],
    fits_adaptive_screening: dict[str, dict[str, Any]],
    layer_amr: dict[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)

    # Panel A: Context Length S vs Minimum Passing K (Uniform & Adaptive) + Model Fits & Censoring Brackets
    ax = axes[0]
    s_dense = np.linspace(16384, 262144, 250)
    s_obs = np.array([16384, 32768, 65536, 131072], dtype=float)

    # Plot censoring interval bars for Uniform screening PASS: [highest_fail, lowest_pass]
    u_hi = [brackets_uniform[int(L)]["observed_min_k_screening_pass"] for L in s_obs]
    u_lo = [brackets_uniform[int(L)]["highest_tested_k_screening_fail_below"] or 0 for L in s_obs]
    for L, lo, hi in zip(s_obs, u_lo, u_hi):
        if hi is not None:
            ax.plot([L / 1024, L / 1024], [lo / 1024, hi / 1024], color="#1f77b4", lw=3.0, alpha=0.45)
    ax.scatter(s_obs / 1024, [x / 1024 for x in u_hi], color="#1f77b4", s=75, zorder=5, label="Uniform K: observed min Screening PASS (upper bound)")

    # Plot Strict PASS points (16K, 32K, 64K Uniform; 64K Adaptive)
    str_u_s = [L for L in s_obs if brackets_uniform[int(L)]["observed_min_k_strict_pass"] is not None]
    str_u_k = [brackets_uniform[int(L)]["observed_min_k_strict_pass"] for L in str_u_s]
    ax.scatter([x / 1024 for x in str_u_s], [y / 1024 for y in str_u_k], marker="D", facecolors="none", edgecolors="#d62728", s=110, lw=2.0, zorder=6, label="Uniform K: verified Strict PASS (16K–64K; 128K unmet)")

    a_hi = [brackets_adaptive[int(L)]["observed_min_k_screening_pass"] for L in s_obs]
    ax.scatter(s_obs / 1024, [x / 1024 for x in a_hi], marker="^", color="#2ca02c", s=85, zorder=6, label="Best incl. Manual Adaptive mean K (64K Strict=10.2K, 128K Screen=24.6K)")

    # Plot H2 (log), H3 (sqrt), H4 (power), H5 (linear) on Uniform Screening
    p_log = fits_uniform_screening["H2_log"]["params"]
    p_sqrt = fits_uniform_screening["H3_sqrt"]["params"]
    p_pow = fits_uniform_screening["H4_power"]["params"]
    p_lin = fits_uniform_screening["H5_linear"]["params"]
    ax.plot(s_dense / 1024, (p_log[0] * np.log2(s_dense) + p_log[1]) / 1024, "--", color="#9467bd", lw=1.4, label=f"H2 Log (R²={fits_uniform_screening['H2_log']['r2']:.3f})")
    ax.plot(s_dense / 1024, (p_sqrt[0] * np.sqrt(s_dense) + p_sqrt[1]) / 1024, "-.", color="#ff7f0e", lw=1.6, label=f"H3 Sqrt (R²={fits_uniform_screening['H3_sqrt']['r2']:.3f})")
    ax.plot(s_dense / 1024, (p_pow[0] * np.power(s_dense, p_pow[1])) / 1024, "-", color="#1f77b4", lw=1.8, label=f"H4 Power S^{p_pow[1]:.2f} (R²={fits_uniform_screening['H4_power']['r2']:.3f})")
    ax.plot(s_dense / 1024, (p_lin[0] * s_dense + p_lin[1]) / 1024, ":", color="#7f7f7f", lw=1.6, label=f"H5 Linear (R²={fits_uniform_screening['H5_linear']['r2']:.3f})")

    ax.axvspan(131.072, 262.144, color="#eeeeee", alpha=0.65)
    ax.text(196, 56, "Unverified\nExtrapolation\n(>128K)", ha="center", va="center", fontsize=8.5, color="#555555", style="italic")
    ax.set_xlabel("Context Length S (K tokens)")
    ax.set_ylabel("Minimum Passing Token Budget K (K tokens)")
    ax.set_title("R1-A: Qwen3.5-9B Attention Budget Scaling vs Context Length\n(PG-19 dev: n=9 books @16K–64K, n=4 @128K; vertical bars = grid censoring)")
    ax.set_xlim(8, 268)
    ax.set_ylim(0, 72)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper left")

    # Panel B: Layer-wise Oracle AMR@8K & Single-Layer Dense Knockout Sensitivity (64K book001 vs 128K book002)
    ax2 = axes[1]
    cases = layer_amr.get("cases") or {}
    layers = [3, 7, 11, 15, 19, 23, 27, 31]
    x = np.arange(len(layers))
    w = 0.36
    b64 = cases.get("book001_64k", {}).get("per_layer", {})
    b128 = cases.get("book002_128k", {}).get("per_layer", {})
    amr64 = [b64[str(l)]["amr_grid"][b64[str(l)]["k_grid"].index(8192)] for l in layers] if b64 else [0] * 8
    amr128 = [b128[str(l)]["amr_grid"][b128[str(l)]["k_grid"].index(8192)] for l in layers] if b128 else [0] * 8
    ko64 = [-float(b64[str(l)]["knockout_gain_dnll"] or 0.0) for l in layers] if b64 else [0] * 8
    ko128 = [-float(b128[str(l)]["knockout_gain_dnll"] or 0.0) for l in layers] if b128 else [0] * 8

    ax2.bar(x - w / 2, amr64, width=w, color="#4c78a8", alpha=0.82, label="Oracle AMR@8K (64K book001)")
    ax2.bar(x + w / 2, amr128, width=w, color="#72b7b2", alpha=0.82, label="Oracle AMR@8K (128K book002)")
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel("Oracle Attention Mass Recall at K=8,192 (fraction)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"L{l}" for l in layers])
    ax2.set_xlabel("Qwen3.5-9B Full-Attention Layer Index (8 of 32 layers)")
    ax2.grid(True, axis="y", alpha=0.3)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, ko64, "o-", color="#d62728", lw=2.0, label="Knockout ΔNLL Relief (64K book001)")
    ax2_r.plot(x, ko128, "s--", color="#ff7f0e", lw=2.0, label="Knockout ΔNLL Relief (128K book002)")
    ax2_r.set_ylabel("Single-Layer Dense Knockout ΔNLL Relief (nats/tok, higher = more critical)")
    ax2_r.set_ylim(-0.02, 0.46)
    ax2.set_title("R1-B: Why AMR Alone Fails Layer Allocation\n(L31 has lowest AMR@8K=0.521 yet near-zero knockout relief; L7/L11/L27 dominate)")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    out = root / "runs" / "research_phase_20261221"
    res = run_r1_analysis(root, out)
    print(json.dumps({
        "n_rows": res["n_historical_rows"],
        "brackets_uniform": res["brackets_uniform_no_clamp"],
        "brackets_adaptive": res["brackets_best_incl_adaptive_no_clamp"],
        "fits_uniform_screening": {k: {kk: v[kk] for kk in ("params", "r2", "rmse_tokens", "loocv_rmse_tokens", "forward_extrap_rel_error", "unverified_extrapolated_k")} for k, v in res["fits_uniform_screening_upper_bound"].items()},
        "fits_adaptive_screening": {k: {kk: v[kk] for kk in ("params", "r2", "rmse_tokens", "loocv_rmse_tokens", "forward_extrap_rel_error", "unverified_extrapolated_k")} for k, v in res["fits_best_incl_adaptive_screening"].items()},
    }, indent=2))
