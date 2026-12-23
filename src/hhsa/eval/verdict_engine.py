"""Authoritative Canonical Verdict Engine for Universal HHSA (Request Y P0-3).

Enforces ONE single canonical quality & retrieval verdict evaluator used across:
- Per-arm JSON records
- Aggregate JSON summaries
- Atomic experiment ledgers
- Markdown report tables (rendered directly from canonical JSON, zero hand-typed drift)
- Final outcomes

Strict Unchanged Acceptance Criteria:
- Quality non-inferiority:
    * mean_delta_nll <= +0.03
    * paired_bootstrap_ci95_upper <= +0.03
    * Frozen backbone weights
- Retrieval non-inferiority (evaluated & reported SEPARATELY):
    * delta_pp >= -2.0 percentage points (degradation <= 2.0 pp)
- Missing/invalid required metrics MUST yield "INCONCLUSIVE" (NEVER sentinel floats like 99.0).
- Explicit 8-way status vocabulary:
    IMPLEMENTED | CPU_VERIFIED | GPU_VERIFIED | SCREENING_PASS | FORMAL_PASS | FAIL | INCONCLUSIVE | NOT_RUN
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

VALID_VERDICTS: tuple[str, ...] = (
    "IMPLEMENTED",
    "CPU_VERIFIED",
    "GPU_VERIFIED",
    "SCREENING_PASS",
    "FORMAL_PASS",
    "FAIL",
    "INCONCLUSIVE",
    "NOT_RUN",
)

STRICT_MEAN_DELTA_NLL_MAX: float = 0.03
STRICT_CI95_UPPER_MAX: float = 0.03
STRICT_RETRIEVAL_MAX_DEGRADATION_PP: float = 2.0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class AuditTimestamps:
    """Four distinct audit timestamps required by Request Y P0-3."""

    experiment_completed_at_utc: str | None = None
    gpu_shutdown_at_utc: str | None = None
    artifacts_preserved_at_utc: str | None = None
    final_billing_audited_at_utc: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def deterministic_paired_bootstrap_ci(
    values: Sequence[float],
    *,
    num_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Deterministic paired bootstrap 95% CI over per-document values."""
    n = len(values)
    if n == 0:
        raise ValueError("Cannot compute bootstrap CI on empty sequence.")
    vals = [float(x) for x in values]
    if any(not math.isfinite(x) for x in vals):
        raise ValueError("Non-finite value passed to bootstrap CI.")
    if n == 1:
        v = vals[0]
        return {"mean": round(v, 6), "ci_low": round(v, 6), "ci_high": round(v, 6), "n": 1, "seed": seed, "resamples": num_resamples}
    rng = random.Random(int(seed))
    means: list[float] = []
    for _ in range(int(num_resamples)):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo_idx = max(0, min(num_resamples - 1, int(math.floor((alpha / 2.0) * num_resamples))))
    hi_idx = max(0, min(num_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * num_resamples)) - 1))
    return {
        "mean": round(sum(vals) / n, 6),
        "ci_low": round(means[lo_idx], 6),
        "ci_high": round(means[hi_idx], 6),
        "n": n,
        "seed": int(seed),
        "resamples": int(num_resamples),
    }


def deterministic_stratified_bootstrap_ci(
    records: Sequence[Mapping[str, Any]],
    *,
    strata_key: str = "language",
    value_key: str = "delta_nll",
    num_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Stratified bootstrap CI resampling within each language/domain stratum."""
    by_stratum: dict[str, list[float]] = {}
    for rec in records:
        st = str(rec.get(strata_key, "unknown"))
        v = rec.get(value_key)
        if not _is_finite_number(v):
            raise ValueError(f"Non-finite {value_key} in stratum {st}")
        by_stratum.setdefault(st, []).append(float(v))
    if not by_stratum:
        raise ValueError("No records for stratified bootstrap.")
    strata_names = sorted(by_stratum.keys())
    total_n = sum(len(by_stratum[s]) for s in strata_names)
    rng = random.Random(int(seed))
    means: list[float] = []
    for _ in range(int(num_resamples)):
        tot = 0.0
        for st in strata_names:
            arr = by_stratum[st]
            m = len(arr)
            for _ in range(m):
                tot += arr[rng.randrange(m)]
        means.append(tot / total_n)
    means.sort()
    lo_idx = max(0, min(num_resamples - 1, int(math.floor((alpha / 2.0) * num_resamples))))
    hi_idx = max(0, min(num_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * num_resamples)) - 1))
    return {
        "strata_key": strata_key,
        "strata_counts": {s: len(by_stratum[s]) for s in strata_names},
        "ci_low": round(means[lo_idx], 6),
        "ci_high": round(means[hi_idx], 6),
        "seed": int(seed),
        "resamples": int(num_resamples),
    }


def evaluate_quality_verdict(
    *,
    mean_delta_nll: Any,
    ci95_upper: Any,
    num_docs: int | None = None,
    is_dev_screening: bool = True,
    is_sealed_formal_test: bool = False,
    frozen_backbone: bool = True,
    execution_path_matched: bool = True,
    mean_threshold: float = STRICT_MEAN_DELTA_NLL_MAX,
    ci_upper_threshold: float = STRICT_CI95_UPPER_MAX,
) -> dict[str, Any]:
    """Single canonical quality verdict function (Request Y P0-3).

    NEVER substitutes sentinel numeric values for missing metrics.
    Returns INCONCLUSIVE whenever required evidence is absent, non-finite, or
    execution-path/backbone preconditions are violated.
    """
    missing: list[str] = []
    if not _is_finite_number(mean_delta_nll):
        missing.append("mean_delta_nll")
    if not _is_finite_number(ci95_upper):
        missing.append("ci95_upper")
    if num_docs is None or int(num_docs) <= 0:
        missing.append("num_docs")

    if missing:
        return {
            "schema": "hhsa_canonical_quality_verdict_v1",
            "verdict": "INCONCLUSIVE",
            "strict_mean_pass": None,
            "strict_ci_upper_pass": None,
            "strict_quality_gate_pass": None,
            "mean_delta_nll": None if not _is_finite_number(mean_delta_nll) else round(float(mean_delta_nll), 6),
            "ci95_upper": None if not _is_finite_number(ci95_upper) else round(float(ci95_upper), 6),
            "thresholds": {"mean_max": mean_threshold, "ci95_upper_max": ci_upper_threshold},
            "reasons": [f"missing_or_non_finite_required_fields:{','.join(missing)}"],
        }

    if not frozen_backbone:
        return {
            "schema": "hhsa_canonical_quality_verdict_v1",
            "verdict": "FAIL",
            "strict_mean_pass": False,
            "strict_ci_upper_pass": False,
            "strict_quality_gate_pass": False,
            "mean_delta_nll": round(float(mean_delta_nll), 6),
            "ci95_upper": round(float(ci95_upper), 6),
            "thresholds": {"mean_max": mean_threshold, "ci95_upper_max": ci_upper_threshold},
            "reasons": ["backbone_not_frozen"],
        }

    if not execution_path_matched:
        return {
            "schema": "hhsa_canonical_quality_verdict_v1",
            "verdict": "INCONCLUSIVE",
            "strict_mean_pass": bool(float(mean_delta_nll) <= mean_threshold),
            "strict_ci_upper_pass": bool(float(ci95_upper) <= ci_upper_threshold),
            "strict_quality_gate_pass": False,
            "mean_delta_nll": round(float(mean_delta_nll), 6),
            "ci95_upper": round(float(ci95_upper), 6),
            "thresholds": {"mean_max": mean_threshold, "ci95_upper_max": ci_upper_threshold},
            "reasons": ["execution_path_or_checkpoint_mismatch"],
        }

    m = float(mean_delta_nll)
    u = float(ci95_upper)
    mean_ok = bool(m <= mean_threshold)
    ci_ok = bool(u <= ci_upper_threshold)
    both_ok = bool(mean_ok and ci_ok)

    reasons: list[str] = []
    if not mean_ok:
        reasons.append(f"mean_delta_nll={m:+.6f} exceeds +{mean_threshold:.3f}")
    if not ci_ok:
        reasons.append(f"ci95_upper={u:+.6f} exceeds +{ci_upper_threshold:.3f}")

    if not both_ok:
        verdict = "FAIL"
    elif is_sealed_formal_test and not is_dev_screening and int(num_docs) >= 20:
        verdict = "FORMAL_PASS"
        reasons.append("sealed_formal_test_strict_003_pass")
    else:
        verdict = "SCREENING_PASS"
        if is_dev_screening:
            reasons.append("dev_screening_strict_003_pass_not_sealed_formal_confirmation")
        elif int(num_docs) < 20:
            reasons.append(f"small_sample_n={int(num_docs)}_screening_only")

    return {
        "schema": "hhsa_canonical_quality_verdict_v1",
        "verdict": verdict,
        "strict_mean_pass": mean_ok,
        "strict_ci_upper_pass": ci_ok,
        "strict_quality_gate_pass": both_ok,
        "mean_delta_nll": round(m, 6),
        "ci95_upper": round(u, 6),
        "num_docs": int(num_docs),
        "thresholds": {"mean_max": mean_threshold, "ci95_upper_max": ci_upper_threshold},
        "reasons": reasons,
    }


def evaluate_retrieval_verdict(
    *,
    dense_accuracy_pct: Any,
    hhsa_accuracy_pct: Any,
    num_independent_docs: int | None = None,
    chat_template_audited: bool = False,
    is_exploratory: bool = True,
    max_degradation_pp: float = STRICT_RETRIEVAL_MAX_DEGRADATION_PP,
) -> dict[str, Any]:
    """Separate canonical retrieval verdict (never conflated with NLL verdict)."""
    if not _is_finite_number(dense_accuracy_pct) or not _is_finite_number(hhsa_accuracy_pct):
        return {
            "schema": "hhsa_canonical_retrieval_verdict_v1",
            "verdict": "INCONCLUSIVE",
            "delta_pp": None,
            "strict_2pp_pass": None,
            "reasons": ["missing_retrieval_accuracy_metrics"],
        }
    d_acc = float(dense_accuracy_pct)
    h_acc = float(hhsa_accuracy_pct)
    delta_pp = round(h_acc - d_acc, 4)
    passes = bool(delta_pp >= -abs(max_degradation_pp))
    reasons: list[str] = []
    if not chat_template_audited:
        reasons.append("chat_template_or_scoring_not_audited")
    if d_acc < 50.0:
        reasons.append(f"low_dense_baseline_accuracy={d_acc:.1f}pct_exploratory_only")
    if not passes:
        verdict = "FAIL"
        reasons.append(f"degradation={delta_pp:+.2f}pp exceeds -{abs(max_degradation_pp):.1f}pp")
    elif not chat_template_audited or is_exploratory or (num_independent_docs or 0) < 20 or d_acc < 50.0:
        verdict = "INCONCLUSIVE" if (not chat_template_audited or d_acc < 50.0) else "SCREENING_PASS"
    else:
        verdict = "FORMAL_PASS"
    return {
        "schema": "hhsa_canonical_retrieval_verdict_v1",
        "verdict": verdict,
        "dense_accuracy_pct": round(d_acc, 4),
        "hhsa_accuracy_pct": round(h_acc, 4),
        "delta_pp": delta_pp,
        "strict_2pp_pass": passes,
        "num_independent_docs": num_independent_docs,
        "chat_template_audited": bool(chat_template_audited),
        "reasons": reasons,
    }


def recompute_multilingual_verdict_from_raw_docs(
    per_document: Sequence[Mapping[str, Any]],
    *,
    expected_paired_doc_ids: Sequence[str] | None = None,
    expected_languages: Sequence[str] = ("en", "ja"),
    seed: int = 42,
    num_resamples: int = 10_000,
    is_dev_screening: bool = True,
    is_sealed_formal_test: bool = False,
    execution_path_matched: bool = True,
) -> dict[str, Any]:
    """Independently recompute every aggregate statistic & canonical verdict from raw per-doc records."""
    if not per_document:
        return {
            "schema": "hhsa_recomputed_multilingual_summary_v1",
            "verdict": evaluate_quality_verdict(mean_delta_nll=None, ci95_upper=None, num_docs=0),
            "audit_checks": {"non_empty": False},
        }

    doc_ids = [str(r.get("doc_id", "")) for r in per_document]
    langs = [str(r.get("language", "unknown")) for r in per_document]
    lang_counts: dict[str, int] = {}
    for lg in langs:
        lang_counts[lg] = lang_counts.get(lg, 0) + 1

    dnlls = [float(r["delta_nll"]) for r in per_document if _is_finite_number(r.get("delta_nll"))]
    if len(dnlls) != len(per_document):
        return {
            "schema": "hhsa_recomputed_multilingual_summary_v1",
            "verdict": evaluate_quality_verdict(mean_delta_nll=None, ci95_upper=None, num_docs=len(per_document)),
            "audit_checks": {"all_delta_nll_finite": False},
        }

    paired_ci = deterministic_paired_bootstrap_ci(dnlls, num_resamples=num_resamples, seed=seed)
    strat_ci = deterministic_stratified_bootstrap_ci(per_document, strata_key="language", value_key="delta_nll", num_resamples=num_resamples, seed=seed)

    # Leave-one-document-out sensitivity
    lodo: dict[str, dict[str, Any]] = {}
    if len(dnlls) >= 2:
        for i, rec in enumerate(per_document):
            sub = [dnlls[j] for j in range(len(dnlls)) if j != i]
            sub_ci = deterministic_paired_bootstrap_ci(sub, num_resamples=2000, seed=seed)
            lodo[str(rec.get("doc_id", f"doc_{i}"))] = {
                "mean_without_doc": sub_ci["mean"],
                "ci95_high_without_doc": sub_ci["ci_high"],
            }

    sorted_dnlls = sorted(dnlls)
    n = len(sorted_dnlls)
    median_dnll = sorted_dnlls[n // 2] if n % 2 == 1 else 0.5 * (sorted_dnlls[n // 2 - 1] + sorted_dnlls[n // 2])
    p90_idx = min(n - 1, int(math.ceil(0.90 * n)) - 1)
    worst_dnll = sorted_dnlls[-1]

    # Target token hashes check
    target_hashes = [r.get("target_token_sha256") for r in per_document]
    has_all_target_hashes = all(isinstance(h, str) and len(h) == 64 for h in target_hashes)

    # Language balance & paired ID verification
    balanced = len({lang_counts.get(lg, 0) for lg in expected_languages}) == 1 and all(
        lang_counts.get(lg, 0) > 0 for lg in expected_languages
    )
    paired_ids_match = True if expected_paired_doc_ids is None else (set(doc_ids) == set(expected_paired_doc_ids) and len(doc_ids) == len(expected_paired_doc_ids))

    # Per-domain breakdown
    by_domain: dict[str, dict[str, Any]] = {}
    dom_groups: dict[str, list[float]] = {}
    for r in per_document:
        dm = str(r.get("domain", "unknown"))
        dom_groups.setdefault(dm, []).append(float(r["delta_nll"]))
    for dm, arr in sorted(dom_groups.items()):
        by_domain[dm] = {
            "count": len(arr),
            "mean_delta_nll": round(sum(arr) / len(arr), 6),
            "worst_delta_nll": round(max(arr), 6),
        }

    # Optional KL / top-1 aggregates
    kls = [float(r["output_kl_vs_ref"]) for r in per_document if _is_finite_number(r.get("output_kl_vs_ref"))]
    top1s = [float(r["top1_agreement"]) for r in per_document if _is_finite_number(r.get("top1_agreement"))]

    verdict = evaluate_quality_verdict(
        mean_delta_nll=paired_ci["mean"],
        ci95_upper=paired_ci["ci_high"],
        num_docs=n,
        is_dev_screening=is_dev_screening,
        is_sealed_formal_test=is_sealed_formal_test,
        frozen_backbone=True,
        execution_path_matched=execution_path_matched,
    )

    canonical_digest = hashlib.sha256(
        json.dumps({"doc_ids": doc_ids, "dnlls": [round(x, 6) for x in dnlls], "seed": seed}, sort_keys=True).encode()
    ).hexdigest()

    return {
        "schema": "hhsa_recomputed_multilingual_summary_v1",
        "num_docs": n,
        "language_counts": lang_counts,
        "doc_ids": doc_ids,
        "mean_delta_nll": paired_ci["mean"],
        "median_delta_nll": round(median_dnll, 6),
        "p90_delta_nll": round(sorted_dnlls[p90_idx], 6),
        "worst_doc_delta_nll": round(worst_dnll, 6),
        "paired_bootstrap_95ci": paired_ci,
        "stratified_bootstrap_95ci": strat_ci,
        "leave_one_document_out": lodo,
        "by_domain": by_domain,
        "mean_output_kl": round(sum(kls) / len(kls), 6) if kls else None,
        "mean_top1_agreement": round(sum(top1s) / len(top1s), 6) if top1s else None,
        "verdict": verdict,
        "audit_checks": {
            "non_empty": True,
            "all_delta_nll_finite": True,
            "unique_doc_ids": len(set(doc_ids)) == len(doc_ids),
            "language_balanced": balanced,
            "paired_doc_ids_match": paired_ids_match,
            "all_target_token_sha256_present": has_all_target_hashes,
            "canonical_recomputation_sha256": canonical_digest,
        },
    }


def render_canonical_verdict_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render a Markdown verdict table directly from canonical verdict JSON entries."""
    lines = [
        "| Arm / Workstream | Context `S` | Docs | Mean ΔNLL | 95% CI | Worst Doc | Formal TPOT (`ms`) | Verdict |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for r in rows:
        name = str(r.get("name", ""))
        sl = r.get("seq_len", "—")
        nd = r.get("num_docs", "—")
        v = r.get("verdict_obj", {})
        m = v.get("mean_delta_nll")
        m_str = f"{m:+.5f}" if _is_finite_number(m) else "—"
        ci_lo = r.get("ci_low")
        ci_hi = v.get("ci95_upper")
        ci_str = f"[{ci_lo:+.5f}, {ci_hi:+.5f}]" if (_is_finite_number(ci_lo) and _is_finite_number(ci_hi)) else "—"
        w = r.get("worst_doc_delta_nll")
        w_str = f"{w:+.5f}" if _is_finite_number(w) else "—"
        tpot = r.get("tpot_ms")
        t_str = f"{tpot:.3f}" if _is_finite_number(tpot) else "—"
        ver = str(v.get("verdict", r.get("verdict", "INCONCLUSIVE")))
        lines.append(f"| {name} | {sl} | {nd} | {m_str} | {ci_str} | {w_str} | {t_str} | `{ver}` |")
    return "\n".join(lines) + "\n"
