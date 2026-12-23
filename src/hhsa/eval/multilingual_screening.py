"""Request T Section 4 & Section 7 — Stratified Multilingual Evaluation, Paired Bootstrap & Selection-Ratio Analysis.

Eliminates `dev_screening_docs[:8]` (which produced 7 JA / 1 EN bias!) by enforcing:
  - Deterministic pre-registered stratified document selection (`8 EN + 8 JA` full or `4 EN + 4 JA` min budget)
    covering literature (`en_long_book`, `ja_literature`) AND technical/wiki/dialogue domains (`en_technical_pdf`,
    `ja_technical_pdf`, `ja_parliamentary_dialogue`, `en_wikipedia`, `ja_wikipedia`).
  - Complete statistical reporting:
      * Per-document NLL & ΔNLL
      * Language-level mean (`en`, `ja`)
      * Domain-level mean
      * Macro mean across languages
      * Paired document bootstrap 95% CI (1,000 deterministic resamples, seed=42)
      * Worst-document degradation (`max ΔNLL`)
      * Effective evaluation token count (`effective_eval_tokens`)
      * Strict separation of `short_tail_smoke` (<64 eval tokens) vs `formal_screening` (>=64 eval tokens)!
  - Dual reporting of raw `K` AND selection ratio `K/S` (`50%, 25%, 12.5%, 6.25%`) across context lengths (`2K / 8K / 32K`).
"""

from __future__ import annotations

import gzip
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch


def select_stratified_multilingual_records(
    jsonl_gz_path: Path,
    *,
    per_language_count: int = 8,
    min_gemma4_tokens: int = 2048,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Pre-registered deterministic stratified EN/JA sampler across literature & technical domains (NEVER cherry-picked!)."""
    if "test.jsonl" in str(jsonl_gz_path):
        raise PermissionError("Refusing to read sealed test.jsonl!")
    by_lang_domain: dict[str, dict[str, list[dict[str, Any]]]] = {
        "en": defaultdict(list),
        "ja": defaultdict(list),
    }
    with gzip.open(jsonl_gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            lg = str(row.get("language", ""))
            if lg not in by_lang_domain:
                continue
            if int(row.get("tokens_gemma4", 0)) < min_gemma4_tokens:
                continue
            by_lang_domain[lg][str(row.get("domain", "unknown"))].append(row)

    selected: list[dict[str, Any]] = []
    # Deterministic domain round-robin order prioritizing literature + technical PDF + dialogue + wiki
    pref_domains = {
        "en": ("en_long_book", "en_technical_pdf", "en_wikipedia", "en_fineweb_edu", "technical_qa"),
        "ja": ("ja_literature", "ja_technical_pdf", "ja_parliamentary_dialogue", "ja_wikipedia"),
    }
    # Interleave EN and JA deterministically (round-robin!) so NO consumer can ever accidentally get EN-only!
    picked_by_lang: dict[str, list[dict[str, Any]]] = {}
    for lg in ("en", "ja"):
        rng = random.Random(seed + (0 if lg == "en" else 17))
        dom_buckets = by_lang_domain[lg]
        for b in dom_buckets.values():
            b.sort(key=lambda r: str(r.get("doc_id", "")))
            rng.shuffle(b)
        ordered_doms = [d for d in pref_domains[lg] if d in dom_buckets] + sorted(
            d for d in dom_buckets if d not in pref_domains[lg]
        )
        ptrs = {d: 0 for d in ordered_doms}
        picked_lg: list[dict[str, Any]] = []
        while len(picked_lg) < per_language_count:
            progressed = False
            for d in ordered_doms:
                if len(picked_lg) >= per_language_count:
                    break
                if ptrs[d] < len(dom_buckets[d]):
                    picked_lg.append(dom_buckets[d][ptrs[d]])
                    ptrs[d] += 1
                    progressed = True
            if not progressed:
                break
        picked_by_lang[lg] = picked_lg

    max_len = max((len(v) for v in picked_by_lang.values()), default=0)
    for idx_i in range(max_len):
        for lg in ("en", "ja"):
            if idx_i < len(picked_by_lang[lg]):
                selected.append(picked_by_lang[lg][idx_i])
    return selected


def assert_stratified_language_balance(
    docs: Sequence[Mapping[str, Any]],
    *,
    expected_per_language: Mapping[str, int],
    context_label: str = "eval",
) -> dict[str, int]:
    """Fail-closed pre-evaluation guard asserting exact expected EN/JA document counts (abolishes accidental [:N] bias!)."""
    counts: dict[str, int] = {}
    for d in docs:
        lg = str(d.get("language", "unknown"))
        counts[lg] = counts.get(lg, 0) + 1
    for lg, req_n in expected_per_language.items():
        got = counts.get(lg, 0)
        if got != int(req_n):
            raise ValueError(
                f"[{context_label}] Stratified language balance violation: expected {lg}={req_n}, got {got} (full counts={counts})"
            )
    return counts


def select_stratified_subset(
    docs: Sequence[Mapping[str, Any]],
    *,
    per_language_count: int,
    languages: tuple[str, ...] = ("en", "ja"),
) -> list[dict[str, Any]]:
    """Deterministic stratified subsetter replacing ALL raw `docs[:N]` slices across evaluation paths!"""
    buckets: dict[str, list[dict[str, Any]]] = {lg: [] for lg in languages}
    for d in docs:
        lg = str(d.get("language", ""))
        if lg in buckets and len(buckets[lg]) < per_language_count:
            buckets[lg].append(dict(d))
    out: list[dict[str, Any]] = []
    for i in range(per_language_count):
        for lg in languages:
            if i < len(buckets[lg]):
                out.append(buckets[lg][i])
    assert_stratified_language_balance(out, expected_per_language={lg: min(per_language_count, len(buckets[lg])) for lg in languages}, context_label="select_stratified_subset")
    return out


def paired_document_bootstrap_ci(
    deltas: Sequence[float],
    *,
    num_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic paired document bootstrap mean & (1 - alpha) percentile CI."""
    vals = [float(x) for x in deltas]
    n = len(vals)
    if n == 0:
        return {"n_docs": 0, "mean": None, "ci_low": None, "ci_high": None, "resamples": num_resamples}
    mean_v = sum(vals) / n
    if n == 1:
        return {"n_docs": 1, "mean": round(mean_v, 6), "ci_low": round(mean_v, 6), "ci_high": round(mean_v, 6), "resamples": num_resamples}
    rng = random.Random(seed)
    boot_means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(num_resamples))
    lo_i = max(0, int((alpha / 2.0) * num_resamples))
    hi_i = min(num_resamples - 1, int((1.0 - alpha / 2.0) * num_resamples))
    return {
        "n_docs": n,
        "mean": round(mean_v, 6),
        "ci_low": round(boot_means[lo_i], 6),
        "ci_high": round(boot_means[hi_i], 6),
        "resamples": num_resamples,
    }


def summarize_multilingual_eval_records(
    per_doc_records: Sequence[Mapping[str, Any]],
    *,
    seq_len: int,
    k_budget: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute complete Section 4 & Section 7 statistics (per-lang, per-domain, macro, bootstrap CI, worst doc, K & K/S)."""
    recs = [dict(r) for r in per_doc_records]
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_lang[str(r["language"])].append(r)
        by_domain[str(r["domain"])].append(r)

    lang_means = {
        lg: {
            "num_docs": len(rs),
            "mean_dense_nll": round(sum(float(x["dense_nll"]) for x in rs) / len(rs), 6),
            "mean_sparse_nll": round(sum(float(x["sparse_nll"]) for x in rs) / len(rs), 6),
            "mean_delta_nll": round(sum(float(x["delta_nll"]) for x in rs) / len(rs), 6),
            "worst_delta_nll": round(max(float(x["delta_nll"]) for x in rs), 6),
            "bootstrap_95ci": paired_document_bootstrap_ci([float(x["delta_nll"]) for x in rs], seed=seed),
        }
        for lg, rs in sorted(by_lang.items())
    }
    domain_means = {
        dom: {
            "num_docs": len(rs),
            "mean_delta_nll": round(sum(float(x["delta_nll"]) for x in rs) / len(rs), 6),
            "worst_delta_nll": round(max(float(x["delta_nll"]) for x in rs), 6),
        }
        for dom, rs in sorted(by_domain.items())
    }
    all_deltas = [float(r["delta_nll"]) for r in recs]
    macro_delta = (
        round(sum(v["mean_delta_nll"] for v in lang_means.values()) / max(1, len(lang_means)), 6)
        if lang_means
        else None
    )
    min_eval_toks = min((int(r.get("effective_eval_tokens", 0)) for r in recs), default=0)
    tot_eval_toks = sum(int(r.get("effective_eval_tokens", 0)) for r in recs)
    regime = "formal_screening" if min_eval_toks >= 64 else "short_tail_smoke"

    return {
        "schema": "hhsa_request_t_multilingual_eval_summary_v1",
        "eval_regime": regime,
        "seq_len": int(seq_len),
        "raw_k_budget": int(k_budget),
        "selection_ratio_k_over_s": round(float(k_budget) / max(1, int(seq_len)), 6),
        "num_docs": len(recs),
        "language_counts": {lg: len(rs) for lg, rs in sorted(by_lang.items())},
        "total_effective_eval_tokens": tot_eval_toks,
        "min_doc_effective_eval_tokens": min_eval_toks,
        "overall_mean_delta_nll": round(sum(all_deltas) / max(1, len(all_deltas)), 6) if all_deltas else None,
        "macro_mean_delta_nll_across_languages": macro_delta,
        "worst_doc_delta_nll": round(max(all_deltas), 6) if all_deltas else None,
        "overall_paired_bootstrap_95ci": paired_document_bootstrap_ci(all_deltas, seed=seed),
        "by_language": lang_means,
        "by_domain": domain_means,
        "per_document": recs,
    }


def evaluate_tail_window_nll(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    eval_tail_tokens: int = 128,
    chunk_size: int = 512,
    runtime_static_cache: Any | None = None,
) -> tuple[float, int]:
    """Evaluate causal NLL strictly over the final `eval_tail_tokens` (>=64 for formal long-context eval!) via chunked prefill."""
    from hhsa.cache.universal_static_cache import UniversalHFCacheBridge
    import torch.nn.functional as F

    seq_len = int(input_ids.shape[1])
    if seq_len < 4:
        raise ValueError("input_ids too short")
    tail = min(seq_len - 1, max(1, int(eval_tail_tokens)))
    start_eval_pos = seq_len - tail  # target token positions in [start_eval_pos .. seq_len - 1]

    cache: Any = UniversalHFCacheBridge(runtime_static_cache) if runtime_static_cache is not None else None
    cache_arg = "cache" if "Unified" in type(model).__name__ else "past_key_values"
    cs = max(1, int(chunk_size))

    tot_loss = 0.0
    tot_toks = 0
    prev_last_logit: torch.Tensor | None = None
    with torch.inference_mode():
        for st in range(0, seq_len, cs):
            ed = min(seq_len, st + cs)
            chunk = input_ids[:, st:ed]
            kw = {cache_arg: cache} if cache is not None else {}
            out = model(input_ids=chunk, use_cache=True, **kw)
            logits = out.logits.float()
            if cache is None:
                cache = getattr(out, cache_arg, None) or getattr(out, "past_key_values", None)

            # Cross-chunk boundary target at position `st`
            if prev_last_logit is not None and st >= start_eval_pos:
                tot_loss += float(F.cross_entropy(prev_last_logit, chunk[:, 0], reduction="sum").item())
                tot_toks += int(chunk.shape[0])

            # Intra-chunk targets at positions [st + 1 .. ed - 1]
            if ed - st >= 2:
                local_first_target = max(1, start_eval_pos - st)
                if local_first_target < (ed - st):
                    lg_slice = logits[:, local_first_target - 1 : -1, :]
                    tg_slice = chunk[:, local_first_target:]
                    tot_loss += float(
                        F.cross_entropy(lg_slice.reshape(-1, lg_slice.shape[-1]), tg_slice.reshape(-1), reduction="sum").item()
                    )
                    tot_toks += int(tg_slice.numel())

            prev_last_logit = logits[:, -1, :].detach()
            del out, logits
    return tot_loss / max(1, tot_toks), tot_toks
