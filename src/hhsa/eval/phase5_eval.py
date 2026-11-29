"""Phase 5 evaluation harness: fixed Top-K reuse scan, teacher-free adaptive sweeps, 3-seed validation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.hierarchical_indexer import estimate_hierarchical_scored_targets
from hhsa.core.indexer import IndexerBank
from hhsa.core.phase5_reuse import (
    Phase5Config,
    Phase5EvalDiagnostics,
    Phase5ReuseBackend,
    build_phase5_schedule,
)
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.eval.hierarchical_eval import _load_or_compute_p3_ref
from hhsa.eval.indexer_eval import _load_or_compute_frozen_baselines, _paired_ci_if_aligned
from hhsa.eval.nll import compute_batch_nll, paired_bootstrap_ci, prepare_nll_batch
from hhsa.eval.oracle_eval import (
    _load_phase0_sdpa_doc_nlls,
    _select_balanced_docs,
    _strip_per_doc,
)
from hhsa.eval.retrieval import evaluate_retrieval_length
from hhsa.utils.batch_tuner import probe_optimal_batch_size
from hhsa.utils.device import (
    empty_cache,
    get_device,
    get_environment_info,
    max_memory_allocated,
    max_memory_reserved,
    parse_batch_size_arg,
    reset_peak_memory_stats,
    set_seed,
    synchronize,
)
from hhsa.utils.run_log import make_run_record, save_json, save_run_manifest


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
    }


def _load_json_if_exists(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_phase5_spec(
    spec_name: str,
    cfg: dict[str, Any],
    seed: int,
    *,
    stage5a_path: Path | None = None,
    stage5b_path: Path | None = None,
    reuse_layers_override: list[int] | None = None,
    adaptive_threshold_override: float | None = None,
) -> tuple[Phase5Config, Path, str, dict[str, Any]]:
    """Resolve named Phase 5 spec into `(Phase5Config, checkpoint_path, parent_tag, meta)`."""
    p4_map = cfg["phase4_checkpoints"]
    tb = int(cfg["indexer"]["token_budget"])
    s5a = _load_json_if_exists(stage5a_path or Path(cfg["stage5a"]["out_path"]))
    s5b = _load_json_if_exists(stage5b_path or Path(cfg["stage5b"]["out_path"]))

    if spec_name == "p5_blanket_reuse_g4":
        parent_tag = "g4_c2048_sink1"
        p4_entry = p4_map[parent_tag]
        p5cfg = Phase5Config(
            group_size=int(p4_entry["group_size"]),
            candidate_budget=int(p4_entry["candidate_budget"]),
            token_budget=tb,
            release_after_group=True,
            warmup_full_layers=int(p4_entry["warmup_full_layers"]),
            mandatory_sink_blocks=int(p4_entry["mandatory_sink_blocks"]),
            default_follower_mode="reuse",
            adaptive_mode="fixed",
        )
    elif spec_name == "p5_selective_reuse_g4":
        parent_tag = "g4_c2048_sink1"
        p4_entry = p4_map[parent_tag]
        layers = (
            list(reuse_layers_override)
            if reuse_layers_override is not None
            else [int(x) for x in s5a.get("selected_reuse_layers", [26])]
        )
        p5cfg = Phase5Config(
            group_size=int(p4_entry["group_size"]),
            candidate_budget=int(p4_entry["candidate_budget"]),
            token_budget=tb,
            release_after_group=True,
            warmup_full_layers=int(p4_entry["warmup_full_layers"]),
            mandatory_sink_blocks=int(p4_entry["mandatory_sink_blocks"]),
            default_follower_mode="reindex",
            layer_mode_overrides={l: "reuse" for l in layers},
            adaptive_mode="fixed",
        )
    elif spec_name == "p5_adaptive_reuse_g4":
        parent_tag = "g4_c2048_sink1"
        p4_entry = p4_map[parent_tag]
        tau = (
            float(adaptive_threshold_override)
            if adaptive_threshold_override is not None
            else float(
                s5b.get("selected", {})
                .get("query_drift_reuse", {})
                .get("threshold", 0.08)
            )
        )
        p5cfg = Phase5Config(
            group_size=int(p4_entry["group_size"]),
            candidate_budget=int(p4_entry["candidate_budget"]),
            token_budget=tb,
            release_after_group=True,
            warmup_full_layers=int(p4_entry["warmup_full_layers"]),
            mandatory_sink_blocks=int(p4_entry["mandatory_sink_blocks"]),
            default_follower_mode="reindex",
            adaptive_mode="query_drift_reuse",
            adaptive_threshold=tau,
        )
    elif spec_name == "p5_adaptive_refresh":
        best_ref = s5b.get("selected", {}).get("best_refresh", {})
        parent_tag = str(best_ref.get("parent_tag", "w3_g7_c2048_sink1"))
        amode = str(best_ref.get("adaptive_mode", "query_drift_refresh"))
        tau = (
            float(adaptive_threshold_override)
            if adaptive_threshold_override is not None
            else float(best_ref.get("threshold", 0.20))
        )
        p4_entry = p4_map[parent_tag]
        p5cfg = Phase5Config(
            group_size=int(p4_entry["group_size"]),
            candidate_budget=int(p4_entry["candidate_budget"]),
            token_budget=tb,
            release_after_group=True,
            warmup_full_layers=int(p4_entry["warmup_full_layers"]),
            mandatory_sink_blocks=int(p4_entry["mandatory_sink_blocks"]),
            default_follower_mode="reindex",
            adaptive_mode=amode,
            adaptive_threshold=tau,
        )
    else:
        raise ValueError(f"Unknown Phase 5 spec: {spec_name!r}")

    p5cfg.validate()
    ckpt_path = Path(str(p4_entry["template"]).format(seed=seed))
    return p5cfg, ckpt_path, parent_tag, {
        "spec": spec_name,
        "parent_tag": parent_tag,
        "adaptive_mode": p5cfg.adaptive_mode,
        "adaptive_threshold": p5cfg.adaptive_threshold,
        "default_follower_mode": p5cfg.default_follower_mode,
        "layer_mode_overrides": p5cfg.layer_mode_overrides,
    }


@torch.no_grad()
def evaluate_phase5_nll(
    *,
    label: str,
    model: torch.nn.Module,
    tokenizer: Any,
    indexer_bank: IndexerBank,
    docs: list[dict[str, Any]],
    seq_len: int,
    p5cfg: Phase5Config,
    device: torch.device,
    lm_head_chunk_size: int,
    query_chunk_size: int,
    cooldown_s: float,
    bootstrap_resamples: int,
    bootstrap_seed: int,
    dense_adapter_doc_nlls: dict[str, float] | None = None,
    oracle_primary_doc_nlls: dict[str, float] | None = None,
    oracle_r1_doc_nlls: dict[str, float] | None = None,
    p3_qsa_doc_nlls: dict[str, float] | None = None,
    p4_parent_doc_nlls: dict[str, float] | None = None,
    p4_g4_baseline_doc_nlls: dict[str, float] | None = None,
    recent_doc_nlls: dict[str, float] | None = None,
    random_doc_nlls: dict[str, float] | None = None,
    sdpa_doc_nlls: dict[str, float] | None = None,
    batch_size: int | str = "auto",
) -> dict[str, Any]:
    r = int(indexer_bank.config.block_size)
    pool = str(indexer_bank.config.teacher_pool)
    indexer_bank.eval()
    diag = Phase5EvalDiagnostics(
        token_budget=p5cfg.token_budget,
        candidate_budget=p5cfg.candidate_budget,
        group_size=p5cfg.group_size,
        block_size=r,
        teacher_pool=pool,
        adaptive_mode=p5cfg.adaptive_mode,
        adaptive_threshold=p5cfg.adaptive_threshold,
        warmup_full_layers=p5cfg.warmup_full_layers,
        mandatory_sink_blocks=p5cfg.mandatory_sink_blocks,
        collect_quantiles=True,
    )
    backend = Phase5ReuseBackend(
        indexer_bank=indexer_bank,
        config=p5cfg,
        diagnostics=diag,
    )
    adapter = Qwen3Adapter(
        query_chunk_size=query_chunk_size,
        attention_backend=backend,
    )
    adapter.install(model)
    doc_nlls: dict[str, float] = {}
    nll_list: list[float] = []
    doc_records: list[dict[str, Any]] = []
    tot_nll_sum = 0.0
    tot_tok = 0
    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    try:
        if docs:
            sample_ids = tokenizer.encode(docs[0]["text"], add_special_tokens=False)[:seq_len]

            def _probe_p5(cand_b: int, qc_probe: int) -> None:
                adapter.set_query_chunk_size(qc_probe)
                ids_t, mask_t = prepare_nll_batch([sample_ids] * cand_b, device, pad_token_id=pad_id)
                with adapter.request_context(request_id=f"{label}:probe_b{cand_b}"):
                    _ = compute_batch_nll(
                        model, ids_t, attention_mask=mask_t, lm_head_chunk_size=lm_head_chunk_size
                    )

            probe = probe_optimal_batch_size(
                device=device,
                mode=f"p5_{label}",
                seq_len=seq_len,
                probe_fn=_probe_p5,
                requested_batch_size=batch_size,
                configured_query_chunk_size=query_chunk_size,
                configured_cooldown_s=cooldown_s,
                max_items=len(docs),
                profile_key=(
                    f"p5_g{p5cfg.group_size}_c{p5cfg.candidate_budget}_{p5cfg.adaptive_mode}_"
                    f"{type(model).__name__}"
                ),
                cleanup_fn=lambda: (adapter.reset_state(), diag.reset()),
            )
            eff_b = max(1, probe.batch_size)
            eff_qc = probe.query_chunk_size
            eff_cooldown = probe.cooldown_s
            adapter.set_query_chunk_size(eff_qc)
            diag.reset()
        else:
            eff_b = 1
            eff_qc = query_chunk_size
            eff_cooldown = cooldown_s

        reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for b_start in range(0, len(docs), eff_b):
            b_end = min(b_start + eff_b, len(docs))
            b_docs = docs[b_start:b_end]
            toks_list = [
                tokenizer.encode(d["text"], add_special_tokens=False)[:seq_len] for d in b_docs
            ]
            in_ids, attn_m = prepare_nll_batch(toks_list, device, pad_token_id=pad_id)
            with adapter.request_context(request_id=f"{label}:b{b_start}"):
                b_res = compute_batch_nll(
                    model,
                    in_ids,
                    attention_mask=attn_m,
                    lm_head_chunk_size=lm_head_chunk_size,
                )
            for doc, (mean_v, n_v) in zip(b_docs, b_res):
                doc_id = str(doc["doc_id"])
                doc_nlls[doc_id] = mean_v
                nll_list.append(mean_v)
                doc_records.append({"doc_id": doc_id, "mean_nll": mean_v, "tokens": n_v})
                tot_nll_sum += mean_v * n_v
                tot_tok += n_v
            if eff_cooldown > 0.0 and b_end < len(docs):
                synchronize(device)
                time.sleep(eff_cooldown)
        synchronize(device)
        elapsed_s = time.perf_counter() - t0
    finally:
        adapter.uninstall(model)
        empty_cache(device)

    summary = diag.summary()
    if int(summary.get("candidate_cache_end_bytes", 0)) != 0:
        raise RuntimeError(
            f"CandidateCache leak in {label}: end_bytes={summary['candidate_cache_end_bytes']}"
        )

    mean_nll = tot_nll_sum / max(1, tot_tok)
    ppl = float(np.exp(mean_nll)) if mean_nll < 20.0 else float("inf")
    doc_mean, ci_lo, ci_hi = (
        paired_bootstrap_ci(nll_list, n_resamples=bootstrap_resamples, seed=bootstrap_seed)
        if nll_list
        else (mean_nll, mean_nll, mean_nll)
    )
    ci_kw = {"n_resamples": bootstrap_resamples, "seed": bootstrap_seed}
    return {
        "label": label,
        "seq_len": seq_len,
        "token_budget": p5cfg.token_budget,
        "candidate_budget": p5cfg.candidate_budget,
        "group_size": p5cfg.group_size,
        "block_size": r,
        "teacher_pool": pool,
        "adaptive_mode": p5cfg.adaptive_mode,
        "adaptive_threshold": p5cfg.adaptive_threshold,
        "default_follower_mode": p5cfg.default_follower_mode,
        "layer_mode_overrides": p5cfg.layer_mode_overrides,
        "num_docs": len(docs),
        "total_tokens": tot_tok,
        "token_weighted_nll": mean_nll,
        "mean_nll": mean_nll,
        "doc_mean_nll": doc_mean,
        "ci_95": [ci_lo, ci_hi],
        "ppl": ppl,
        "elapsed_s": elapsed_s,
        "batch_size_used": eff_b,
        "query_chunk_size_used": eff_qc,
        "peak_vram_allocated_bytes": max_memory_allocated(device),
        "peak_vram_reserved_bytes": max_memory_reserved(device),
        "candidate_cache_peak_bytes": summary["candidate_cache_peak_bytes"],
        "candidate_cache_end_bytes": summary["candidate_cache_end_bytes"],
        "per_doc_nll": doc_nlls,
        "doc_records": doc_records,
        "delta_vs_sdpa": _paired_ci_if_aligned(nll_list, docs, sdpa_doc_nlls, **ci_kw),
        "delta_total_vs_dense_adapter": _paired_ci_if_aligned(
            nll_list, docs, dense_adapter_doc_nlls, **ci_kw
        ),
        "delta_idx_vs_oracle_primary": _paired_ci_if_aligned(
            nll_list, docs, oracle_primary_doc_nlls, **ci_kw
        ),
        "delta_vs_oracle_r1": _paired_ci_if_aligned(
            nll_list, docs, oracle_r1_doc_nlls, **ci_kw
        ),
        "delta_vs_phase3_qsa": _paired_ci_if_aligned(
            nll_list, docs, p3_qsa_doc_nlls, **ci_kw
        ),
        "delta_vs_phase4_parent": _paired_ci_if_aligned(
            nll_list, docs, p4_parent_doc_nlls, **ci_kw
        ),
        "delta_vs_phase4_g4_baseline": _paired_ci_if_aligned(
            nll_list, docs, p4_g4_baseline_doc_nlls, **ci_kw
        ),
        "delta_vs_recent": _paired_ci_if_aligned(
            nll_list, docs, recent_doc_nlls, **ci_kw
        ),
        "delta_vs_random": _paired_ci_if_aligned(
            nll_list, docs, random_doc_nlls, **ci_kw
        ),
        "diagnostics_global": summary["global"],
        "diagnostics_follower_layers": summary["follower_layers"],
        "diagnostics_layers": summary["layers"],
    }


@torch.no_grad()
def _evaluate_phase5_retrieval(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    indexer_bank: IndexerBank,
    dev_docs: list[dict[str, Any]],
    seq_len: int,
    p5cfg: Phase5Config,
    ret_cfg: dict[str, Any],
    query_chunk_size: int,
    device: torch.device,
    batch_size: int | str = "auto",
) -> dict[str, Any]:
    backend = Phase5ReuseBackend(indexer_bank=indexer_bank, config=p5cfg, diagnostics=None)
    adapter = Qwen3Adapter(query_chunk_size=query_chunk_size, attention_backend=backend)
    adapter.install(model)
    try:
        res = evaluate_retrieval_length(
            model,
            tokenizer,
            dev_docs,
            context_len=seq_len,
            depths=[float(d) for d in ret_cfg["depths"]],
            seeds=[int(s) for s in ret_cfg["seeds"]],
            max_new_tokens=int(ret_cfg["max_new_tokens"]),
            device=device,
            batch_size=batch_size,
        )
        cc = adapter.get_candidate_cache()
        res["candidate_cache_peak_bytes"] = cc.peak_memory_bytes() if cc is not None else 0
        res["candidate_cache_end_bytes"] = cc.memory_bytes() if cc is not None else 0
        if res["candidate_cache_end_bytes"] != 0:
            raise RuntimeError(
                f"CandidateCache leak during Phase 5 retrieval N={seq_len}: {res['candidate_cache_end_bytes']}"
            )
        return res
    finally:
        adapter.uninstall(model)


def _load_or_compute_p4_ref(
    *,
    cache_path: Path,
    model_sha: str,
    dataset_sha: str,
    parent_tag: str,
    scope: str,
    seq_len: int,
    token_budget: int,
    seed: int,
    docs: list[dict[str, Any]],
    model: torch.nn.Module,
    tokenizer: Any,
    indexer_bank: IndexerBank,
    p4_p5cfg: Phase5Config,
    device: torch.device,
    lm_chunk: int,
    query_chunk: int,
    cooldown_s: float,
    n_boot: int,
    boot_seed: int,
    baselines: dict[str, dict[str, Any]],
    p3_ref: dict[str, Any],
    sdpa_doc_nlls: dict[str, float],
    batch_size: int | str = "auto",
) -> dict[str, Any]:
    cache = _load_json_if_exists(cache_path)
    key = f"{model_sha}:{dataset_sha}:{parent_tag}:{scope}:N{seq_len}:K{token_budget}:s{seed}"
    if key in cache:
        cand = cache[key]
        if {d["doc_id"] for d in docs}.issubset(set(cand.get("per_doc_nll", {}).keys())):
            print(f"[P4 Ref] loaded cached Phase 4 baseline for {key}", flush=True)
            return cand

    pool = str(indexer_bank.config.teacher_pool)
    r = int(indexer_bank.config.block_size)
    res = evaluate_phase5_nll(
        label=f"p4_ref_{parent_tag}_s{seed}_{scope}",
        model=model,
        tokenizer=tokenizer,
        indexer_bank=indexer_bank,
        docs=docs,
        seq_len=seq_len,
        p5cfg=p4_p5cfg,
        device=device,
        lm_head_chunk_size=lm_chunk,
        query_chunk_size=query_chunk,
        cooldown_s=cooldown_s,
        bootstrap_resamples=n_boot,
        bootstrap_seed=boot_seed,
        dense_adapter_doc_nlls=baselines["dense_adapter"]["per_doc_nll"],
        oracle_primary_doc_nlls=baselines[f"oracle_block_{pool}"]["per_doc_nll"],
        oracle_r1_doc_nlls=baselines["oracle_r1"]["per_doc_nll"],
        p3_qsa_doc_nlls=p3_ref["per_doc_nll"],
        recent_doc_nlls=baselines["recent"]["per_doc_nll"],
        random_doc_nlls=baselines[f"random_r{r}"]["per_doc_nll"],
        sdpa_doc_nlls=sdpa_doc_nlls,
        batch_size=batch_size,
    )
    cache[key] = res
    save_json(cache_path, cache)
    return res


def _load_model_and_refs(cfg: dict[str, Any], device: torch.device) -> tuple[Any, Any, list[dict[str, Any]], dict[int, dict[str, float]]]:
    model_repo = cfg["model"]["repo_id"]
    model_rev = cfg["model"]["revision"]
    dtype = torch.bfloat16 if device.type in ("xpu", "cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_repo, revision=model_rev)
    model = AutoModelForCausalLM.from_pretrained(
        model_repo, revision=model_rev, dtype=dtype, attn_implementation="eager"
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ec_cfg = cfg["eval_corpus"]
    dev_docs = load_corpus_split(Path(ec_cfg["dir"]), ec_cfg["split"])
    sdpa_by_len = _load_phase0_sdpa_doc_nlls(Path("runs/phase0_baseline_qwen3_0.6b/nll_results.json"))
    return model, tokenizer, dev_docs, sdpa_by_len


def _compact_p5_row(
    res: dict[str, Any],
    p4_analytic_targets: float | None = None,
    p4_g4_targets: float | None = None,
) -> dict[str, Any]:
    dg = res.get("diagnostics_global") or {}
    df = res.get("diagnostics_follower_layers") or {}
    net_sc = dg.get("net_scored_targets_eligible_mean")
    red_vs_p4 = (
        float(p4_analytic_targets) / float(net_sc)
        if (p4_analytic_targets is not None and net_sc is not None and float(net_sc) > 0)
        else None
    )
    red_vs_p4_g4 = (
        float(p4_g4_targets) / float(net_sc)
        if (p4_g4_targets is not None and net_sc is not None and float(net_sc) > 0)
        else red_vs_p4
    )
    return {
        "nll": res["mean_nll"],
        "ppl": res["ppl"],
        "delta_vs_dense": (res.get("delta_total_vs_dense_adapter") or {}),
        "delta_vs_p3": (res.get("delta_vs_phase3_qsa") or {}),
        "delta_vs_p4": (res.get("delta_vs_phase4_parent") or {}),
        "delta_vs_p4_g4": (res.get("delta_vs_phase4_g4_baseline") or {}),
        "mass_recall": dg.get("mass_recall_eligible_mean"),
        "mass_recall_p05": dg.get("mass_recall_eligible_p05"),
        "cand_recall": dg.get("candidate_recall_eligible_mean"),
        "reuse_rate_followers": df.get("reuse_rate_eligible"),
        "refresh_rate_followers": df.get("refresh_rate_eligible"),
        "raw_scored": dg.get("raw_scored_candidates_eligible_mean"),
        "decision_block_equiv": dg.get("decision_block_equiv_eligible_mean"),
        "net_scored": net_sc,
        "red_vs_qsa_raw": dg.get("score_target_reduction_vs_qsa_raw"),
        "red_vs_qsa_net": dg.get("score_target_reduction_vs_qsa"),
        "red_vs_p4_net": red_vs_p4,
        "red_vs_p4_g4_net": red_vs_p4_g4,
        "cand_cache_peak_bytes": res.get("candidate_cache_peak_bytes"),
        "cand_cache_end_bytes": res.get("candidate_cache_end_bytes"),
    }


def evaluate_gate5_checks(
    by_length: dict[str, Any],
    ret_by_len: dict[str, Any],
    g5_cfg: dict[str, Any],
) -> tuple[bool, dict[str, bool]]:
    """Evaluate all pre-registered Gate 5 quality, retrieval, and net compute reduction criteria."""
    max_dd = float(g5_cfg["max_delta_nll_vs_dense"])
    max_dp4 = float(g5_cfg["max_delta_nll_vs_phase4"])
    max_ret_drop = float(g5_cfg["max_retrieval_em_drop_pp"])
    min_red_p4 = float(g5_cfg["min_net_reduction_vs_phase4"])
    min_red_qsa = float(g5_cfg["min_net_reduction_vs_qsa"])

    checks: dict[str, bool] = {}
    for req_k in ("2048", "4096"):
        if req_k in by_length:
            p5_l = by_length[req_k]["phase5"]
            dd_v = (p5_l.get("delta_total_vs_dense_adapter") or {}).get("mean")
            dp4_parent_v = (p5_l.get("delta_vs_phase4_parent") or {}).get("mean")
            dp4_g4_v = (p5_l.get("delta_vs_phase4_g4_baseline") or {}).get("mean")
            checks[f"nll_vs_dense_{req_k}"] = dd_v is not None and float(dd_v) <= max_dd
            checks[f"nll_vs_p4_parent_{req_k}"] = dp4_parent_v is not None and float(dp4_parent_v) <= max_dp4
            if dp4_g4_v is not None:
                checks[f"nll_vs_p4_g4_{req_k}"] = float(dp4_g4_v) <= max_dp4

    for ret_k in ("2048", "4096"):
        if ret_k in ret_by_len:
            rem = ret_by_len[ret_k].get("retrieval_em")
            checks[f"retrieval_{ret_k}"] = rem is not None and (1.0 - float(rem)) * 100.0 <= max_ret_drop

    for red_k in ("4096", "8192_full"):
        if red_k in by_length:
            p5_l = by_length[red_k]["phase5"]
            dg = p5_l.get("diagnostics_global") or {}
            red_p4_g4 = p5_l.get("red_vs_p4_g4_net")
            if red_p4_g4 is None:
                red_p4_g4 = p5_l.get("red_vs_p4_net")
            red_qsa = dg.get("score_target_reduction_vs_qsa")
            checks[f"red_vs_p4_{red_k}"] = red_p4_g4 is not None and float(red_p4_g4) >= min_red_p4
            checks[f"red_vs_qsa_{red_k}"] = red_qsa is not None and float(red_qsa) >= min_red_qsa

    passed = bool(checks) and all(checks.values())
    return passed, checks


def run_pair_ablation(
    *,
    config_path: Path,
    pairs: list[str] | None = None,
    seed: int = 42,
    seq_len: int = 4096,
    batch_size: int | str = "auto",
    prefer_device: str | None = None,
    out_path: Path = Path("runs/phase5_reuse/stage5a_pairs_s42.json"),
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = get_device(prefer_device)
    model, tokenizer, dev_docs, sdpa_by_len = _load_model_and_refs(cfg, device)
    tb = int(cfg["indexer"]["token_budget"])
    p4_e = cfg["phase4_checkpoints"]["g4_c2048_sink1"]
    ckpt_p = Path(p4_e["template"].format(seed=seed))
    bank, _ = IndexerBank.load_checkpoint(ckpt_p, map_location=device)
    bank = bank.to(device=device, dtype=torch.float32)
    bank.eval()
    p3_ckpt = Path(cfg["phase3_checkpoints"]["dir"]) / cfg["phase3_checkpoints"]["template"].format(seed=seed)
    p3_bank, _ = IndexerBank.load_checkpoint(p3_ckpt, map_location=device)
    p3_bank = p3_bank.to(device=device, dtype=torch.float32)
    p3_bank.eval()

    docs = [d for d in dev_docs if int(d["token_count"]) >= seq_len]
    qc = int(cfg["gpu_safety"]["chunk_sizes"].get(seq_len, 256))
    lm_chunk = int(cfg["gpu_safety"]["lm_head_chunk_size"])
    cd = float(cfg["gpu_safety"]["inter_step_cooldown_seconds"])
    n_boot = int(cfg["eval_corpus"]["bootstrap_resamples"])
    b_seed = int(cfg["eval_corpus"]["bootstrap_seed"])
    m_rev = cfg["model"]["revision"]
    d_sha = cfg["eval_corpus"]["dataset_sha"]
    r = int(bank.config.block_size)

    baselines = _load_or_compute_frozen_baselines(
        cache_path=Path(cfg["phase3_checkpoints"]["baselines_cache_path"]),
        model_sha=m_rev,
        dataset_sha=d_sha,
        scope="full",
        seq_len=seq_len,
        token_budget=tb,
        block_size=r,
        seed=b_seed,
        docs=docs,
        model=model,
        tokenizer=tokenizer,
        device=device,
        lm_chunk=lm_chunk,
        query_chunk=qc,
        cooldown_s=cd,
        n_boot=n_boot,
        boot_seed=b_seed,
        sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
        batch_size=batch_size,
    )
    p3_ref = _load_or_compute_p3_ref(
        cache_path=Path(cfg["phase3_checkpoints"]["p3_ref_cache_path"]),
        model_sha=m_rev,
        dataset_sha=d_sha,
        scope="full",
        seq_len=seq_len,
        token_budget=tb,
        seed=seed,
        docs=docs,
        model=model,
        tokenizer=tokenizer,
        indexer_bank=p3_bank,
        device=device,
        lm_chunk=lm_chunk,
        query_chunk=qc,
        cooldown_s=cd,
        n_boot=n_boot,
        boot_seed=b_seed,
        baselines=baselines,
        sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
        batch_size=batch_size,
    )
    base_p4_cfg = Phase5Config(
        group_size=int(p4_e["group_size"]),
        candidate_budget=int(p4_e["candidate_budget"]),
        token_budget=tb,
        warmup_full_layers=int(p4_e["warmup_full_layers"]),
        mandatory_sink_blocks=int(p4_e["mandatory_sink_blocks"]),
    )
    p4_ref = _load_or_compute_p4_ref(
        cache_path=Path(cfg["phase4_checkpoints"]["p4_ref_cache_path"]),
        model_sha=m_rev,
        dataset_sha=d_sha,
        parent_tag="g4_c2048_sink1",
        scope="full",
        seq_len=seq_len,
        token_budget=tb,
        seed=seed,
        docs=docs,
        model=model,
        tokenizer=tokenizer,
        indexer_bank=bank,
        p4_p5cfg=base_p4_cfg,
        device=device,
        lm_chunk=lm_chunk,
        query_chunk=qc,
        cooldown_s=cd,
        n_boot=n_boot,
        boot_seed=b_seed,
        baselines=baselines,
        p3_ref=p3_ref,
        sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
        batch_size=batch_size,
    )
    p4_net_base = float((p4_ref.get("diagnostics_global") or {}).get("net_scored_targets_eligible_mean") or 1.0)

    pair_list = pairs or list(cfg["stage5a"]["pairs"])
    pair_out: dict[str, Any] = {}
    for pair_str in pair_list:
        src_l, dst_l = (int(x) for x in pair_str.split(":"))
        modes_out: dict[str, Any] = {}
        for mode in ("full", "reindex", "reuse"):
            if mode == "reindex":
                res = p4_ref
            else:
                p5cfg = Phase5Config(
                    group_size=int(p4_e["group_size"]),
                    candidate_budget=int(p4_e["candidate_budget"]),
                    token_budget=tb,
                    warmup_full_layers=int(p4_e["warmup_full_layers"]),
                    mandatory_sink_blocks=int(p4_e["mandatory_sink_blocks"]),
                    layer_mode_overrides={dst_l: mode},
                )
                res = evaluate_phase5_nll(
                    label=f"pair_{src_l}_{dst_l}_{mode}",
                    model=model,
                    tokenizer=tokenizer,
                    indexer_bank=bank,
                    docs=docs,
                    seq_len=seq_len,
                    p5cfg=p5cfg,
                    device=device,
                    lm_head_chunk_size=lm_chunk,
                    query_chunk_size=qc,
                    cooldown_s=cd,
                    bootstrap_resamples=n_boot,
                    bootstrap_seed=b_seed,
                    dense_adapter_doc_nlls=baselines["dense_adapter"]["per_doc_nll"],
                    oracle_primary_doc_nlls=baselines[f"oracle_block_{bank.config.teacher_pool}"]["per_doc_nll"],
                    oracle_r1_doc_nlls=baselines["oracle_r1"]["per_doc_nll"],
                    p3_qsa_doc_nlls=p3_ref["per_doc_nll"],
                    p4_parent_doc_nlls=p4_ref["per_doc_nll"],
                    recent_doc_nlls=baselines["recent"]["per_doc_nll"],
                    random_doc_nlls=baselines[f"random_r{r}"]["per_doc_nll"],
                    sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
                    batch_size=batch_size,
                )
            row = _compact_p5_row(res, p4_net_base)
            lstats = (res.get("diagnostics_layers") or {}).get(str(dst_l), {})
            row["target_layer_stats"] = {
                "layer": dst_l,
                "mass_recall": lstats.get("mass_recall_eligible_mean"),
                "cand_recall": lstats.get("candidate_recall_eligible_mean"),
                "kl": lstats.get("kl_mean"),
                "net_scored": lstats.get("net_scored_targets_eligible_mean"),
            }
            print(
                f"[Pair L{src_l}->L{dst_l} {mode}] NLL={row['nll']:.4f} dp4={(row['delta_vs_p4'] or {}).get('mean', 0.0):+.5f} "
                f"layerMR={row['target_layer_stats']['mass_recall']}",
                flush=True,
            )
            modes_out[mode] = row
        pair_out[f"L{src_l}->L{dst_l}"] = modes_out

    payload = {"stage": "5A_pair_ablation", "seq_len": seq_len, "seed": seed, "pairs": pair_out}
    save_json(out_path, payload)
    del model
    empty_cache(device)
    return payload


def run_layer_scan(
    *,
    config_path: Path,
    seed: int = 42,
    batch_size: int | str = "auto",
    prefer_device: str | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = get_device(prefer_device)
    model, tokenizer, dev_docs, sdpa_by_len = _load_model_and_refs(cfg, device)
    tb = int(cfg["indexer"]["token_budget"])
    p4_e = cfg["phase4_checkpoints"]["g4_c2048_sink1"]
    ckpt_p = Path(p4_e["template"].format(seed=seed))
    bank, _ = IndexerBank.load_checkpoint(ckpt_p, map_location=device)
    bank = bank.to(device=device, dtype=torch.float32)
    bank.eval()
    p3_ckpt = Path(cfg["phase3_checkpoints"]["dir"]) / cfg["phase3_checkpoints"]["template"].format(seed=seed)
    p3_bank, _ = IndexerBank.load_checkpoint(p3_ckpt, map_location=device)
    p3_bank = p3_bank.to(device=device, dtype=torch.float32)
    p3_bank.eval()

    lm_chunk = int(cfg["gpu_safety"]["lm_head_chunk_size"])
    cd = float(cfg["gpu_safety"]["inter_step_cooldown_seconds"])
    n_boot = int(cfg["eval_corpus"]["bootstrap_resamples"])
    b_seed = int(cfg["eval_corpus"]["bootstrap_seed"])
    m_rev = cfg["model"]["revision"]
    d_sha = cfg["eval_corpus"]["dataset_sha"]
    r = int(bank.config.block_size)
    ret_cfg = cfg["retrieval"]
    save_p = out_path or Path(cfg["stage5a"]["out_path"])
    existing = _load_json_if_exists(save_p)

    # Load refs for N=4096 (scan) and N=8192 (balanced12 + full cumulative)
    refs: dict[str, dict[str, Any]] = {}
    for ltag, slen, sc in (("4096", 4096, "full"), ("8192", 8192, "balanced12"), ("8192_full", 8192, "full")):
        qc = int(cfg["gpu_safety"]["chunk_sizes"].get(slen, 128))
        elig = [d for d in dev_docs if int(d["token_count"]) >= slen]
        d_eval = _select_balanced_docs(elig, max_docs=12) if sc == "balanced12" else elig
        bl = _load_or_compute_frozen_baselines(
            cache_path=Path(cfg["phase3_checkpoints"]["baselines_cache_path"]),
            model_sha=m_rev,
            dataset_sha=d_sha,
            scope=sc,
            seq_len=slen,
            token_budget=tb,
            block_size=r,
            seed=b_seed,
            docs=d_eval,
            model=model,
            tokenizer=tokenizer,
            device=device,
            lm_chunk=lm_chunk,
            query_chunk=qc,
            cooldown_s=cd,
            n_boot=n_boot,
            boot_seed=b_seed,
            sdpa_doc_nlls=sdpa_by_len.get(slen, {}),
            batch_size=batch_size,
        )
        p3r = _load_or_compute_p3_ref(
            cache_path=Path(cfg["phase3_checkpoints"]["p3_ref_cache_path"]),
            model_sha=m_rev,
            dataset_sha=d_sha,
            scope=sc,
            seq_len=slen,
            token_budget=tb,
            seed=seed,
            docs=d_eval,
            model=model,
            tokenizer=tokenizer,
            indexer_bank=p3_bank,
            device=device,
            lm_chunk=lm_chunk,
            query_chunk=qc,
            cooldown_s=cd,
            n_boot=n_boot,
            boot_seed=b_seed,
            baselines=bl,
            sdpa_doc_nlls=sdpa_by_len.get(slen, {}),
            batch_size=batch_size,
        )
        base_p4 = Phase5Config(
            group_size=int(p4_e["group_size"]),
            candidate_budget=int(p4_e["candidate_budget"]),
            token_budget=tb,
            warmup_full_layers=int(p4_e["warmup_full_layers"]),
            mandatory_sink_blocks=int(p4_e["mandatory_sink_blocks"]),
        )
        p4r = _load_or_compute_p4_ref(
            cache_path=Path(cfg["phase4_checkpoints"]["p4_ref_cache_path"]),
            model_sha=m_rev,
            dataset_sha=d_sha,
            parent_tag="g4_c2048_sink1",
            scope=sc,
            seq_len=slen,
            token_budget=tb,
            seed=seed,
            docs=d_eval,
            model=model,
            tokenizer=tokenizer,
            indexer_bank=bank,
            p4_p5cfg=base_p4,
            device=device,
            lm_chunk=lm_chunk,
            query_chunk=qc,
            cooldown_s=cd,
            n_boot=n_boot,
            boot_seed=b_seed,
            baselines=bl,
            p3_ref=p3r,
            sdpa_doc_nlls=sdpa_by_len.get(slen, {}),
            batch_size=batch_size,
        )
        refs[ltag] = {"seq_len": slen, "qc": qc, "docs": d_eval, "bl": bl, "p3": p3r, "p4": p4r}

    # Step 1: Scan all 21 follower layers individually at N=4096
    sched = build_phase5_schedule(
        bank.layer_indices,
        Phase5Config(
            group_size=int(p4_e["group_size"]),
            candidate_budget=int(p4_e["candidate_budget"]),
            token_budget=tb,
            warmup_full_layers=int(p4_e["warmup_full_layers"]),
            mandatory_sink_blocks=int(p4_e["mandatory_sink_blocks"]),
        ),
    )
    followers = [lid for lid, pl in sorted(sched.items()) if not pl.is_leader]
    single_scan: dict[str, Any] = dict(existing.get("single_layer_scan_4k", {}))
    r4k = refs["4096"]
    p4_4k_net = float((r4k["p4"].get("diagnostics_global") or {}).get("net_scored_targets_eligible_mean") or 1.0)

    for lid in followers:
        if str(lid) in single_scan:
            continue
        p5cfg = Phase5Config(
            group_size=int(p4_e["group_size"]),
            candidate_budget=int(p4_e["candidate_budget"]),
            token_budget=tb,
            warmup_full_layers=int(p4_e["warmup_full_layers"]),
            mandatory_sink_blocks=int(p4_e["mandatory_sink_blocks"]),
            layer_mode_overrides={lid: "reuse"},
        )
        res = evaluate_phase5_nll(
            label=f"scan_l{lid}_4k",
            model=model,
            tokenizer=tokenizer,
            indexer_bank=bank,
            docs=r4k["docs"],
            seq_len=4096,
            p5cfg=p5cfg,
            device=device,
            lm_head_chunk_size=lm_chunk,
            query_chunk_size=r4k["qc"],
            cooldown_s=cd,
            bootstrap_resamples=n_boot,
            bootstrap_seed=b_seed,
            dense_adapter_doc_nlls=r4k["bl"]["dense_adapter"]["per_doc_nll"],
            oracle_primary_doc_nlls=r4k["bl"][f"oracle_block_{bank.config.teacher_pool}"]["per_doc_nll"],
            oracle_r1_doc_nlls=r4k["bl"]["oracle_r1"]["per_doc_nll"],
            p3_qsa_doc_nlls=r4k["p3"]["per_doc_nll"],
            p4_parent_doc_nlls=r4k["p4"]["per_doc_nll"],
            recent_doc_nlls=r4k["bl"]["recent"]["per_doc_nll"],
            random_doc_nlls=r4k["bl"][f"random_r{r}"]["per_doc_nll"],
            sdpa_doc_nlls=sdpa_by_len.get(4096, {}),
            batch_size=batch_size,
        )
        row = _compact_p5_row(res, p4_4k_net)
        lstats = (res.get("diagnostics_layers") or {}).get(str(lid), {})
        row["layer"] = lid
        row["layer_mass_recall"] = lstats.get("mass_recall_eligible_mean")
        row["layer_cand_recall"] = lstats.get("candidate_recall_eligible_mean")
        dp4 = float((row["delta_vs_p4"] or {}).get("mean", 999.0))
        print(
            f"[LayerScan L{lid:02d}] dp4={dp4:+.5f} layerMR={row['layer_mass_recall']:.4f} "
            f"globalMR={row['mass_recall']:.4f}",
            flush=True,
        )
        single_scan[str(lid)] = row

    # Rank layers by smallest NLL penalty vs Phase 4 parent (ties broken by higher layer_mass_recall)
    ranked = sorted(
        [(int(k), v) for k, v in single_scan.items()],
        key=lambda kv: (
            float((kv[1].get("delta_vs_p4") or {}).get("mean", 999.0)),
            -float(kv[1].get("layer_mass_recall") or 0.0),
        ),
    )
    sg = cfg["stage5a"]["single_layer_gate"]
    max_single_dp4 = float(sg["max_delta_nll_vs_phase4_at_4k"])
    min_single_mr = float(sg["min_mass_recall_at_4k"])
    admitted = [
        lid
        for lid, rv in ranked
        if float((rv.get("delta_vs_p4") or {}).get("mean", 999.0)) <= max_single_dp4
        and float(rv.get("layer_mass_recall") or 0.0) >= min_single_mr
        and float(rv.get("mass_recall") or 0.0) >= min_single_mr
    ]

    # Step 2: Cumulative Top-M sweep across N=4096 & N=8192_full
    top_ms = [int(m) for m in cfg["stage5a"]["top_m_values"]]
    subsets: dict[str, list[int]] = {f"top_{m}": [lid for lid, _ in ranked[:m]] for m in top_ms if m <= len(ranked)}
    if admitted:
        subsets["admitted"] = admitted

    cum_out: dict[str, Any] = dict(existing.get("cumulative_subsets", {}))
    max_cum_dp4 = float(cfg["gate5_criteria"]["max_delta_nll_vs_phase4"])
    max_cum_dd = float(cfg["gate5_criteria"]["max_delta_nll_vs_dense"])
    max_ret_drop = float(cfg["gate5_criteria"]["max_retrieval_em_drop_pp"])
    min_red_p4 = float(cfg["gate5_criteria"]["min_net_reduction_vs_phase4"])

    best_sel_name: str | None = None
    best_sel_layers: list[int] = admitted if admitted else ([lid for lid, _ in ranked[:2]] if ranked else [])
    best_sel_red = -1.0

    for sub_name, sub_layers in subsets.items():
        if sub_name in cum_out:
            entry = cum_out[sub_name]
        else:
            p5cfg = Phase5Config(
                group_size=int(p4_e["group_size"]),
                candidate_budget=int(p4_e["candidate_budget"]),
                token_budget=tb,
                warmup_full_layers=int(p4_e["warmup_full_layers"]),
                mandatory_sink_blocks=int(p4_e["mandatory_sink_blocks"]),
                default_follower_mode="reindex",
                layer_mode_overrides={l: "reuse" for l in sub_layers},
            )
            by_len: dict[str, Any] = {}
            for ltag in ("4096", "8192", "8192_full"):
                rf = refs[ltag]
                p4_net = float((rf["p4"].get("diagnostics_global") or {}).get("net_scored_targets_eligible_mean") or 1.0)
                nll_r = evaluate_phase5_nll(
                    label=f"cum_{sub_name}_{ltag}",
                    model=model,
                    tokenizer=tokenizer,
                    indexer_bank=bank,
                    docs=rf["docs"],
                    seq_len=rf["seq_len"],
                    p5cfg=p5cfg,
                    device=device,
                    lm_head_chunk_size=lm_chunk,
                    query_chunk_size=rf["qc"],
                    cooldown_s=cd,
                    bootstrap_resamples=n_boot,
                    bootstrap_seed=b_seed,
                    dense_adapter_doc_nlls=rf["bl"]["dense_adapter"]["per_doc_nll"],
                    oracle_primary_doc_nlls=rf["bl"][f"oracle_block_{bank.config.teacher_pool}"]["per_doc_nll"],
                    oracle_r1_doc_nlls=rf["bl"]["oracle_r1"]["per_doc_nll"],
                    p3_qsa_doc_nlls=rf["p3"]["per_doc_nll"],
                    p4_parent_doc_nlls=rf["p4"]["per_doc_nll"],
                    p4_g4_baseline_doc_nlls=rf["p4"]["per_doc_nll"],
                    recent_doc_nlls=rf["bl"]["recent"]["per_doc_nll"],
                    random_doc_nlls=rf["bl"][f"random_r{r}"]["per_doc_nll"],
                    sdpa_doc_nlls=sdpa_by_len.get(rf["seq_len"], {}),
                    batch_size=batch_size,
                )
                row = _compact_p5_row(nll_r, p4_net, p4_net)
                if ltag in ("4096", "8192"):
                    ret_r = _evaluate_phase5_retrieval(
                        model=model,
                        tokenizer=tokenizer,
                        indexer_bank=bank,
                        dev_docs=dev_docs,
                        seq_len=rf["seq_len"],
                        p5cfg=p5cfg,
                        ret_cfg=ret_cfg,
                        query_chunk_size=rf["qc"],
                        device=device,
                        batch_size=batch_size,
                    )
                    row["retrieval_em"] = ret_r["retrieval_em"]
                by_len[ltag] = row
                print(
                    f"[Cum {sub_name} ({len(sub_layers)} layers) {ltag}] "
                    f"dp4={(row['delta_vs_p4'] or {}).get('mean', 0.0):+.5f} "
                    f"dd={(row['delta_vs_dense'] or {}).get('mean', 0.0):+.5f} "
                    f"red_p4={row.get('red_vs_p4_net'):.3f}x Ret={row.get('retrieval_em')}",
                    flush=True,
                )
            entry = {"layers": sorted(sub_layers), "count": len(sub_layers), "by_length": by_len}
            cum_out[sub_name] = entry

        bl_map = entry["by_length"]
        d4 = bl_map["4096"]
        d8 = bl_map["8192_full"]
        r8 = bl_map["8192"]
        ok_4k = (
            float((d4["delta_vs_p4"] or {}).get("mean", 999.0)) <= max_cum_dp4
            and float((d4["delta_vs_dense"] or {}).get("mean", 999.0)) <= max_cum_dd
            and float(d4.get("retrieval_em", 1.0)) >= 1.0 - max_ret_drop / 100.0 - 1e-9
            and float(d4.get("red_vs_p4_net") or 0.0) >= min_red_p4
        )
        ok_8k = (
            float((d8["delta_vs_p4"] or {}).get("mean", 999.0)) <= max_cum_dp4
            and float((d8["delta_vs_dense"] or {}).get("mean", 999.0)) <= max_cum_dd
            and float(r8.get("retrieval_em", 0.0)) >= 0.9333 - max_ret_drop / 100.0 - 1e-4
            and float(d8.get("red_vs_p4_net") or 0.0) >= min_red_p4
        )
        red_val = float(d8.get("red_vs_p4_net") or 0.0)
        entry["passes_gate5_screen"] = bool(ok_4k and ok_8k)
        if ok_4k and ok_8k and red_val > best_sel_red:
            best_sel_red = red_val
            best_sel_name = sub_name
            best_sel_layers = sorted(sub_layers)

    payload = {
        "stage": "5A_fixed_reuse_layer_scan",
        "seed": seed,
        "parent_spec": "g4_c2048_sink1",
        "single_layer_scan_4k": single_scan,
        "ranked_layers": [{"layer": l, "delta_vs_p4": (v.get("delta_vs_p4") or {}).get("mean"), "layer_mass_recall": v.get("layer_mass_recall")} for l, v in ranked],
        "admitted_single_layers": admitted,
        "cumulative_subsets": cum_out,
        "selected_subset_name": best_sel_name or ("admitted" if admitted else "fallback_top2"),
        "selected_reuse_layers": best_sel_layers,
    }
    save_json(save_p, payload)
    del model
    empty_cache(device)
    return payload


def run_adaptive_ablation(
    *,
    config_path: Path,
    seed: int = 42,
    batch_size: int | str = "auto",
    prefer_device: str | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = get_device(prefer_device)
    model, tokenizer, dev_docs, sdpa_by_len = _load_model_and_refs(cfg, device)
    tb = int(cfg["indexer"]["token_budget"])
    lm_chunk = int(cfg["gpu_safety"]["lm_head_chunk_size"])
    cd = float(cfg["gpu_safety"]["inter_step_cooldown_seconds"])
    n_boot = int(cfg["eval_corpus"]["bootstrap_resamples"])
    b_seed = int(cfg["eval_corpus"]["bootstrap_seed"])
    m_rev = cfg["model"]["revision"]
    d_sha = cfg["eval_corpus"]["dataset_sha"]
    ret_cfg = cfg["retrieval"]
    save_p = out_path or Path(cfg["stage5b"]["out_path"])
    existing = _load_json_if_exists(save_p)

    p3_ckpt = Path(cfg["phase3_checkpoints"]["dir"]) / cfg["phase3_checkpoints"]["template"].format(seed=seed)
    p3_bank, _ = IndexerBank.load_checkpoint(p3_ckpt, map_location=device)
    p3_bank = p3_bank.to(device=device, dtype=torch.float32)
    p3_bank.eval()
    r = int(p3_bank.config.block_size)

    # Pre-cache refs for 4096 & 8192 across parent tags
    parent_tags = ["g4_c2048_sink1", "w3_g7_c2048_sink1", "g4_c1024_sink1"]
    banks: dict[str, IndexerBank] = {}
    p4_refs: dict[tuple[str, str], dict[str, Any]] = {}
    base_refs: dict[str, dict[str, Any]] = {}

    for ltag, slen, sc in (("4096", 4096, "full"), ("8192", 8192, "balanced12"), ("8192_full", 8192, "full")):
        qc = int(cfg["gpu_safety"]["chunk_sizes"].get(slen, 128))
        elig = [d for d in dev_docs if int(d["token_count"]) >= slen]
        d_eval = _select_balanced_docs(elig, max_docs=12) if sc == "balanced12" else elig
        bl = _load_or_compute_frozen_baselines(
            cache_path=Path(cfg["phase3_checkpoints"]["baselines_cache_path"]),
            model_sha=m_rev,
            dataset_sha=d_sha,
            scope=sc,
            seq_len=slen,
            token_budget=tb,
            block_size=r,
            seed=b_seed,
            docs=d_eval,
            model=model,
            tokenizer=tokenizer,
            device=device,
            lm_chunk=lm_chunk,
            query_chunk=qc,
            cooldown_s=cd,
            n_boot=n_boot,
            boot_seed=b_seed,
            sdpa_doc_nlls=sdpa_by_len.get(slen, {}),
            batch_size=batch_size,
        )
        p3r = _load_or_compute_p3_ref(
            cache_path=Path(cfg["phase3_checkpoints"]["p3_ref_cache_path"]),
            model_sha=m_rev,
            dataset_sha=d_sha,
            scope=sc,
            seq_len=slen,
            token_budget=tb,
            seed=seed,
            docs=d_eval,
            model=model,
            tokenizer=tokenizer,
            indexer_bank=p3_bank,
            device=device,
            lm_chunk=lm_chunk,
            query_chunk=qc,
            cooldown_s=cd,
            n_boot=n_boot,
            boot_seed=b_seed,
            baselines=bl,
            sdpa_doc_nlls=sdpa_by_len.get(slen, {}),
            batch_size=batch_size,
        )
        base_refs[ltag] = {"seq_len": slen, "qc": qc, "docs": d_eval, "bl": bl, "p3": p3r}

    for ptag in parent_tags:
        pe = cfg["phase4_checkpoints"][ptag]
        bk, _ = IndexerBank.load_checkpoint(Path(pe["template"].format(seed=seed)), map_location=device)
        bk = bk.to(device=device, dtype=torch.float32)
        bk.eval()
        banks[ptag] = bk
        p4c = Phase5Config(
            group_size=int(pe["group_size"]),
            candidate_budget=int(pe["candidate_budget"]),
            token_budget=tb,
            warmup_full_layers=int(pe["warmup_full_layers"]),
            mandatory_sink_blocks=int(pe["mandatory_sink_blocks"]),
        )
        for ltag, sc in (("4096", "full"), ("8192", "balanced12"), ("8192_full", "full")):
            br = base_refs[ltag]
            p4_refs[(ptag, ltag)] = _load_or_compute_p4_ref(
                cache_path=Path(cfg["phase4_checkpoints"]["p4_ref_cache_path"]),
                model_sha=m_rev,
                dataset_sha=d_sha,
                parent_tag=ptag,
                scope=sc,
                seq_len=br["seq_len"],
                token_budget=tb,
                seed=seed,
                docs=br["docs"],
                model=model,
                tokenizer=tokenizer,
                indexer_bank=bk,
                p4_p5cfg=p4c,
                device=device,
                lm_chunk=lm_chunk,
                query_chunk=br["qc"],
                cooldown_s=cd,
                n_boot=n_boot,
                boot_seed=b_seed,
                baselines=br["bl"],
                p3_ref=br["p3"],
                sdpa_doc_nlls=sdpa_by_len.get(br["seq_len"], {}),
                batch_size=batch_size,
            )

    sweeps_out: dict[str, Any] = dict(existing.get("sweeps", {}))

    def _run_sweep_item(key: str, parent_tag: str, amode: str, tau: float) -> dict[str, Any]:
        if key in sweeps_out:
            return sweeps_out[key]
        pe = cfg["phase4_checkpoints"][parent_tag]
        bk = banks[parent_tag]
        p5cfg = Phase5Config(
            group_size=int(pe["group_size"]),
            candidate_budget=int(pe["candidate_budget"]),
            token_budget=tb,
            warmup_full_layers=int(pe["warmup_full_layers"]),
            mandatory_sink_blocks=int(pe["mandatory_sink_blocks"]),
            default_follower_mode="reindex",
            adaptive_mode=amode,
            adaptive_threshold=tau,
        )
        by_len: dict[str, Any] = {}
        for ltag in ("4096", "8192", "8192_full"):
            br = base_refs[ltag]
            p4r = p4_refs[(parent_tag, ltag)]
            p4_net = float((p4r.get("diagnostics_global") or {}).get("net_scored_targets_eligible_mean") or 1.0)
            nll_r = evaluate_phase5_nll(
                label=f"{key}_{ltag}",
                model=model,
                tokenizer=tokenizer,
                indexer_bank=bk,
                docs=br["docs"],
                seq_len=br["seq_len"],
                p5cfg=p5cfg,
                device=device,
                lm_head_chunk_size=lm_chunk,
                query_chunk_size=br["qc"],
                cooldown_s=cd,
                bootstrap_resamples=n_boot,
                bootstrap_seed=b_seed,
                dense_adapter_doc_nlls=br["bl"]["dense_adapter"]["per_doc_nll"],
                oracle_primary_doc_nlls=br["bl"][f"oracle_block_{bk.config.teacher_pool}"]["per_doc_nll"],
                oracle_r1_doc_nlls=br["bl"]["oracle_r1"]["per_doc_nll"],
                p3_qsa_doc_nlls=br["p3"]["per_doc_nll"],
                p4_parent_doc_nlls=p4r["per_doc_nll"],
                p4_g4_baseline_doc_nlls=p4_refs[("g4_c2048_sink1", ltag)]["per_doc_nll"],
                recent_doc_nlls=br["bl"]["recent"]["per_doc_nll"],
                random_doc_nlls=br["bl"][f"random_r{r}"]["per_doc_nll"],
                sdpa_doc_nlls=sdpa_by_len.get(br["seq_len"], {}),
                batch_size=batch_size,
            )
            row = _compact_p5_row(
                nll_r,
                p4_net,
                float((p4_refs[("g4_c2048_sink1", ltag)].get("diagnostics_global") or {}).get("net_scored_targets_eligible_mean") or p4_net),
            )
            if ltag in ("4096", "8192"):
                ret_r = _evaluate_phase5_retrieval(
                    model=model,
                    tokenizer=tokenizer,
                    indexer_bank=bk,
                    dev_docs=dev_docs,
                    seq_len=br["seq_len"],
                    p5cfg=p5cfg,
                    ret_cfg=ret_cfg,
                    query_chunk_size=br["qc"],
                    device=device,
                    batch_size=batch_size,
                )
                row["retrieval_em"] = ret_r["retrieval_em"]
            by_len[ltag] = row
            print(
                f"[Adaptive {key} {ltag}] dd={(row['delta_vs_dense'] or {}).get('mean', 0.0):+.5f} "
                f"dp4={(row['delta_vs_p4'] or {}).get('mean', 0.0):+.5f} "
                f"reuse={row.get('reuse_rate_followers')} ref={row.get('refresh_rate_followers')} "
                f"red_qsa_net={row.get('red_vs_qsa_net'):.3f}x Ret={row.get('retrieval_em')}",
                flush=True,
            )
        item = {
            "key": key,
            "parent_tag": parent_tag,
            "adaptive_mode": amode,
            "threshold": tau,
            "by_length": by_len,
        }
        sweeps_out[key] = item
        return item

    drift_reuse_items = [
        _run_sweep_item(f"qdr_g4_t{tau}", "g4_c2048_sink1", "query_drift_reuse", float(tau))
        for tau in cfg["stage5b"]["query_drift_reuse_thresholds"]
    ]
    refresh_items: list[dict[str, Any]] = []
    for ptag in ("w3_g7_c2048_sink1", "g4_c1024_sink1"):
        for tau in cfg["stage5b"]["query_drift_refresh_thresholds"]:
            refresh_items.append(
                _run_sweep_item(f"qdref_{ptag}_t{tau}", ptag, "query_drift_refresh", float(tau))
            )
        for tau in cfg["stage5b"]["cand_score_margin_refresh_thresholds"]:
            refresh_items.append(
                _run_sweep_item(f"csmref_{ptag}_t{tau}", ptag, "cand_score_margin_refresh", float(tau))
            )

    max_dd = float(cfg["gate5_criteria"]["max_delta_nll_vs_dense"])
    max_dp4 = float(cfg["gate5_criteria"]["max_delta_nll_vs_phase4"])

    # Pick best query_drift_reuse threshold meeting Dense + Phase 4 NLL gates with max net reduction
    feasible_qdr = [
        it
        for it in drift_reuse_items
        if float((it["by_length"]["8192_full"]["delta_vs_dense"] or {}).get("mean", 999.0)) <= max_dd
        and float((it["by_length"]["8192_full"]["delta_vs_p4"] or {}).get("mean", 999.0)) <= max_dp4
        and float(it["by_length"]["8192"].get("retrieval_em", 0.0)) >= 0.90
    ]
    best_qdr = max(
        feasible_qdr or drift_reuse_items,
        key=lambda it: float(it["by_length"]["8192_full"].get("red_vs_p4_net") or 0.0),
    )

    # Pick best refresh config maximizing 8K retrieval + NLL quality per budget
    feasible_ref = [
        it
        for it in refresh_items
        if float((it["by_length"]["8192_full"]["delta_vs_dense"] or {}).get("mean", 999.0)) <= max_dd
    ]
    best_ref = max(
        feasible_ref or refresh_items,
        key=lambda it: (
            float(it["by_length"]["8192"].get("retrieval_em", 0.0)),
            -float((it["by_length"]["8192_full"]["delta_vs_dense"] or {}).get("mean", 999.0)),
            float(it["by_length"]["8192_full"].get("red_vs_qsa_net") or 0.0),
        ),
    )

    payload = {
        "stage": "5B_adaptive_sharing",
        "seed": seed,
        "sweeps": sweeps_out,
        "selected": {
            "query_drift_reuse": {
                "key": best_qdr["key"],
                "parent_tag": best_qdr["parent_tag"],
                "adaptive_mode": "query_drift_reuse",
                "threshold": best_qdr["threshold"],
            },
            "best_refresh": {
                "key": best_ref["key"],
                "parent_tag": best_ref["parent_tag"],
                "adaptive_mode": best_ref["adaptive_mode"],
                "threshold": best_ref["threshold"],
            },
        },
    }
    save_json(save_p, payload)
    del model
    empty_cache(device)
    return payload


def run_full_phase5_eval(
    *,
    config_path: Path,
    spec_name: str,
    seed: int = 42,
    lengths: list[int] | None = None,
    full_8k: bool = True,
    batch_size: int | str = "auto",
    query_chunk_size: int | None = None,
    prefer_device: str | None = None,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p5cfg, ckpt_path, parent_tag, spec_meta = resolve_phase5_spec(spec_name, cfg, seed)
    device = get_device(prefer_device)
    model, tokenizer, dev_docs, sdpa_by_len = _load_model_and_refs(cfg, device)

    bank, ckpt_meta = IndexerBank.load_checkpoint(ckpt_path, map_location=device)
    bank = bank.to(device=device, dtype=torch.float32)
    bank.eval()
    p3_ckpt = Path(cfg["phase3_checkpoints"]["dir"]) / cfg["phase3_checkpoints"]["template"].format(seed=seed)
    p3_bank, _ = IndexerBank.load_checkpoint(p3_ckpt, map_location=device)
    p3_bank = p3_bank.to(device=device, dtype=torch.float32)
    p3_bank.eval()

    ec_cfg = cfg["eval_corpus"]
    ret_cfg = cfg["retrieval"]
    gs_cfg = cfg["gpu_safety"]
    chunk_map = {int(k): int(v) for k, v in gs_cfg.get("chunk_sizes", {}).items()}
    lm_chunk = int(gs_cfg["lm_head_chunk_size"])
    cd = float(gs_cfg["inter_step_cooldown_seconds"])
    n_boot = int(ec_cfg["bootstrap_resamples"])
    b_seed = int(ec_cfg["bootstrap_seed"])
    m_rev = cfg["model"]["revision"]
    d_sha = ec_cfg["dataset_sha"]
    r = int(bank.config.block_size)
    tb = int(cfg["indexer"]["token_budget"])
    p4_e = cfg["phase4_checkpoints"][parent_tag]
    base_p4_cfg = Phase5Config(
        group_size=int(p4_e["group_size"]),
        candidate_budget=int(p4_e["candidate_budget"]),
        token_budget=tb,
        warmup_full_layers=int(p4_e["warmup_full_layers"]),
        mandatory_sink_blocks=int(p4_e["mandatory_sink_blocks"]),
    )
    g4_e = cfg["phase4_checkpoints"]["g4_c2048_sink1"]
    g4_base_cfg = Phase5Config(
        group_size=int(g4_e["group_size"]),
        candidate_budget=int(g4_e["candidate_budget"]),
        token_budget=tb,
        warmup_full_layers=int(g4_e["warmup_full_layers"]),
        mandatory_sink_blocks=int(g4_e["mandatory_sink_blocks"]),
    )
    if parent_tag == "g4_c2048_sink1":
        g4_bank = bank
    else:
        g4_bank, _ = IndexerBank.load_checkpoint(
            Path(str(g4_e["template"]).format(seed=seed)), map_location=device
        )
        g4_bank = g4_bank.to(device=device, dtype=torch.float32)
        g4_bank.eval()

    use_dir = run_dir or Path(f"runs/phase5_reuse/{spec_name}_s{seed}")
    run_id = use_dir.name
    seq_lens = [int(x) for x in (lengths or ec_cfg["lengths"])]
    eval_tasks: list[tuple[str, int, str]] = []
    for sl in seq_lens:
        sc = "balanced12" if sl == 8192 else "full"
        eval_tasks.append((str(sl), sl, sc))
        if sl == 8192 and full_8k:
            eval_tasks.append(("8192_full", 8192, "full"))

    by_length: dict[str, Any] = {}
    ret_by_len: dict[str, Any] = {}
    for len_key, seq_len, scope_tag in eval_tasks:
        qc = int(query_chunk_size) if query_chunk_size is not None else chunk_map.get(seq_len, 128)
        eligible = [d for d in dev_docs if int(d["token_count"]) >= seq_len]
        docs_eval = _select_balanced_docs(eligible, max_docs=12) if scope_tag == "balanced12" else eligible

        baselines = _load_or_compute_frozen_baselines(
            cache_path=Path(cfg["phase3_checkpoints"]["baselines_cache_path"]),
            model_sha=m_rev,
            dataset_sha=d_sha,
            scope=scope_tag,
            seq_len=seq_len,
            token_budget=tb,
            block_size=r,
            seed=b_seed,
            docs=docs_eval,
            model=model,
            tokenizer=tokenizer,
            device=device,
            lm_chunk=lm_chunk,
            query_chunk=qc,
            cooldown_s=cd,
            n_boot=n_boot,
            boot_seed=b_seed,
            sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
            batch_size=batch_size,
        )
        p3_ref = _load_or_compute_p3_ref(
            cache_path=Path(cfg["phase3_checkpoints"]["p3_ref_cache_path"]),
            model_sha=m_rev,
            dataset_sha=d_sha,
            scope=scope_tag,
            seq_len=seq_len,
            token_budget=tb,
            seed=seed,
            docs=docs_eval,
            model=model,
            tokenizer=tokenizer,
            indexer_bank=p3_bank,
            device=device,
            lm_chunk=lm_chunk,
            query_chunk=qc,
            cooldown_s=cd,
            n_boot=n_boot,
            boot_seed=b_seed,
            baselines=baselines,
            sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
            batch_size=batch_size,
        )
        p4_ref = _load_or_compute_p4_ref(
            cache_path=Path(cfg["phase4_checkpoints"]["p4_ref_cache_path"]),
            model_sha=m_rev,
            dataset_sha=d_sha,
            parent_tag=parent_tag,
            scope=scope_tag,
            seq_len=seq_len,
            token_budget=tb,
            seed=seed,
            docs=docs_eval,
            model=model,
            tokenizer=tokenizer,
            indexer_bank=bank,
            p4_p5cfg=base_p4_cfg,
            device=device,
            lm_chunk=lm_chunk,
            query_chunk=qc,
            cooldown_s=cd,
            n_boot=n_boot,
            boot_seed=b_seed,
            baselines=baselines,
            p3_ref=p3_ref,
            sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
            batch_size=batch_size,
        )
        p4_g4_ref = (
            p4_ref
            if parent_tag == "g4_c2048_sink1"
            else _load_or_compute_p4_ref(
                cache_path=Path(cfg["phase4_checkpoints"]["p4_ref_cache_path"]),
                model_sha=m_rev,
                dataset_sha=d_sha,
                parent_tag="g4_c2048_sink1",
                scope=scope_tag,
                seq_len=seq_len,
                token_budget=tb,
                seed=seed,
                docs=docs_eval,
                model=model,
                tokenizer=tokenizer,
                indexer_bank=g4_bank,
                p4_p5cfg=g4_base_cfg,
                device=device,
                lm_chunk=lm_chunk,
                query_chunk=qc,
                cooldown_s=cd,
                n_boot=n_boot,
                boot_seed=b_seed,
                baselines=baselines,
                p3_ref=p3_ref,
                sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
                batch_size=batch_size,
            )
        )
        p5_res = evaluate_phase5_nll(
            label=f"{run_id}_{len_key}",
            model=model,
            tokenizer=tokenizer,
            indexer_bank=bank,
            docs=docs_eval,
            seq_len=seq_len,
            p5cfg=p5cfg,
            device=device,
            lm_head_chunk_size=lm_chunk,
            query_chunk_size=qc,
            cooldown_s=cd,
            bootstrap_resamples=n_boot,
            bootstrap_seed=b_seed,
            dense_adapter_doc_nlls=baselines["dense_adapter"]["per_doc_nll"],
            oracle_primary_doc_nlls=baselines[f"oracle_block_{bank.config.teacher_pool}"]["per_doc_nll"],
            oracle_r1_doc_nlls=baselines["oracle_r1"]["per_doc_nll"],
            p3_qsa_doc_nlls=p3_ref["per_doc_nll"],
            p4_parent_doc_nlls=p4_ref["per_doc_nll"],
            p4_g4_baseline_doc_nlls=p4_g4_ref["per_doc_nll"],
            recent_doc_nlls=baselines["recent"]["per_doc_nll"],
            random_doc_nlls=baselines[f"random_r{r}"]["per_doc_nll"],
            sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
            batch_size=batch_size,
        )
        if str(seq_len) not in ret_by_len:
            ret_by_len[str(seq_len)] = _evaluate_phase5_retrieval(
                model=model,
                tokenizer=tokenizer,
                indexer_bank=bank,
                dev_docs=dev_docs,
                seq_len=seq_len,
                p5cfg=p5cfg,
                ret_cfg=ret_cfg,
                query_chunk_size=qc,
                device=device,
                batch_size=batch_size,
            )

        p4_net = float((p4_ref.get("diagnostics_global") or {}).get("net_scored_targets_eligible_mean") or 1.0)
        p4_g4_net = float((p4_g4_ref.get("diagnostics_global") or {}).get("net_scored_targets_eligible_mean") or 1.0)
        p5_net = float((p5_res.get("diagnostics_global") or {}).get("net_scored_targets_eligible_mean") or 1.0)
        p5_stripped = _strip_per_doc(p5_res)
        p5_stripped["red_vs_p4_net"] = p4_net / p5_net if p5_net > 0 else None
        p5_stripped["red_vs_p4_g4_net"] = p4_g4_net / p5_net if p5_net > 0 else None

        by_length[len_key] = {
            "seq_len": seq_len,
            "scope": scope_tag,
            "num_docs": len(docs_eval),
            "dense_adapter": _strip_per_doc(baselines["dense_adapter"]),
            "phase3_qsa_g1": _strip_per_doc(p3_ref),
            "phase4_parent": _strip_per_doc(p4_ref),
            "phase4_g4_baseline": _strip_per_doc(p4_g4_ref),
            "phase5": p5_stripped,
        }
        print(
            f"[Phase5 {spec_name} s={seed} {len_key}] NLL={p5_res['mean_nll']:.4f} "
            f"dd={(p5_res.get('delta_total_vs_dense_adapter') or {}).get('mean', 0.0):+.5f} "
            f"dp4={(p5_res.get('delta_vs_phase4_parent') or {}).get('mean', 0.0):+.5f} "
            f"dp4g4={(p5_res.get('delta_vs_phase4_g4_baseline') or {}).get('mean', 0.0):+.5f} "
            f"red_p4g4={p5_stripped['red_vs_p4_g4_net']:.3f}x Ret={ret_by_len[str(seq_len)]['retrieval_em']:.4f}",
            flush=True,
        )

    g5 = cfg["gate5_criteria"]
    passed, gate5_checks = evaluate_gate5_checks(by_length, ret_by_len, g5)

    eval_payload = {
        "scope": "full",
        "phase": 5,
        "run_id": run_id,
        "seed": seed,
        "spec": spec_name,
        "spec_meta": spec_meta,
        "checkpoint_path": str(ckpt_path.as_posix()),
        "checkpoint_metadata": ckpt_meta,
        "gate5_passed": passed,
        "gate5_checks": gate5_checks,
        "by_length": by_length,
    }
    eval_path = use_dir / "eval_full.json"
    ret_path = use_dir / "retrieval.json"
    save_json(eval_path, eval_payload)
    save_json(ret_path, {"by_length": ret_by_len})

    manifest = make_run_record(
        run_id=run_id,
        phase=5,
        status="passed" if passed else "failed",
        seed=seed,
        environment=get_environment_info(device),
        config={
            **spec_meta,
            "block_size": r,
            "token_budget": tb,
            "sequence_lengths": seq_lens,
        },
        metrics={
            "nll_4096": by_length.get("4096", {}).get("phase5", {}).get("mean_nll"),
            "delta_dense_4096": (
                by_length.get("4096", {}).get("phase5", {}).get("delta_total_vs_dense_adapter") or {}
            ).get("mean"),
            "delta_p4_g4_4096": (
                by_length.get("4096", {}).get("phase5", {}).get("delta_vs_phase4_g4_baseline") or {}
            ).get("mean"),
            "red_vs_p4_g4_4096": by_length.get("4096", {}).get("phase5", {}).get("red_vs_p4_g4_net"),
            "retrieval_em_4096": ret_by_len.get("4096", {}).get("retrieval_em"),
            "gate5_checks": gate5_checks,
            "candidate_cache_end_bytes": max(
                int(v["phase5"].get("candidate_cache_end_bytes", 0)) for v in by_length.values()
            ),
        },
        failure_reason=None if passed else f"Failed Gate 5 checks: {[k for k, v in gate5_checks.items() if not v]}",
        artifact_paths=[str(eval_path), str(ret_path)],
    )
    save_run_manifest(use_dir, manifest, "manifest.yaml")
    del model
    empty_cache(device)
    return eval_payload


def _load_run_manifest(run_dir: Path) -> dict[str, Any]:
    """Load run manifest from manifest.yaml, legacy manifest.json/manifest.yaml, or manifest.json."""
    yaml_path = run_dir / "manifest.yaml"
    if yaml_path.is_file():
        return yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    legacy_nested = run_dir / "manifest.json" / "manifest.yaml"
    if legacy_nested.is_file():
        return yaml.safe_load(legacy_nested.read_text(encoding="utf-8"))
    json_path = run_dir / "manifest.json"
    if json_path.is_file():
        return json.loads(json_path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"No manifest.yaml or manifest.json found under {run_dir}")


def run_aggregate_phase5(
    *,
    config_path: Path,
    specs: list[str],
    out_path: Path = Path("runs/phase5_reuse/summary_3seeds.json"),
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seeds = [int(s) for s in cfg["seeds"]]
    g5 = cfg["gate5_criteria"]

    configs_summary: dict[str, Any] = {}
    for sp in specs:
        per_seed_eval: dict[int, dict[str, Any]] = {}
        per_seed_ret: dict[int, dict[str, Any]] = {}
        per_seed_man: dict[int, dict[str, Any]] = {}
        for s in seeds:
            rdir = Path(f"runs/phase5_reuse/{sp}_s{s}")
            with (rdir / "eval_full.json").open("r", encoding="utf-8") as f:
                per_seed_eval[s] = json.load(f)
            with (rdir / "retrieval.json").open("r", encoding="utf-8") as f:
                per_seed_ret[s] = json.load(f)
            per_seed_man[s] = _load_run_manifest(rdir)

        len_keys = list(per_seed_eval[seeds[0]]["by_length"].keys())
        by_len_agg: dict[str, Any] = {}
        for lk in len_keys:
            first_l = per_seed_eval[seeds[0]]["by_length"][lk]
            ret_k = str(first_l["seq_len"])
            nlls, dd, dp3, dp4, dp4_g4, mrs, crs, reuse_r, ref_r, raw_sc, beq, net_sc, rqsa, rp4, rp4_g4, rets = (
                [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], []
            )
            cc_peaks, cc_ends = [], []
            for s in seeds:
                p5 = per_seed_eval[s]["by_length"][lk]["phase5"]
                dg = p5.get("diagnostics_global") or {}
                df = p5.get("diagnostics_follower_layers") or {}
                nlls.append(float(p5["mean_nll"]))
                dd.append(float((p5.get("delta_total_vs_dense_adapter") or {}).get("mean", 0.0)))
                dp3.append(float((p5.get("delta_vs_phase3_qsa") or {}).get("mean", 0.0)))
                dp4.append(float((p5.get("delta_vs_phase4_parent") or {}).get("mean", 0.0)))
                dp4_g4_val = (p5.get("delta_vs_phase4_g4_baseline") or {}).get("mean")
                if dp4_g4_val is not None:
                    dp4_g4.append(float(dp4_g4_val))
                mrs.append(float(dg.get("mass_recall_eligible_mean", 0.0)))
                crs.append(float(dg.get("candidate_recall_eligible_mean", 0.0)))
                if df and df.get("reuse_rate_eligible") is not None:
                    reuse_r.append(float(df["reuse_rate_eligible"]))
                if df and df.get("refresh_rate_eligible") is not None:
                    ref_r.append(float(df["refresh_rate_eligible"]))
                raw_sc.append(float(dg.get("raw_scored_candidates_eligible_mean", 0.0)))
                beq.append(float(dg.get("decision_block_equiv_eligible_mean", 0.0)))
                net_sc.append(float(dg.get("net_scored_targets_eligible_mean", 0.0)))
                if dg.get("score_target_reduction_vs_qsa") is not None:
                    rqsa.append(float(dg["score_target_reduction_vs_qsa"]))
                if p5.get("red_vs_p4_net") is not None:
                    rp4.append(float(p5["red_vs_p4_net"]))
                if p5.get("red_vs_p4_g4_net") is not None:
                    rp4_g4.append(float(p5["red_vs_p4_g4_net"]))
                rets.append(float(per_seed_ret[s]["by_length"][ret_k]["retrieval_em"]))
                cc_peaks.append(int(p5.get("candidate_cache_peak_bytes", 0)))
                cc_ends.append(int(p5.get("candidate_cache_end_bytes", 0)))

            by_len_agg[lk] = {
                "seq_len": first_l["seq_len"],
                "scope": first_l["scope"],
                "num_docs": first_l["num_docs"],
                "aggregate": {
                    "nll": _mean_std(nlls),
                    "delta_total_vs_dense": _mean_std(dd),
                    "delta_vs_phase3_qsa": _mean_std(dp3),
                    "delta_vs_phase4_parent": _mean_std(dp4),
                    "delta_vs_phase4_g4_baseline": _mean_std(dp4_g4) if dp4_g4 else _mean_std(dp4),
                    "mass_recall_eligible": _mean_std(mrs),
                    "candidate_recall_eligible": _mean_std(crs),
                    "reuse_rate_followers": _mean_std(reuse_r) if reuse_r else None,
                    "refresh_rate_followers": _mean_std(ref_r) if ref_r else None,
                    "raw_scored_candidates_eligible": _mean_std(raw_sc),
                    "decision_block_equiv_eligible": _mean_std(beq),
                    "net_scored_targets_eligible": _mean_std(net_sc),
                    "score_target_reduction_vs_qsa": _mean_std(rqsa) if rqsa else None,
                    "score_target_reduction_vs_p4_net": _mean_std(rp4) if rp4 else None,
                    "score_target_reduction_vs_p4_g4_net": _mean_std(rp4_g4) if rp4_g4 else (_mean_std(rp4) if rp4 else None),
                    "retrieval_em": _mean_std(rets),
                    "candidate_cache_peak_bytes": max(cc_peaks),
                    "candidate_cache_end_bytes": max(cc_ends),
                },
            }

        # Evaluate Gate 5 criteria on 3-seed mean aggregates too
        agg_by_len_for_gate = {
            lk: {
                "phase5": {
                    "delta_total_vs_dense_adapter": bv["aggregate"]["delta_total_vs_dense"],
                    "delta_vs_phase4_parent": bv["aggregate"]["delta_vs_phase4_parent"],
                    "delta_vs_phase4_g4_baseline": bv["aggregate"]["delta_vs_phase4_g4_baseline"],
                    "red_vs_p4_net": (bv["aggregate"]["score_target_reduction_vs_p4_net"] or {}).get("mean"),
                    "red_vs_p4_g4_net": (bv["aggregate"]["score_target_reduction_vs_p4_g4_net"] or {}).get("mean"),
                    "diagnostics_global": {
                        "score_target_reduction_vs_qsa": (bv["aggregate"]["score_target_reduction_vs_qsa"] or {}).get("mean")
                    },
                }
            }
            for lk, bv in by_len_agg.items()
        }
        agg_ret_for_gate = {
            str(bv["seq_len"]): {"retrieval_em": bv["aggregate"]["retrieval_em"]["mean"]}
            for bv in by_len_agg.values()
        }
        agg_passed, agg_checks = evaluate_gate5_checks(agg_by_len_for_gate, agg_ret_for_gate, g5)

        configs_summary[sp] = {
            "spec_meta": per_seed_eval[seeds[0]]["spec_meta"],
            "all_seeds_passed": all(per_seed_man[s]["status"] == "passed" for s in seeds) and agg_passed,
            "aggregate_gate5_passed": agg_passed,
            "aggregate_gate5_checks": agg_checks,
            "seed_statuses": {str(s): per_seed_man[s]["status"] for s in seeds},
            "by_length": by_len_agg,
        }

    # Gate 5 verdict per AGENTS.md §10: enable direct reuse only on passing configs/layers, keep Phase 4 if failed
    passing = [sp for sp, v in configs_summary.items() if v["all_seeds_passed"]]
    summary = {
        "phase": 5,
        "description": cfg["description"],
        "model": cfg["model"]["repo_id"],
        "model_sha": cfg["model"]["revision"],
        "eval_dataset_sha": cfg["eval_corpus"]["dataset_sha"],
        "seeds": seeds,
        "gate5_criteria": g5,
        "passing_specs": passing,
        "fallback_phase4_config": "gad_g4_c2048_sink1",
        "configs_3seeds": configs_summary,
        "test_split_untouched": True,
    }
    save_json(out_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 Top-K reuse and adaptive sharing evaluation.")
    parser.add_argument(
        "--mode",
        choices=["pair-ablation", "layer-scan", "adaptive-ablation", "full", "aggregate"],
        required=True,
    )
    parser.add_argument("--config", type=Path, default=Path("configs/phase5.yaml"))
    parser.add_argument("--pairs", nargs="+", default=None)
    parser.add_argument("--spec", type=str, default="p5_selective_reuse_g4")
    parser.add_argument("--specs", nargs="+", default=[
        "p5_blanket_reuse_g4",
        "p5_selective_reuse_g4",
        "p5_adaptive_reuse_g4",
        "p5_adaptive_refresh",
    ])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--lengths", nargs="+", type=int, default=None)
    parser.add_argument("--no-full-8k", action="store_true")
    parser.add_argument("--batch-size", type=str, default="auto")
    parser.add_argument("--query-chunk-size", type=int, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--out-path", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    bs = parse_batch_size_arg(args.batch_size)
    if args.mode == "pair-ablation":
        run_pair_ablation(
            config_path=args.config,
            pairs=args.pairs,
            seed=args.seed,
            seq_len=args.seq_len,
            batch_size=bs,
            prefer_device=args.device,
            out_path=args.out_path or Path("runs/phase5_reuse/stage5a_pairs_s42.json"),
        )
    elif args.mode == "layer-scan":
        run_layer_scan(
            config_path=args.config,
            seed=args.seed,
            batch_size=bs,
            prefer_device=args.device,
            out_path=args.out_path,
        )
    elif args.mode == "adaptive-ablation":
        run_adaptive_ablation(
            config_path=args.config,
            seed=args.seed,
            batch_size=bs,
            prefer_device=args.device,
            out_path=args.out_path,
        )
    elif args.mode == "full":
        run_full_phase5_eval(
            config_path=args.config,
            spec_name=args.spec,
            seed=args.seed,
            lengths=args.lengths,
            full_8k=not args.no_full_8k,
            batch_size=bs,
            query_chunk_size=args.query_chunk_size,
            prefer_device=args.device,
            run_dir=args.run_dir,
        )
    elif args.mode == "aggregate":
        run_aggregate_phase5(
            config_path=args.config,
            specs=args.specs,
            out_path=args.out_path or Path("runs/phase5_reuse/summary_3seeds.json"),
        )


if __name__ == "__main__":
    main()
