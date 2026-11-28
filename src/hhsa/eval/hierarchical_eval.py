"""Phase 4 CSA2-style hierarchical search evaluation, screen grid, and 3-seed aggregator."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.hierarchical_indexer import (
    HierarchicalConfig,
    HierarchicalEvalDiagnostics,
    HierarchicalSparseAttentionBackend,
    estimate_hierarchical_scored_targets,
)
from hhsa.core.indexer import IndexerBank
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.eval.indexer_eval import (
    _load_or_compute_frozen_baselines,
    _paired_ci_if_aligned,
    evaluate_learned_indexer_nll,
)
from hhsa.eval.nll import compute_batch_nll, paired_bootstrap_ci, prepare_nll_batch
from hhsa.eval.oracle_eval import (
    _load_phase0_sdpa_doc_nlls,
    _select_balanced_docs,
    _select_screen_docs,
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


def _load_or_compute_p3_ref(
    *,
    cache_path: Path,
    model_sha: str,
    dataset_sha: str,
    scope: str,
    seq_len: int,
    token_budget: int,
    seed: int,
    docs: list[dict[str, Any]],
    model: torch.nn.Module,
    tokenizer: Any,
    indexer_bank: IndexerBank,
    device: torch.device,
    lm_chunk: int,
    query_chunk: int,
    cooldown_s: float,
    n_boot: int,
    boot_seed: int,
    baselines: dict[str, dict[str, Any]],
    sdpa_doc_nlls: dict[str, float],
    batch_size: int | str = "auto",
) -> dict[str, Any]:
    cache: dict[str, Any] = {}
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            cache = json.load(f)

    r = int(indexer_bank.config.block_size)
    pool = str(indexer_bank.config.teacher_pool)
    key = f"{model_sha}:{dataset_sha}:{scope}:N{seq_len}:K{token_budget}:r{r}:s{seed}"
    if key in cache:
        cand = cache[key]
        expected_ids = {d["doc_id"] for d in docs}
        if expected_ids.issubset(set(cand.get("per_doc_nll", {}).keys())):
            print(f"[P3 Ref] loaded cached Phase 3 independent QSA baseline for {key}", flush=True)
            return cand

    primary_oracle_key = "oracle_r1" if r == 1 else f"oracle_block_{pool}"
    p3_res = evaluate_learned_indexer_nll(
        label=f"p3_ref_r{r}_s{seed}_{scope}",
        model=model,
        tokenizer=tokenizer,
        indexer_bank=indexer_bank,
        docs=docs,
        seq_len=seq_len,
        token_budget=token_budget,
        device=device,
        lm_head_chunk_size=lm_chunk,
        query_chunk_size=query_chunk,
        cooldown_s=cooldown_s,
        bootstrap_resamples=n_boot,
        bootstrap_seed=boot_seed,
        dense_adapter_doc_nlls=baselines["dense_adapter"]["per_doc_nll"],
        oracle_primary_doc_nlls=baselines[primary_oracle_key]["per_doc_nll"],
        oracle_r1_doc_nlls=baselines["oracle_r1"]["per_doc_nll"],
        recent_doc_nlls=baselines["recent"]["per_doc_nll"],
        random_doc_nlls=baselines[f"random_r{r}"]["per_doc_nll"],
        sdpa_doc_nlls=sdpa_doc_nlls,
        batch_size=batch_size,
    )
    cache[key] = p3_res
    save_json(cache_path, cache)
    return p3_res


@torch.no_grad()
def evaluate_hierarchical_nll(
    *,
    label: str,
    model: torch.nn.Module,
    tokenizer: Any,
    indexer_bank: IndexerBank,
    docs: list[dict[str, Any]],
    seq_len: int,
    hcfg: HierarchicalConfig,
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
    recent_doc_nlls: dict[str, float] | None = None,
    random_doc_nlls: dict[str, float] | None = None,
    sdpa_doc_nlls: dict[str, float] | None = None,
    batch_size: int | str = "auto",
) -> dict[str, Any]:
    r = int(indexer_bank.config.block_size)
    pool = str(indexer_bank.config.teacher_pool)
    indexer_bank.eval()
    diag = HierarchicalEvalDiagnostics(
        token_budget=hcfg.token_budget,
        candidate_budget=hcfg.candidate_budget,
        group_size=hcfg.group_size,
        block_size=r,
        teacher_pool=pool,
        warmup_full_layers=hcfg.warmup_full_layers,
        mandatory_sink_blocks=hcfg.mandatory_sink_blocks,
        collect_quantiles=True,
    )
    backend = HierarchicalSparseAttentionBackend(
        indexer_bank=indexer_bank,
        config=hcfg,
        diagnostics=diag,
    )
    adapter = Qwen3Adapter(query_chunk_size=query_chunk_size, attention_backend=backend)
    adapter.install(model)

    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    if docs:
        sample_ids = tokenizer.encode(docs[0]["text"], add_special_tokens=False)[:seq_len]

        def _probe_hier(cand_b: int, qc_probe: int) -> None:
            adapter.set_query_chunk_size(qc_probe)
            ids_t, mask_t = prepare_nll_batch([sample_ids] * cand_b, device, pad_token_id=pad_id)
            with adapter.request_context(request_id=f"{label}:probe_b{cand_b}"):
                _ = compute_batch_nll(
                    model, ids_t, attention_mask=mask_t, lm_head_chunk_size=lm_head_chunk_size
                )

        probe = probe_optimal_batch_size(
            device=device,
            mode=f"hier_g{hcfg.group_size}_c{hcfg.candidate_budget}",
            seq_len=seq_len,
            probe_fn=_probe_hier,
            requested_batch_size=batch_size,
            configured_query_chunk_size=query_chunk_size,
            configured_cooldown_s=cooldown_s,
            max_items=len(docs),
            profile_key=f"hier_g{hcfg.group_size}_c{hcfg.candidate_budget}_{type(model).__name__}",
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

    per_doc: dict[str, float] = {}
    nll_list: list[float] = []
    domain_nlls: dict[str, list[float]] = {}
    total_loss_sum = 0.0
    total_tokens = 0
    doc_times: list[float] = []

    reset_peak_memory_stats(device)
    try:
        for b_start in range(0, len(docs), eff_b):
            b_docs = docs[b_start : b_start + eff_b]
            t0 = time.perf_counter()
            toks_list = [
                tokenizer.encode(d["text"], add_special_tokens=False)[:seq_len] for d in b_docs
            ]
            input_ids, attn_mask = prepare_nll_batch(toks_list, device, pad_token_id=pad_id)
            with adapter.request_context(request_id=f"{label}:b{b_start}"):
                batch_res = compute_batch_nll(
                    model,
                    input_ids,
                    attention_mask=attn_mask,
                    lm_head_chunk_size=lm_head_chunk_size,
                )
            synchronize(device)
            dt = time.perf_counter() - t0
            doc_times.append(dt)

            for doc, (nll, n_tok) in zip(b_docs, batch_res):
                per_doc[doc["doc_id"]] = nll
                nll_list.append(nll)
                domain_nlls.setdefault(doc["domain"], []).append(nll)
                total_loss_sum += nll * n_tok
                total_tokens += n_tok
            cc = adapter.get_candidate_cache()
            if cc is not None:
                assert cc.memory_bytes() == 0, f"CandidateCache leaked {cc.memory_bytes()} bytes"
            if eff_cooldown > 0.0:
                time.sleep(eff_cooldown)
    finally:
        adapter.uninstall(model)

    peak_alloc = max_memory_allocated(device)
    peak_resv = max_memory_reserved(device)

    tw_nll = total_loss_sum / total_tokens
    doc_mean, ci_lo, ci_hi = paired_bootstrap_ci(
        nll_list, n_resamples=bootstrap_resamples, seed=bootstrap_seed
    )

    ci_kwargs = {"n_resamples": bootstrap_resamples, "seed": bootstrap_seed}
    d_total_adapt = _paired_ci_if_aligned(nll_list, docs, dense_adapter_doc_nlls, **ci_kwargs)
    d_total_sdpa = _paired_ci_if_aligned(nll_list, docs, sdpa_doc_nlls, **ci_kwargs)
    d_idx_add = _paired_ci_if_aligned(nll_list, docs, oracle_primary_doc_nlls, **ci_kwargs)
    d_vs_p3 = _paired_ci_if_aligned(nll_list, docs, p3_qsa_doc_nlls, **ci_kwargs)
    d_vs_oracle_r1 = _paired_ci_if_aligned(nll_list, docs, oracle_r1_doc_nlls, **ci_kwargs)
    d_vs_recent = _paired_ci_if_aligned(nll_list, docs, recent_doc_nlls, **ci_kwargs)
    d_vs_random = _paired_ci_if_aligned(nll_list, docs, random_doc_nlls, **ci_kwargs)

    d_sparsity: dict[str, Any] | None = None
    if dense_adapter_doc_nlls and oracle_primary_doc_nlls:
        o_vals = [oracle_primary_doc_nlls[d["doc_id"]] for d in docs if d["doc_id"] in oracle_primary_doc_nlls]
        d_vals = [dense_adapter_doc_nlls[d["doc_id"]] for d in docs if d["doc_id"] in dense_adapter_doc_nlls]
        if len(o_vals) == len(docs) and len(d_vals) == len(docs):
            sm, slo, shi = paired_bootstrap_ci(o_vals, d_vals, **ci_kwargs)
            d_sparsity = {"mean": float(sm), "ci_95": [float(slo), float(shi)]}

    max_abs_diff_vs_p3: float | None = None
    if p3_qsa_doc_nlls:
        diffs = [
            abs(per_doc[d["doc_id"]] - p3_qsa_doc_nlls[d["doc_id"]])
            for d in docs
            if d["doc_id"] in p3_qsa_doc_nlls
        ]
        if len(diffs) == len(docs):
            max_abs_diff_vs_p3 = float(max(diffs))

    diag_sum = diag.summary()
    diag_global = diag_sum.get("global") or {}
    diag_reindex = diag_sum.get("reindex_layers") or {}
    by_domain = {
        dom: {
            "num_docs": len(vals),
            "nll_mean": float(sum(vals) / len(vals)),
            "ppl": math.exp(sum(vals) / len(vals)),
        }
        for dom, vals in sorted(domain_nlls.items())
    }

    dt_s = f"{d_total_adapt['mean']:+.4f}" if d_total_adapt else "n/a"
    dp3_s = f"{d_vs_p3['mean']:+.4f}" if d_vs_p3 else "n/a"
    mr_v = diag_global.get("mass_recall_eligible_mean")
    pcr_v = diag_reindex.get("pool_candidate_recall_eligible_mean")
    pmr_v = diag_reindex.get("pool_mass_recall_eligible_mean")
    red_q = diag_global.get("score_target_reduction_vs_qsa")
    mr_s = f"{mr_v:.4f}" if mr_v is not None else "n/a"
    pcr_s = f"{pcr_v:.4f}" if pcr_v is not None else "n/a"
    pmr_s = f"{pmr_v:.4f}" if pmr_v is not None else "n/a"
    rq_s = f"{red_q:.2f}x" if red_q is not None else "n/a"
    print(
        f"[{label} N={seq_len} n={len(docs)}] nll={tw_nll:.4f} ppl={math.exp(tw_nll):.3f} "
        f"Δdense={dt_s} Δp3={dp3_s} mass_rec={mr_s} pool_cr={pcr_s} pool_mr={pmr_s} "
        f"red_qsa={rq_s} ({sum(doc_times):.1f}s)",
        flush=True,
    )

    return {
        "label": label,
        "seq_len": seq_len,
        "status": "ok",
        "num_docs": len(docs),
        "total_eval_tokens": total_tokens,
        "token_budget": hcfg.token_budget,
        "candidate_budget": hcfg.candidate_budget,
        "group_size": hcfg.group_size,
        "warmup_full_layers": hcfg.warmup_full_layers,
        "mandatory_sink_blocks": hcfg.mandatory_sink_blocks,
        "batch_size": eff_b,
        "query_chunk_size": eff_qc,
        "block_size": r,
        "teacher_pool": pool,
        "token_weighted_nll": tw_nll,
        "ppl": math.exp(tw_nll),
        "doc_mean_nll": doc_mean,
        "ci_95": [ci_lo, ci_hi],
        "delta_total_vs_dense_adapter": d_total_adapt,
        "delta_total_vs_phase0_sdpa": d_total_sdpa,
        "delta_sparsity_oracle_vs_dense": d_sparsity,
        "delta_indexer_additional_vs_oracle": d_idx_add,
        "delta_vs_phase3_qsa": d_vs_p3,
        "max_abs_doc_nll_diff_vs_phase3_qsa": max_abs_diff_vs_p3,
        "delta_vs_token_oracle_r1": d_vs_oracle_r1,
        "delta_vs_recent": d_vs_recent,
        "delta_vs_random": d_vs_random,
        "diagnostics_global": diag_global,
        "diagnostics_full_layers": diag_sum.get("full_layers"),
        "diagnostics_reindex_layers": diag_reindex,
        "diagnostics_layers": diag_sum.get("layers"),
        "candidate_cache_peak_bytes": diag_sum.get("candidate_cache_peak_bytes"),
        "candidate_cache_end_bytes": diag_sum.get("candidate_cache_end_bytes"),
        "by_domain": by_domain,
        "peak_vram_allocated_bytes": peak_alloc,
        "peak_vram_reserved_bytes": peak_resv,
        "elapsed_seconds": float(sum(doc_times)),
        "per_doc_nll": per_doc,
    }


@torch.no_grad()
def _evaluate_retrieval(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    indexer_bank: IndexerBank,
    dev_docs: list[dict[str, Any]],
    seq_len: int,
    hcfg: HierarchicalConfig,
    ret_cfg: dict[str, Any],
    query_chunk_size: int,
    device: torch.device,
    batch_size: int | str = "auto",
) -> dict[str, Any]:
    backend = HierarchicalSparseAttentionBackend(indexer_bank=indexer_bank, config=hcfg)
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
        cc_ephem = adapter.get_candidate_cache()
        if cc_ephem is not None:
            assert cc_ephem.memory_bytes() == 0
    finally:
        adapter.uninstall(model)
    return res


def _load_model_and_ckpt(
    cfg: dict[str, Any],
    seed: int,
    prefer_device: str | None,
    checkpoint_path: Path | None = None,
) -> tuple[torch.device, dict[str, Any], Any, torch.nn.Module, IndexerBank, dict[str, Any]]:
    set_seed(seed)
    device = get_device(prefer_device)
    env_info = get_environment_info(device)

    model_repo = cfg["model"]["repo_id"]
    model_rev = cfg["model"]["revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_repo, revision=model_rev)
    dtype = torch.bfloat16 if device.type in ("xpu", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_repo, revision=model_rev, dtype=dtype, attn_implementation="eager"
    ).to(device)
    model.eval()

    ckpt_cfg = cfg["phase3_checkpoints"]
    ckpt_path = checkpoint_path if checkpoint_path is not None else (
        Path(ckpt_cfg["dir"]) / ckpt_cfg["template"].format(seed=seed)
    )
    indexer_bank, ckpt_meta = IndexerBank.load_checkpoint(ckpt_path, map_location=device)
    indexer_bank = indexer_bank.to(device=device, dtype=torch.float32)
    indexer_bank.eval()
    return device, env_info, tokenizer, model, indexer_bank, ckpt_meta


def run_screen_grid(
    *,
    config_path: Path,
    seed: int = 42,
    out_path: Path = Path("runs/phase4_hierarchical/screen_grid_s42.json"),
    include_8k: bool = True,
    batch_size: int | str = "auto",
    prefer_device: str | None = None,
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device, env_info, tokenizer, model, indexer_bank, ckpt_meta = _load_model_and_ckpt(
        cfg, seed, prefer_device
    )
    model_rev = cfg["model"]["revision"]
    ec_cfg = cfg["eval_corpus"]
    dataset_sha = ec_cfg["dataset_sha"]
    token_budget = int(cfg["indexer"]["token_budget"])
    lm_chunk = int(cfg["eval"]["lm_head_chunk_size"])
    n_boot = int(cfg["eval"]["bootstrap_resamples"])
    boot_seed = int(cfg["eval"]["bootstrap_seed"])
    ret_cfg = cfg["eval"]["retrieval"]
    safety = cfg.get("gpu_safety", {})
    cooldown_s = float(safety.get("inter_doc_cooldown_ms", 100)) / 1000.0
    chunk_map = {int(k): int(v) for k, v in safety.get("chunk_sizes", {}).items()}
    eval_seed = int(cfg["hierarchical"]["seeds"][0])

    dev_docs = load_corpus_split(Path(ec_cfg["dir"]), ec_cfg["split"])
    sdpa_by_len = _load_phase0_sdpa_doc_nlls(Path("runs/phase0_baseline_qwen3_0.6b/nll_results.json"))
    baselines_cache_path = Path(cfg["phase3_checkpoints"]["baselines_cache_path"])
    p3_ref_cache_path = Path("runs/phase4_hierarchical/p3_ref_cache.json")

    payload: dict[str, Any] = {}
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

    payload.update(
        {
            "phase": 4,
            "seed": seed,
            "model_sha": model_rev,
            "dataset_sha": dataset_sha,
            "token_budget": token_budget,
            "block_size": int(indexer_bank.config.block_size),
            "environment": env_info,
        }
    )
    sanity = payload.setdefault("c_ge_n_sanity", {})
    grid_res = payload.setdefault("grid", {})
    refs_summary = payload.setdefault("screen_references", {})

    r = int(indexer_bank.config.block_size)
    pool = str(indexer_bank.config.teacher_pool)
    primary_oracle_key = f"oracle_block_{pool}"

    seq_lens = [2048, 4096]
    if include_8k:
        seq_lens.append(8192)

    group_sizes = [int(g) for g in cfg["hierarchical"]["screen_grid"]["group_sizes"]]
    cand_budgets = [int(c) for c in cfg["hierarchical"]["screen_grid"]["candidate_budgets"]]

    for seq_len in seq_lens:
        qc = chunk_map.get(seq_len, 128)
        eligible = [d for d in dev_docs if int(d["token_count"]) >= seq_len]
        scope_tag = "balanced12" if seq_len == 8192 else "screen"
        docs_eval = (
            _select_balanced_docs(eligible, max_docs=12)
            if seq_len == 8192
            else _select_screen_docs(eligible, int(ec_cfg["screen_docs_per_domain"]), seq_len)
        )

        baselines = _load_or_compute_frozen_baselines(
            cache_path=baselines_cache_path,
            model_sha=model_rev,
            dataset_sha=dataset_sha,
            scope=scope_tag,
            seq_len=seq_len,
            token_budget=token_budget,
            block_size=r,
            seed=eval_seed,
            docs=docs_eval,
            model=model,
            tokenizer=tokenizer,
            device=device,
            lm_chunk=lm_chunk,
            query_chunk=qc,
            cooldown_s=cooldown_s,
            n_boot=n_boot,
            boot_seed=boot_seed,
            sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
            batch_size=batch_size,
        )
        p3_ref = _load_or_compute_p3_ref(
            cache_path=p3_ref_cache_path,
            model_sha=model_rev,
            dataset_sha=dataset_sha,
            scope=scope_tag,
            seq_len=seq_len,
            token_budget=token_budget,
            seed=seed,
            docs=docs_eval,
            model=model,
            tokenizer=tokenizer,
            indexer_bank=indexer_bank,
            device=device,
            lm_chunk=lm_chunk,
            query_chunk=qc,
            cooldown_s=cooldown_s,
            n_boot=n_boot,
            boot_seed=boot_seed,
            baselines=baselines,
            sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
            batch_size=batch_size,
        )
        refs_summary[str(seq_len)] = {
            "num_docs": len(docs_eval),
            "dense_adapter": _strip_per_doc(baselines["dense_adapter"]),
            "oracle_r1": _strip_per_doc(baselines["oracle_r1"]),
            "oracle_block_sum": _strip_per_doc(baselines["oracle_block_sum"]),
            "phase3_qsa_g1": _strip_per_doc(p3_ref),
            "recent": _strip_per_doc(baselines["recent"]),
            f"random_r{r}": _strip_per_doc(baselines[f"random_r{r}"]),
        }

        # Exact C >= N sanity check at 2048 and 4096
        if seq_len in (2048, 4096) and str(seq_len) not in sanity:
            hcfg_eq = HierarchicalConfig(
                group_size=2, candidate_budget=seq_len, token_budget=token_budget
            )
            eq_res = evaluate_hierarchical_nll(
                label=f"p4_sanity_g2_c{seq_len}",
                model=model,
                tokenizer=tokenizer,
                indexer_bank=indexer_bank,
                docs=docs_eval,
                seq_len=seq_len,
                hcfg=hcfg_eq,
                device=device,
                lm_head_chunk_size=lm_chunk,
                query_chunk_size=qc,
                cooldown_s=cooldown_s,
                bootstrap_resamples=n_boot,
                bootstrap_seed=boot_seed,
                dense_adapter_doc_nlls=baselines["dense_adapter"]["per_doc_nll"],
                oracle_primary_doc_nlls=baselines[primary_oracle_key]["per_doc_nll"],
                oracle_r1_doc_nlls=baselines["oracle_r1"]["per_doc_nll"],
                p3_qsa_doc_nlls=p3_ref["per_doc_nll"],
                recent_doc_nlls=baselines["recent"]["per_doc_nll"],
                random_doc_nlls=baselines[f"random_r{r}"]["per_doc_nll"],
                sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
                batch_size=batch_size,
            )
            sanity[str(seq_len)] = _strip_per_doc(eq_res)
            save_json(out_path, payload)

        active_budgets = [c for c in cand_budgets if c < seq_len]
        len_grid = grid_res.setdefault(str(seq_len), {})
        for g in group_sizes:
            for c_bud in active_budgets:
                pair_key = f"g{g}_c{c_bud}"
                if pair_key in len_grid and "nll" in len_grid[pair_key] and "retrieval" in len_grid[pair_key]:
                    print(f"[ScreenGrid N={seq_len}] skipping cached {pair_key}", flush=True)
                    continue
                hcfg = HierarchicalConfig(
                    group_size=g,
                    candidate_budget=c_bud,
                    token_budget=token_budget,
                    release_after_group=bool(cfg["hierarchical"].get("release_after_group", True)),
                )
                nll_res = evaluate_hierarchical_nll(
                    label=f"p4_scr_{pair_key}_s{seed}",
                    model=model,
                    tokenizer=tokenizer,
                    indexer_bank=indexer_bank,
                    docs=docs_eval,
                    seq_len=seq_len,
                    hcfg=hcfg,
                    device=device,
                    lm_head_chunk_size=lm_chunk,
                    query_chunk_size=qc,
                    cooldown_s=cooldown_s,
                    bootstrap_resamples=n_boot,
                    bootstrap_seed=boot_seed,
                    dense_adapter_doc_nlls=baselines["dense_adapter"]["per_doc_nll"],
                    oracle_primary_doc_nlls=baselines[primary_oracle_key]["per_doc_nll"],
                    oracle_r1_doc_nlls=baselines["oracle_r1"]["per_doc_nll"],
                    p3_qsa_doc_nlls=p3_ref["per_doc_nll"],
                    recent_doc_nlls=baselines["recent"]["per_doc_nll"],
                    random_doc_nlls=baselines[f"random_r{r}"]["per_doc_nll"],
                    sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
                    batch_size=batch_size,
                )
                ret_res = _evaluate_retrieval(
                    model=model,
                    tokenizer=tokenizer,
                    indexer_bank=indexer_bank,
                    dev_docs=dev_docs,
                    seq_len=seq_len,
                    hcfg=hcfg,
                    ret_cfg=ret_cfg,
                    query_chunk_size=qc,
                    device=device,
                    batch_size=batch_size,
                )
                len_grid[pair_key] = {
                    "group_size": g,
                    "candidate_budget": c_bud,
                    "nll": _strip_per_doc(nll_res),
                    "retrieval": ret_res,
                    "analytical": estimate_hierarchical_scored_targets(
                        num_layers=indexer_bank.num_layers,
                        seq_len=seq_len,
                        block_size=r,
                        candidate_budget=c_bud,
                        group_size=g,
                    ),
                }
                save_json(out_path, payload)

    del model, indexer_bank
    empty_cache(device)
    return payload


def run_full_eval(
    *,
    config_path: Path,
    group_size: int,
    candidate_budget: int,
    seed: int,
    warmup_full_layers: int = 0,
    mandatory_sink_blocks: int = 0,
    checkpoint_path: Path | None = None,
    run_dir: Path | None = None,
    include_8k: bool = True,
    lengths: list[int] | None = None,
    full_8k: bool = False,
    cooldown_ms: float | None = None,
    query_chunk_size: int | None = None,
    batch_size: int | str = "auto",
    prefer_device: str | None = None,
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device, env_info, tokenizer, model, indexer_bank, ckpt_meta = _load_model_and_ckpt(
        cfg, seed, prefer_device, checkpoint_path=checkpoint_path
    )
    model_rev = cfg["model"]["revision"]
    ec_cfg = cfg["eval_corpus"]
    dataset_sha = ec_cfg["dataset_sha"]
    token_budget = int(cfg["indexer"]["token_budget"])
    lm_chunk = int(cfg["eval"]["lm_head_chunk_size"])
    n_boot = int(cfg["eval"]["bootstrap_resamples"])
    boot_seed = int(cfg["eval"]["bootstrap_seed"])
    ret_cfg = cfg["eval"]["retrieval"]
    safety = cfg.get("gpu_safety", {})
    cooldown_s = (
        float(cooldown_ms) / 1000.0
        if cooldown_ms is not None
        else float(safety.get("inter_doc_cooldown_ms", 100)) / 1000.0
    )
    chunk_map = {int(k): int(v) for k, v in safety.get("chunk_sizes", {}).items()}
    eval_seed = int(cfg["hierarchical"]["seeds"][0])

    r = int(indexer_bank.config.block_size)
    pool = str(indexer_bank.config.teacher_pool)
    primary_oracle_key = f"oracle_block_{pool}"
    hcfg = HierarchicalConfig(
        group_size=group_size,
        candidate_budget=candidate_budget,
        token_budget=token_budget,
        release_after_group=bool(cfg["hierarchical"].get("release_after_group", True)),
        warmup_full_layers=warmup_full_layers,
        mandatory_sink_blocks=mandatory_sink_blocks,
    )
    hcfg.validate()

    if run_dir is None:
        w_tag = f"w{warmup_full_layers}_" if warmup_full_layers > 0 else ""
        s_tag = f"_sink{mandatory_sink_blocks}" if mandatory_sink_blocks > 0 else ""
        run_dir = Path(
            f"runs/phase4_hierarchical/p4_{w_tag}g{group_size}_c{candidate_budget}{s_tag}_s{seed}"
        )
    run_id = run_dir.name

    dev_docs = load_corpus_split(Path(ec_cfg["dir"]), ec_cfg["split"])
    sdpa_by_len = _load_phase0_sdpa_doc_nlls(Path("runs/phase0_baseline_qwen3_0.6b/nll_results.json"))
    baselines_cache_path = Path(cfg["phase3_checkpoints"]["baselines_cache_path"])
    p3_ref_cache_path = Path("runs/phase4_hierarchical/p3_ref_cache.json")

    if lengths is not None:
        seq_lens = [int(x) for x in lengths]
    else:
        seq_lens = [2048, 4096]
        if include_8k:
            seq_lens.append(8192)

    eval_tasks: list[tuple[str, int, str]] = []
    for sl in seq_lens:
        sc = "balanced12" if sl == 8192 else "full"
        eval_tasks.append((str(sl), sl, sc))
        if sl == 8192 and full_8k:
            eval_tasks.append(("8192_full", 8192, "full"))

    # Keep default Phase 3 seed checkpoint for P3 reference parity even when evaluating custom ckpt
    p3_ckpt_default = (
        Path(cfg["phase3_checkpoints"]["dir"])
        / cfg["phase3_checkpoints"]["template"].format(seed=seed)
    )
    if checkpoint_path is not None and p3_ckpt_default.exists():
        p3_ref_bank, _ = IndexerBank.load_checkpoint(p3_ckpt_default, map_location=device)
        p3_ref_bank = p3_ref_bank.to(device=device, dtype=torch.float32)
        p3_ref_bank.eval()
    else:
        p3_ref_bank = indexer_bank

    by_length: dict[str, Any] = {}
    ret_by_len: dict[str, Any] = {}
    for len_key, seq_len, scope_tag in eval_tasks:
        qc = int(query_chunk_size) if query_chunk_size is not None else chunk_map.get(seq_len, 128)
        eligible = [d for d in dev_docs if int(d["token_count"]) >= seq_len]
        docs_eval = _select_balanced_docs(eligible, max_docs=12) if scope_tag == "balanced12" else eligible

        baselines = _load_or_compute_frozen_baselines(
            cache_path=baselines_cache_path,
            model_sha=model_rev,
            dataset_sha=dataset_sha,
            scope=scope_tag,
            seq_len=seq_len,
            token_budget=token_budget,
            block_size=r,
            seed=eval_seed,
            docs=docs_eval,
            model=model,
            tokenizer=tokenizer,
            device=device,
            lm_chunk=lm_chunk,
            query_chunk=qc,
            cooldown_s=cooldown_s,
            n_boot=n_boot,
            boot_seed=boot_seed,
            sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
            batch_size=batch_size,
        )
        p3_ref = _load_or_compute_p3_ref(
            cache_path=p3_ref_cache_path,
            model_sha=model_rev,
            dataset_sha=dataset_sha,
            scope=scope_tag,
            seq_len=seq_len,
            token_budget=token_budget,
            seed=seed,
            docs=docs_eval,
            model=model,
            tokenizer=tokenizer,
            indexer_bank=p3_ref_bank,
            device=device,
            lm_chunk=lm_chunk,
            query_chunk=qc,
            cooldown_s=cooldown_s,
            n_boot=n_boot,
            boot_seed=boot_seed,
            baselines=baselines,
            sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
            batch_size=batch_size,
        )

        hier_res = evaluate_hierarchical_nll(
            label=f"{run_id}_{len_key}",
            model=model,
            tokenizer=tokenizer,
            indexer_bank=indexer_bank,
            docs=docs_eval,
            seq_len=seq_len,
            hcfg=hcfg,
            device=device,
            lm_head_chunk_size=lm_chunk,
            query_chunk_size=qc,
            cooldown_s=cooldown_s,
            bootstrap_resamples=n_boot,
            bootstrap_seed=boot_seed,
            dense_adapter_doc_nlls=baselines["dense_adapter"]["per_doc_nll"],
            oracle_primary_doc_nlls=baselines[primary_oracle_key]["per_doc_nll"],
            oracle_r1_doc_nlls=baselines["oracle_r1"]["per_doc_nll"],
            p3_qsa_doc_nlls=p3_ref["per_doc_nll"],
            recent_doc_nlls=baselines["recent"]["per_doc_nll"],
            random_doc_nlls=baselines[f"random_r{r}"]["per_doc_nll"],
            sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
            batch_size=batch_size,
        )
        if str(seq_len) not in ret_by_len:
            ret_res = _evaluate_retrieval(
                model=model,
                tokenizer=tokenizer,
                indexer_bank=indexer_bank,
                dev_docs=dev_docs,
                seq_len=seq_len,
                hcfg=hcfg,
                ret_cfg=ret_cfg,
                query_chunk_size=qc,
                device=device,
                batch_size=batch_size,
            )
            ret_by_len[str(seq_len)] = ret_res

        by_length[len_key] = {
            "seq_len": seq_len,
            "scope": scope_tag,
            "num_docs": len(docs_eval),
            "dense_adapter": _strip_per_doc(baselines["dense_adapter"]),
            "oracle_r1": _strip_per_doc(baselines["oracle_r1"]),
            "oracle_block_sum": _strip_per_doc(baselines["oracle_block_sum"]),
            "oracle_block_max": _strip_per_doc(baselines["oracle_block_max"]),
            "phase3_qsa_g1": _strip_per_doc(p3_ref),
            "hierarchical": _strip_per_doc(hier_res),
            "recent": _strip_per_doc(baselines["recent"]),
            f"random_r{r}": _strip_per_doc(baselines[f"random_r{r}"]),
            "analytical": estimate_hierarchical_scored_targets(
                num_layers=indexer_bank.num_layers,
                seq_len=seq_len,
                block_size=r,
                candidate_budget=candidate_budget,
                group_size=group_size,
                warmup_full_layers=warmup_full_layers,
            ),
        }

    eval_payload = {
        "scope": "full",
        "phase": 4,
        "run_id": run_id,
        "seed": seed,
        "group_size": group_size,
        "candidate_budget": candidate_budget,
        "warmup_full_layers": warmup_full_layers,
        "mandatory_sink_blocks": mandatory_sink_blocks,
        "token_budget": token_budget,
        "block_size": r,
        "teacher_pool": pool,
        "checkpoint_path": str(checkpoint_path.as_posix()) if checkpoint_path else str(p3_ckpt_default.as_posix()),
        "checkpoint_metadata": ckpt_meta,
        "by_length": by_length,
    }
    eval_path = run_dir / "eval_full.json"
    ret_path = run_dir / "retrieval.json"
    save_json(eval_path, eval_payload)
    save_json(ret_path, {"checkpoint_metadata": ckpt_meta, "by_length": ret_by_len})

    gate_cfg = cfg["gate4_criteria"]
    max_dnll_dense = float(gate_cfg.get("max_delta_nll_vs_dense", 0.03))
    max_dnll_p3 = float(gate_cfg.get("max_delta_nll_vs_phase3", 0.03))
    max_ret_drop = float(gate_cfg.get("max_retrieval_em_drop_pp", 2.0))
    min_red = float(gate_cfg.get("min_score_reduction_vs_qsa_at_4k", 1.05))

    ref_key = "4096" if "4096" in by_length else list(by_length.keys())[-1]
    h_ref = by_length[ref_key]["hierarchical"]
    d4_g = h_ref.get("diagnostics_global") or {}
    d4_r = h_ref.get("diagnostics_reindex_layers") or {}

    checks: list[bool] = []
    for req_len in ("2048", "4096"):
        if req_len in by_length:
            hl = by_length[req_len]["hierarchical"]
            checks.append((hl.get("delta_total_vs_dense_adapter") or {}).get("mean", 999.0) <= max_dnll_dense)
            checks.append((hl.get("delta_vs_phase3_qsa") or {}).get("mean", 999.0) <= max_dnll_p3)
            rem = float(ret_by_len[req_len].get("retrieval_em") or 0.0)
            checks.append((1.0 - rem) * 100.0 <= max_ret_drop)
    checks.append(float(d4_g.get("score_target_reduction_vs_qsa") or 0.0) >= min_red)
    passed = bool(checks) and all(checks)

    manifest = make_run_record(
        run_id=run_id,
        phase=4,
        parent_run=ckpt_meta.get("run_id") or f"p3_r4_qsa_5m_s{seed}",
        status="passed" if passed else "failed",
        seed=seed,
        environment=env_info,
        model_sha=model_rev,
        tokenizer_sha=model_rev,
        dataset_sha=dataset_sha,
        config={
            "dtype": "bf16_backbone_fp32_indexer" if device.type in ("xpu", "cuda") else "fp32",
            "sequence_length": by_length[ref_key]["seq_len"],
            "block_size": r,
            "token_budget": token_budget,
            "candidate_budget": candidate_budget,
            "group_size": group_size,
            "warmup_full_layers": warmup_full_layers,
            "mandatory_sink_blocks": mandatory_sink_blocks,
            "sparse_layers": indexer_bank.layer_indices,
            "kv_mode": "independent",
            "train_tokens": int(ckpt_meta.get("tokens_seen", 0)),
        },
        metrics={
            "nll": h_ref.get("token_weighted_nll"),
            "ppl": h_ref.get("ppl"),
            "retrieval_em": ret_by_len[ref_key].get("retrieval_em"),
            "mass_recall": d4_g.get("mass_recall_eligible_mean"),
            "candidate_recall": d4_r.get("pool_candidate_recall_eligible_mean"),
            "prefill_ms": None,
            "decode_ms_per_token": None,
            "peak_vram_bytes": h_ref.get("peak_vram_allocated_bytes"),
            "kv_bytes_per_token": None,
        },
        artifact_paths=[str(eval_path.as_posix()), str(ret_path.as_posix())],
        command=(
            f"uv run python -m hhsa.eval.hierarchical_eval --config {config_path.as_posix()} "
            f"--mode full --group-size {group_size} --candidate-budget {candidate_budget} "
            f"--warmup-full-layers {warmup_full_layers} --mandatory-sink-blocks {mandatory_sink_blocks} "
            f"--seed {seed}"
        ),
        notes=(
            f"CSA2 hierarchical w={warmup_full_layers}, g={group_size}, C={candidate_budget}, sink={mandatory_sink_blocks}: "
            f"N={ref_key} Δdense={(h_ref.get('delta_total_vs_dense_adapter') or {}).get('mean'):+.4f}, "
            f"Δp3={(h_ref.get('delta_vs_phase3_qsa') or {}).get('mean'):+.4f}, "
            f"PoolCR={d4_r.get('pool_candidate_recall_eligible_mean'):.4f}, "
            f"PoolMR={d4_r.get('pool_mass_recall_eligible_mean'):.4f}, "
            f"red_vs_qsa={d4_g.get('score_target_reduction_vs_qsa'):.3f}x, "
            f"Ret@{ref_key}={ret_by_len[ref_key].get('retrieval_em'):.4f}."
        ),
    )
    save_run_manifest(run_dir, manifest, "manifest.yaml")

    if p3_ref_bank is not indexer_bank:
        del p3_ref_bank
    del model, indexer_bank
    empty_cache(device)
    return eval_payload


def _parse_ablation_spec(spec: str) -> dict[str, int]:
    """Parse specs like 'w3_g7_c2048_s1' or 'g4_c2048_s1' into hierarchical parameters."""
    params = {"warmup_full_layers": 0, "group_size": 2, "candidate_budget": 2048, "mandatory_sink_blocks": 0}
    for tok in spec.split("_"):
        if tok.startswith("w") and tok[1:].isdigit():
            params["warmup_full_layers"] = int(tok[1:])
        elif tok.startswith("g") and tok[1:].isdigit():
            params["group_size"] = int(tok[1:])
        elif tok.startswith("c") and tok[1:].isdigit():
            params["candidate_budget"] = int(tok[1:])
        elif tok.startswith("s") and tok[1:].isdigit():
            params["mandatory_sink_blocks"] = int(tok[1:])
        else:
            raise ValueError(f"Unrecognized ablation spec token {tok!r} in {spec!r}")
    return params


def run_structural_ablation(
    *,
    config_path: Path,
    specs: list[str],
    seed: int = 42,
    checkpoint_path: Path | None = None,
    lengths: list[int] | None = None,
    out_path: Path = Path("runs/phase4_hierarchical/ablation_structural_s42.json"),
    cooldown_ms: float | None = None,
    query_chunk_size: int | None = None,
    batch_size: int | str = "auto",
    prefer_device: str | None = None,
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device, env_info, tokenizer, model, indexer_bank, ckpt_meta = _load_model_and_ckpt(
        cfg, seed, prefer_device, checkpoint_path=checkpoint_path
    )
    model_rev = cfg["model"]["revision"]
    ec_cfg = cfg["eval_corpus"]
    dataset_sha = ec_cfg["dataset_sha"]
    token_budget = int(cfg["indexer"]["token_budget"])
    lm_chunk = int(cfg["eval"]["lm_head_chunk_size"])
    n_boot = int(cfg["eval"]["bootstrap_resamples"])
    boot_seed = int(cfg["eval"]["bootstrap_seed"])
    ret_cfg = cfg["eval"]["retrieval"]
    safety = cfg.get("gpu_safety", {})
    cooldown_s = (
        float(cooldown_ms) / 1000.0
        if cooldown_ms is not None
        else float(safety.get("inter_doc_cooldown_ms", 100)) / 1000.0
    )
    chunk_map = {int(k): int(v) for k, v in safety.get("chunk_sizes", {}).items()}
    eval_seed = int(cfg["hierarchical"]["seeds"][0])

    dev_docs = load_corpus_split(Path(ec_cfg["dir"]), ec_cfg["split"])
    sdpa_by_len = _load_phase0_sdpa_doc_nlls(Path("runs/phase0_baseline_qwen3_0.6b/nll_results.json"))
    baselines_cache_path = Path(cfg["phase3_checkpoints"]["baselines_cache_path"])
    p3_ref_cache_path = Path("runs/phase4_hierarchical/p3_ref_cache.json")

    p3_ckpt_default = (
        Path(cfg["phase3_checkpoints"]["dir"])
        / cfg["phase3_checkpoints"]["template"].format(seed=seed)
    )
    if checkpoint_path is not None and p3_ckpt_default.exists():
        p3_ref_bank, _ = IndexerBank.load_checkpoint(p3_ckpt_default, map_location=device)
        p3_ref_bank = p3_ref_bank.to(device=device, dtype=torch.float32)
        p3_ref_bank.eval()
    else:
        p3_ref_bank = indexer_bank

    payload: dict[str, Any] = {}
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    payload.update(
        {
            "phase": 4,
            "seed": seed,
            "checkpoint": str(checkpoint_path.as_posix()) if checkpoint_path else str(p3_ckpt_default.as_posix()),
            "checkpoint_metadata": ckpt_meta,
            "environment": env_info,
        }
    )
    results_by_len = payload.setdefault("results_by_len", {})
    refs_summary = payload.setdefault("screen_references", {})

    r = int(indexer_bank.config.block_size)
    pool = str(indexer_bank.config.teacher_pool)
    primary_oracle_key = f"oracle_block_{pool}"
    seq_lens = [int(x) for x in lengths] if lengths else [2048, 4096, 8192]

    for seq_len in seq_lens:
        qc = int(query_chunk_size) if query_chunk_size is not None else chunk_map.get(seq_len, 128)
        eligible = [d for d in dev_docs if int(d["token_count"]) >= seq_len]
        scope_tag = "balanced12" if seq_len == 8192 else ("full" if seq_len >= 16384 else "screen")
        docs_eval = (
            _select_balanced_docs(eligible, max_docs=12)
            if seq_len == 8192
            else (eligible if seq_len >= 16384 else _select_screen_docs(eligible, int(ec_cfg["screen_docs_per_domain"]), seq_len))
        )

        baselines = _load_or_compute_frozen_baselines(
            cache_path=baselines_cache_path,
            model_sha=model_rev,
            dataset_sha=dataset_sha,
            scope=scope_tag,
            seq_len=seq_len,
            token_budget=token_budget,
            block_size=r,
            seed=eval_seed,
            docs=docs_eval,
            model=model,
            tokenizer=tokenizer,
            device=device,
            lm_chunk=lm_chunk,
            query_chunk=qc,
            cooldown_s=cooldown_s,
            n_boot=n_boot,
            boot_seed=boot_seed,
            sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
            batch_size=batch_size,
        )
        p3_ref = _load_or_compute_p3_ref(
            cache_path=p3_ref_cache_path,
            model_sha=model_rev,
            dataset_sha=dataset_sha,
            scope=scope_tag,
            seq_len=seq_len,
            token_budget=token_budget,
            seed=seed,
            docs=docs_eval,
            model=model,
            tokenizer=tokenizer,
            indexer_bank=p3_ref_bank,
            device=device,
            lm_chunk=lm_chunk,
            query_chunk=qc,
            cooldown_s=cooldown_s,
            n_boot=n_boot,
            boot_seed=boot_seed,
            baselines=baselines,
            sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
            batch_size=batch_size,
        )
        refs_summary[str(seq_len)] = {
            "num_docs": len(docs_eval),
            "dense_adapter": _strip_per_doc(baselines["dense_adapter"]),
            "oracle_block_sum": _strip_per_doc(baselines["oracle_block_sum"]),
            "phase3_qsa_g1": _strip_per_doc(p3_ref),
        }

        len_res = results_by_len.setdefault(str(seq_len), {})
        for sp in specs:
            if sp in len_res and "nll" in len_res[sp] and "retrieval" in len_res[sp]:
                print(f"[Ablation N={seq_len}] skipping cached {sp}", flush=True)
                continue
            pr = _parse_ablation_spec(sp)
            if pr["candidate_budget"] >= seq_len:
                continue
            hcfg = HierarchicalConfig(
                group_size=pr["group_size"],
                candidate_budget=pr["candidate_budget"],
                token_budget=token_budget,
                release_after_group=bool(cfg["hierarchical"].get("release_after_group", True)),
                warmup_full_layers=pr["warmup_full_layers"],
                mandatory_sink_blocks=pr["mandatory_sink_blocks"],
            )
            nll_res = evaluate_hierarchical_nll(
                label=f"abl_{sp}_s{seed}",
                model=model,
                tokenizer=tokenizer,
                indexer_bank=indexer_bank,
                docs=docs_eval,
                seq_len=seq_len,
                hcfg=hcfg,
                device=device,
                lm_head_chunk_size=lm_chunk,
                query_chunk_size=qc,
                cooldown_s=cooldown_s,
                bootstrap_resamples=n_boot,
                bootstrap_seed=boot_seed,
                dense_adapter_doc_nlls=baselines["dense_adapter"]["per_doc_nll"],
                oracle_primary_doc_nlls=baselines[primary_oracle_key]["per_doc_nll"],
                oracle_r1_doc_nlls=baselines["oracle_r1"]["per_doc_nll"],
                p3_qsa_doc_nlls=p3_ref["per_doc_nll"],
                recent_doc_nlls=baselines["recent"]["per_doc_nll"],
                random_doc_nlls=baselines[f"random_r{r}"]["per_doc_nll"],
                sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
                batch_size=batch_size,
            )
            ret_res = _evaluate_retrieval(
                model=model,
                tokenizer=tokenizer,
                indexer_bank=indexer_bank,
                dev_docs=dev_docs,
                seq_len=seq_len,
                hcfg=hcfg,
                ret_cfg=ret_cfg,
                query_chunk_size=qc,
                device=device,
                batch_size=batch_size,
            )
            len_res[sp] = {
                **pr,
                "nll": _strip_per_doc(nll_res),
                "retrieval": ret_res,
                "analytical": estimate_hierarchical_scored_targets(
                    num_layers=indexer_bank.num_layers,
                    seq_len=seq_len,
                    block_size=r,
                    candidate_budget=pr["candidate_budget"],
                    group_size=pr["group_size"],
                    warmup_full_layers=pr["warmup_full_layers"],
                ),
            }
            save_json(out_path, payload)

    if p3_ref_bank is not indexer_bank:
        del p3_ref_bank
    del model, indexer_bank
    empty_cache(device)
    return payload


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(arr.mean()), "std": std, "min": float(arr.min()), "max": float(arr.max())}


def run_aggregate(
    *,
    config_path: Path,
    run_specs: list[str],
    out_path: Path = Path("runs/phase4_hierarchical/summary_3seeds.json"),
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seeds = [int(s) for s in cfg["hierarchical"]["seeds"]]
    screen_path = Path("runs/phase4_hierarchical/screen_grid_s42.json")
    screen_data = (
        json.loads(screen_path.read_text(encoding="utf-8")) if screen_path.exists() else None
    )
    p1_diag_path = Path("runs/phase1_oracle/cross_layer_diag.json")
    p1_diag = json.loads(p1_diag_path.read_text(encoding="utf-8")) if p1_diag_path.exists() else None
    p3_sum_path = Path(cfg["phase3_checkpoints"]["summary_path"])
    p3_sum = json.loads(p3_sum_path.read_text(encoding="utf-8")) if p3_sum_path.exists() else None

    configs_summary: dict[str, Any] = {}
    for spec in run_specs:
        by_seed_raw: dict[str, Any] = {}
        manifests: dict[str, Any] = {}
        for s in seeds:
            rdir = Path(f"runs/phase4_hierarchical/p4_{spec}_s{s}")
            ev = json.loads((rdir / "eval_full.json").read_text(encoding="utf-8"))
            rt = json.loads((rdir / "retrieval.json").read_text(encoding="utf-8"))
            mn = yaml.safe_load((rdir / "manifest.yaml").read_text(encoding="utf-8"))
            by_seed_raw[str(s)] = {"eval": ev, "retrieval": rt}
            manifests[str(s)] = mn

        first_ev = by_seed_raw[str(seeds[0])]["eval"]
        g = int(first_ev["group_size"])
        c_bud = int(first_ev["candidate_budget"])
        w_layers = int(first_ev.get("warmup_full_layers", 0))
        sink_blks = int(first_ev.get("mandatory_sink_blocks", 0))

        lengths = sorted(
            first_ev["by_length"].keys(),
            key=lambda k: (int(k.split("_")[0]), k),
        )
        by_len_agg: dict[str, Any] = {}
        for len_k in lengths:
            first = first_ev["by_length"][len_k]
            ret_k = len_k.split("_")[0]
            nlls: list[float] = []
            ppls: list[float] = []
            d_dense: list[float] = []
            d_p3: list[float] = []
            d_idx: list[float] = []
            mass_r: list[float] = []
            mass_p05: list[float] = []
            cand_r: list[float] = []
            pool_cr: list[float] = []
            pool_cr_p05: list[float] = []
            pool_mr: list[float] = []
            pool_mr_p05: list[float] = []
            kl_vals: list[float] = []
            sc_vals: list[float] = []
            ind_vals: list[float] = []
            red_qsa: list[float] = []
            red_r1: list[float] = []
            rets: list[float] = []
            vram_vals: list[int] = []
            cc_peaks: list[int] = []
            cc_ends: list[int] = []

            per_seed_entries: dict[str, Any] = {}
            for s in seeds:
                sk = str(s)
                h = by_seed_raw[sk]["eval"]["by_length"][len_k]["hierarchical"]
                rt = by_seed_raw[sk]["retrieval"]["by_length"][ret_k]
                dg = h["diagnostics_global"]
                dr = h["diagnostics_reindex_layers"]
                nlls.append(h["token_weighted_nll"])
                ppls.append(h["ppl"])
                d_dense.append(h["delta_total_vs_dense_adapter"]["mean"])
                d_p3.append(h["delta_vs_phase3_qsa"]["mean"])
                d_idx.append(h["delta_indexer_additional_vs_oracle"]["mean"])
                mass_r.append(dg["mass_recall_eligible_mean"])
                if dg.get("mass_recall_eligible_p05") is not None:
                    mass_p05.append(dg["mass_recall_eligible_p05"])
                cand_r.append(dg["candidate_recall_eligible_mean"])
                pool_cr.append(dr["pool_candidate_recall_eligible_mean"])
                if dr.get("pool_candidate_recall_eligible_p05") is not None:
                    pool_cr_p05.append(dr["pool_candidate_recall_eligible_p05"])
                pool_mr.append(dr["pool_mass_recall_eligible_mean"])
                if dr.get("pool_mass_recall_eligible_p05") is not None:
                    pool_mr_p05.append(dr["pool_mass_recall_eligible_p05"])
                if dg.get("kl_mean") is not None:
                    kl_vals.append(dg["kl_mean"])
                sc_vals.append(dg["scored_candidates_eligible_mean"])
                ind_vals.append(dg["independent_block_candidates_eligible_mean"])
                red_qsa.append(dg["score_target_reduction_vs_qsa"])
                red_r1.append(dg["score_target_reduction_vs_r1"])
                rets.append(rt["retrieval_em"])
                if h.get("peak_vram_allocated_bytes") is not None:
                    vram_vals.append(h["peak_vram_allocated_bytes"])
                if h.get("candidate_cache_peak_bytes") is not None:
                    cc_peaks.append(h["candidate_cache_peak_bytes"])
                if h.get("candidate_cache_end_bytes") is not None:
                    cc_ends.append(h["candidate_cache_end_bytes"])

                per_seed_entries[sk] = {
                    "nll": h["token_weighted_nll"],
                    "ppl": h["ppl"],
                    "delta_vs_dense": h["delta_total_vs_dense_adapter"],
                    "delta_vs_phase3_qsa": h["delta_vs_phase3_qsa"],
                    "delta_idx": h["delta_indexer_additional_vs_oracle"],
                    "mass_recall_eligible": dg["mass_recall_eligible_mean"],
                    "pool_candidate_recall_eligible": dr["pool_candidate_recall_eligible_mean"],
                    "pool_mass_recall_eligible": dr["pool_mass_recall_eligible_mean"],
                    "scored_candidates_eligible": dg["scored_candidates_eligible_mean"],
                    "score_target_reduction_vs_qsa": dg["score_target_reduction_vs_qsa"],
                    "retrieval_em": rt["retrieval_em"],
                    "retrieval_by_depth": rt.get("by_depth"),
                }

            by_len_agg[len_k] = {
                "seq_len": int(ret_k),
                "num_docs": first["num_docs"],
                "baselines": {
                    k: first[k]
                    for k in (
                        "dense_adapter",
                        "oracle_r1",
                        "oracle_block_sum",
                        "oracle_block_max",
                        "recent",
                        "random_r4",
                    )
                    if k in first
                },
                "phase3_r4_qsa_3seeds_ref": (
                    p3_sum["evaluation_5m_3seeds"].get(ret_k, {}).get("aggregate")
                    if p3_sum
                    else None
                ),
                "aggregate": {
                    "nll": _mean_std(nlls),
                    "ppl": _mean_std(ppls),
                    "delta_total_vs_dense": _mean_std(d_dense),
                    "delta_vs_phase3_qsa": _mean_std(d_p3),
                    "delta_idx_vs_oracle_r4_sum": _mean_std(d_idx),
                    "mass_recall_eligible": _mean_std(mass_r),
                    "mass_recall_eligible_p05": _mean_std(mass_p05) if mass_p05 else None,
                    "candidate_recall_eligible": _mean_std(cand_r),
                    "pool_candidate_recall_eligible": _mean_std(pool_cr),
                    "pool_candidate_recall_eligible_p05": _mean_std(pool_cr_p05) if pool_cr_p05 else None,
                    "pool_mass_recall_eligible": _mean_std(pool_mr),
                    "pool_mass_recall_eligible_p05": _mean_std(pool_mr_p05) if pool_mr_p05 else None,
                    "kl_eligible": _mean_std(kl_vals) if kl_vals else None,
                    "scored_candidates_eligible": _mean_std(sc_vals),
                    "independent_block_candidates_eligible": _mean_std(ind_vals),
                    "score_target_reduction_vs_qsa": _mean_std(red_qsa),
                    "score_target_reduction_vs_r1": _mean_std(red_r1),
                    "retrieval_em": _mean_std(rets),
                    "peak_vram_allocated_bytes": max(vram_vals) if vram_vals else None,
                    "candidate_cache_peak_bytes": max(cc_peaks) if cc_peaks else None,
                    "candidate_cache_end_bytes": max(cc_ends) if cc_ends else None,
                },
                "analytical": first["analytical"],
                "per_seed": per_seed_entries,
            }

        all_passed = all(manifests[str(s)]["status"] == "passed" for s in seeds)
        analytical_curve = {
            str(n): estimate_hierarchical_scored_targets(
                num_layers=28,
                seq_len=int(n),
                block_size=int(cfg["indexer"]["block_size"]),
                candidate_budget=c_bud,
                group_size=g,
                warmup_full_layers=w_layers,
            )
            for n in cfg["hierarchical"]["analytical_lengths"]
        }
        configs_summary[spec] = {
            "group_size": g,
            "candidate_budget": c_bud,
            "warmup_full_layers": w_layers,
            "mandatory_sink_blocks": sink_blks,
            "all_seeds_passed": all_passed,
            "seed_statuses": {str(s): manifests[str(s)]["status"] for s in seeds},
            "by_length": by_len_agg,
            "analytical_complexity_2k_to_32k_theoretical": analytical_curve,
        }

    p1_ref_extract: dict[str, Any] = {}
    if p1_diag:
        dyn = p1_diag.get("observations", {}).get("dynamic_sparse_observation", {})
        for len_k in ("2048", "4096"):
            if len_k in dyn:
                p1_ref_extract[len_k] = {
                    dk: {
                        ck: {
                            "candidate_recall_mean": cvals["candidate_recall"]["mean"],
                            "candidate_recall_p05": cvals["candidate_recall"]["p05"],
                            "mass_recall_mean": cvals["mass_recall"]["mean"],
                            "mass_recall_p05": cvals["mass_recall"]["p05"],
                        }
                        for ck, cvals in dvals.items()
                    }
                    for dk, dvals in dyn[len_k].get("grid", {}).items()
                }

    has_16k = any(
        "16384" in cdata.get("by_length", {}) for cdata in configs_summary.values()
    )
    summary = {
        "phase": 4,
        "description": cfg["description"],
        "model": cfg["model"]["repo_id"],
        "model_sha": cfg["model"]["revision"],
        "eval_dataset_sha": cfg["eval_corpus"]["dataset_sha"],
        "token_budget": int(cfg["indexer"]["token_budget"]),
        "block_size": int(cfg["indexer"]["block_size"]),
        "seeds": seeds,
        "gate4_criteria": cfg["gate4_criteria"],
        "phase1_cross_layer_diag_ref": p1_ref_extract,
        "screen_grid_s42": screen_data,
        "configs_3seeds": configs_summary,
        "long_context_16k_status": "evaluated_on_rtx5090" if has_16k else "blocked_wddm_gpu_safety",
        "runtime_speedup_status": "deferred_to_phase7_dense_mask_reference",
        "test_split_untouched": True,
    }
    save_json(out_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 CSA2-style hierarchical evaluations.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase4.yaml"))
    parser.add_argument(
        "--mode",
        choices=["screen-grid", "full", "aggregate", "structural-ablation"],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-size", type=int, default=2)
    parser.add_argument("--candidate-budget", type=int, default=2048)
    parser.add_argument("--warmup-full-layers", type=int, default=0)
    parser.add_argument("--mandatory-sink-blocks", type=int, default=0)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--no-8k", action="store_true")
    parser.add_argument("--lengths", nargs="+", type=int, default=None)
    parser.add_argument("--full-8k", action="store_true")
    parser.add_argument("--cooldown-ms", type=float, default=None)
    parser.add_argument("--query-chunk-size", type=int, default=None)
    parser.add_argument("--batch-size", type=str, default="auto")
    parser.add_argument("--specs", nargs="+", default=["g4_c2048_s1"])
    parser.add_argument("--configs", nargs="+", default=["g2_c2048"])
    parser.add_argument("--out-path", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    req_bs = parse_batch_size_arg(args.batch_size)

    if args.mode == "screen-grid":
        run_screen_grid(
            config_path=args.config,
            seed=args.seed,
            out_path=args.out_path or Path(f"runs/phase4_hierarchical/screen_grid_s{args.seed}.json"),
            include_8k=not args.no_8k,
            batch_size=req_bs,
            prefer_device=args.device,
        )
    elif args.mode == "structural-ablation":
        run_structural_ablation(
            config_path=args.config,
            specs=args.specs,
            seed=args.seed,
            checkpoint_path=args.checkpoint_path,
            lengths=args.lengths,
            out_path=args.out_path or Path(f"runs/phase4_hierarchical/ablation_structural_s{args.seed}.json"),
            cooldown_ms=args.cooldown_ms,
            query_chunk_size=args.query_chunk_size,
            batch_size=req_bs,
            prefer_device=args.device,
        )
    elif args.mode == "full":
        run_full_eval(
            config_path=args.config,
            group_size=args.group_size,
            candidate_budget=args.candidate_budget,
            seed=args.seed,
            warmup_full_layers=args.warmup_full_layers,
            mandatory_sink_blocks=args.mandatory_sink_blocks,
            checkpoint_path=args.checkpoint_path,
            run_dir=args.run_dir,
            include_8k=not args.no_8k,
            lengths=args.lengths,
            full_8k=args.full_8k,
            cooldown_ms=args.cooldown_ms,
            query_chunk_size=args.query_chunk_size,
            batch_size=req_bs,
            prefer_device=args.device,
        )
    else:
        run_aggregate(
            config_path=args.config,
            run_specs=args.configs,
            out_path=args.out_path or Path("runs/phase4_hierarchical/summary_3seeds.json"),
        )


if __name__ == "__main__":
    main()
