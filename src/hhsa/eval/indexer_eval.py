"""Phase 2 (r=1) & Phase 3 (r>1) evaluation comparing Dense, Block/Token Oracle, Learned Indexer, Recent, and Random."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.indexer import IndexerBank
from hhsa.core.oracle import OracleConfig
from hhsa.core.sparse_attention import IndexedSparseAttentionBackend, SparseEvalDiagnostics
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.eval.nll import compute_batch_nll, paired_bootstrap_ci, prepare_nll_batch
from hhsa.eval.oracle_eval import (
    _load_phase0_sdpa_doc_nlls,
    _select_balanced_docs,
    _select_screen_docs,
    _strip_per_doc,
    evaluate_oracle_config_nll,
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


def _paired_ci_if_aligned(
    values_a: list[float],
    docs: list[dict[str, Any]],
    ref_map: dict[str, float] | None,
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, Any] | None:
    if not ref_map:
        return None
    paired = [ref_map[d["doc_id"]] for d in docs if d["doc_id"] in ref_map]
    if len(paired) != len(docs):
        return None
    mean, lo, hi = paired_bootstrap_ci(values_a, paired, n_resamples=n_resamples, seed=seed)
    return {"mean": float(mean), "ci_95": [float(lo), float(hi)]}


@torch.no_grad()
def evaluate_learned_indexer_nll(
    *,
    label: str,
    model: torch.nn.Module,
    tokenizer: Any,
    indexer_bank: IndexerBank,
    docs: list[dict[str, Any]],
    seq_len: int,
    token_budget: int,
    device: torch.device,
    lm_head_chunk_size: int,
    query_chunk_size: int,
    cooldown_s: float,
    bootstrap_resamples: int,
    bootstrap_seed: int,
    dense_adapter_doc_nlls: dict[str, float] | None = None,
    oracle_primary_doc_nlls: dict[str, float] | None = None,
    oracle_r1_doc_nlls: dict[str, float] | None = None,
    recent_doc_nlls: dict[str, float] | None = None,
    random_doc_nlls: dict[str, float] | None = None,
    sdpa_doc_nlls: dict[str, float] | None = None,
    batch_size: int | str = "auto",
) -> dict[str, Any]:
    r = int(indexer_bank.config.block_size)
    pool = str(indexer_bank.config.teacher_pool)
    if oracle_primary_doc_nlls is None:
        oracle_primary_doc_nlls = oracle_r1_doc_nlls

    indexer_bank.eval()
    diag = SparseEvalDiagnostics(
        token_budget=token_budget, block_size=r, teacher_pool=pool, collect_quantiles=True
    )
    backend = IndexedSparseAttentionBackend(
        indexer_bank=indexer_bank,
        token_budget=token_budget,
        diagnostics=diag,
    )
    adapter = Qwen3Adapter(query_chunk_size=query_chunk_size, attention_backend=backend)
    adapter.install(model)

    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    if docs:
        sample_ids = tokenizer.encode(docs[0]["text"], add_special_tokens=False)[:seq_len]

        def _probe_idx(cand_b: int, qc_probe: int) -> None:
            adapter.set_query_chunk_size(qc_probe)
            ids_t, mask_t = prepare_nll_batch([sample_ids] * cand_b, device, pad_token_id=pad_id)
            _ = compute_batch_nll(
                model, ids_t, attention_mask=mask_t, lm_head_chunk_size=lm_head_chunk_size
            )

        probe = probe_optimal_batch_size(
            device=device,
            mode=f"indexer_r{r}",
            seq_len=seq_len,
            probe_fn=_probe_idx,
            requested_batch_size=batch_size,
            configured_query_chunk_size=query_chunk_size,
            configured_cooldown_s=cooldown_s,
            max_items=len(docs),
            profile_key=f"idx_r{r}_{type(model).__name__}",
            cleanup_fn=lambda: (adapter.reset_state(), diag.reset()),
        )
        eff_b = max(1, probe.batch_size)
        eff_cooldown = probe.cooldown_s
        adapter.set_query_chunk_size(probe.query_chunk_size)
        diag.reset()
    else:
        eff_b = 1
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

    diag_sum = diag.summary()
    diag_global = diag_sum.get("global") or {}
    by_domain = {
        dom: {
            "num_docs": len(vals),
            "nll_mean": float(sum(vals) / len(vals)),
            "ppl": math.exp(sum(vals) / len(vals)),
        }
        for dom, vals in sorted(domain_nlls.items())
    }

    dt_s = f"{d_total_adapt['mean']:+.4f}" if d_total_adapt else "n/a"
    ds_s = f"{d_sparsity['mean']:+.4f}" if d_sparsity else "n/a"
    di_s = f"{d_idx_add['mean']:+.4f}" if d_idx_add else "n/a"
    cr_v = diag_global.get("candidate_recall_eligible_mean")
    mr_v = diag_global.get("mass_recall_eligible_mean")
    red_v = diag_global.get("score_target_reduction_ratio")
    cr_s = f"{cr_v:.4f}" if cr_v is not None else "n/a"
    mr_s = f"{mr_v:.4f}" if mr_v is not None else "n/a"
    red_s = f" red={red_v:.2f}x" if red_v is not None and r > 1 else ""
    print(
        f"[{label} N={seq_len} n={len(docs)}] nll={tw_nll:.4f} ppl={math.exp(tw_nll):.3f} "
        f"Δtotal={dt_s} (Δsparsity={ds_s}, Δidx={di_s}) "
        f"cand_rec={cr_s} mass_rec={mr_s}{red_s} ({sum(doc_times):.1f}s)",
        flush=True,
    )

    return {
        "label": label,
        "seq_len": seq_len,
        "status": "ok",
        "num_docs": len(docs),
        "total_eval_tokens": total_tokens,
        "token_budget": token_budget,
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
        "delta_vs_token_oracle_r1": d_vs_oracle_r1,
        "delta_vs_recent": d_vs_recent,
        "delta_vs_random": d_vs_random,
        "diagnostics_global": diag_global,
        "diagnostics_layers": diag_sum.get("layers"),
        "by_domain": by_domain,
        "peak_vram_allocated_bytes": peak_alloc,
        "peak_vram_reserved_bytes": peak_resv,
        "elapsed_seconds": float(sum(doc_times)),
        "per_doc_nll": per_doc,
    }


def _load_or_compute_frozen_baselines(
    *,
    cache_path: Path,
    model_sha: str,
    dataset_sha: str,
    scope: str,
    seq_len: int,
    token_budget: int,
    block_size: int,
    seed: int,
    docs: list[dict[str, Any]],
    model: torch.nn.Module,
    tokenizer: Any,
    device: torch.device,
    lm_chunk: int,
    query_chunk: int,
    cooldown_s: float,
    n_boot: int,
    boot_seed: int,
    sdpa_doc_nlls: dict[str, float],
    batch_size: int | str = "auto",
) -> dict[str, dict[str, Any]]:
    cache: dict[str, Any] = {}
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            cache = json.load(f)

    cache_key = (
        f"{model_sha}:{dataset_sha}:{scope}:N{seq_len}:K{token_budget}:s{seed}"
        if block_size == 1
        else f"{model_sha}:{dataset_sha}:{scope}:N{seq_len}:K{token_budget}:r{block_size}:s{seed}"
    )
    if cache_key in cache:
        cached = cache[cache_key]
        expected_ids = {d["doc_id"] for d in docs}
        if expected_ids.issubset(set(cached["dense_adapter"]["per_doc_nll"].keys())):
            print(f"[Baselines] loaded cached frozen baselines for {cache_key}", flush=True)
            return cached

    # Reuse identical Phase 2 Dense Adapter / Token Oracle / Recent baselines if available locally
    shared_p2: dict[str, Any] | None = None
    p2_cache_path = Path("runs/phase2_indexer/baselines_dev_cache.json")
    p2_key = f"{model_sha}:{dataset_sha}:{scope}:N{seq_len}:K{token_budget}:s{seed}"
    if block_size > 1 and p2_cache_path.exists():
        with p2_cache_path.open("r", encoding="utf-8") as f:
            p2_cache = json.load(f)
        cand = p2_cache.get(p2_key)
        if cand is not None:
            expected_ids = {d["doc_id"] for d in docs}
            if expected_ids.issubset(set(cand["dense_adapter"]["per_doc_nll"].keys())):
                print(f"[Baselines] reusing dense/oracle_r1/recent from Phase 2 cache ({p2_key})", flush=True)
                shared_p2 = cand

    if shared_p2 is not None:
        dense_res = shared_p2["dense_adapter"]
        oracle_r1_res = shared_p2["oracle_r1"]
        recent_res = shared_p2["recent"]
    else:
        dense_res = evaluate_oracle_config_nll(
            label=f"baseline_{scope}_dense_adapter",
            model=model,
            tokenizer=tokenizer,
            docs=docs,
            seq_len=seq_len,
            oracle_cfg=OracleConfig("dense", token_budget=seq_len, block_size=1),
            device=device,
            lm_head_chunk_size=lm_chunk,
            query_chunk_size=query_chunk,
            cooldown_s=cooldown_s,
            bootstrap_resamples=n_boot,
            bootstrap_seed=boot_seed,
            sdpa_doc_nlls=sdpa_doc_nlls,
            batch_size=batch_size,
        )
    dense_map = dense_res["per_doc_nll"]

    if shared_p2 is None:
        oracle_r1_res = evaluate_oracle_config_nll(
            label=f"baseline_{scope}_oracle_r1_K{token_budget}",
            model=model,
            tokenizer=tokenizer,
            docs=docs,
            seq_len=seq_len,
            oracle_cfg=OracleConfig("token_oracle", token_budget=token_budget, block_size=1, seed=seed),
            device=device,
            lm_head_chunk_size=lm_chunk,
            query_chunk_size=query_chunk,
            cooldown_s=cooldown_s,
            bootstrap_resamples=n_boot,
            bootstrap_seed=boot_seed,
            dense_adapter_doc_nlls=dense_map,
            sdpa_doc_nlls=sdpa_doc_nlls,
            batch_size=batch_size,
        )
        recent_res = evaluate_oracle_config_nll(
            label=f"baseline_{scope}_recent_K{token_budget}",
            model=model,
            tokenizer=tokenizer,
            docs=docs,
            seq_len=seq_len,
            oracle_cfg=OracleConfig("recent", token_budget=token_budget, block_size=1, seed=seed),
            device=device,
            lm_head_chunk_size=lm_chunk,
            query_chunk_size=query_chunk,
            cooldown_s=cooldown_s,
            bootstrap_resamples=n_boot,
            bootstrap_seed=boot_seed,
            dense_adapter_doc_nlls=dense_map,
            sdpa_doc_nlls=sdpa_doc_nlls,
            batch_size=batch_size,
        )

    if block_size == 1:
        random_res = evaluate_oracle_config_nll(
            label=f"baseline_{scope}_random_r1_K{token_budget}",
            model=model,
            tokenizer=tokenizer,
            docs=docs,
            seq_len=seq_len,
            oracle_cfg=OracleConfig("random", token_budget=token_budget, block_size=1, seed=seed),
            device=device,
            lm_head_chunk_size=lm_chunk,
            query_chunk_size=query_chunk,
            cooldown_s=cooldown_s,
            bootstrap_resamples=n_boot,
            bootstrap_seed=boot_seed,
            dense_adapter_doc_nlls=dense_map,
            sdpa_doc_nlls=sdpa_doc_nlls,
            batch_size=batch_size,
        )
        bundle = {
            "dense_adapter": dense_res,
            "oracle_r1": oracle_r1_res,
            "recent": recent_res,
            "random_r1": random_res,
        }
    else:
        oracle_sum_res = evaluate_oracle_config_nll(
            label=f"baseline_{scope}_oracle_r{block_size}_sum_K{token_budget}",
            model=model,
            tokenizer=tokenizer,
            docs=docs,
            seq_len=seq_len,
            oracle_cfg=OracleConfig(
                "block_oracle_sum", token_budget=token_budget, block_size=block_size, seed=seed
            ),
            device=device,
            lm_head_chunk_size=lm_chunk,
            query_chunk_size=query_chunk,
            cooldown_s=cooldown_s,
            bootstrap_resamples=n_boot,
            bootstrap_seed=boot_seed,
            dense_adapter_doc_nlls=dense_map,
            sdpa_doc_nlls=sdpa_doc_nlls,
            batch_size=batch_size,
        )
        oracle_max_res = evaluate_oracle_config_nll(
            label=f"baseline_{scope}_oracle_r{block_size}_max_K{token_budget}",
            model=model,
            tokenizer=tokenizer,
            docs=docs,
            seq_len=seq_len,
            oracle_cfg=OracleConfig(
                "block_oracle_max", token_budget=token_budget, block_size=block_size, seed=seed
            ),
            device=device,
            lm_head_chunk_size=lm_chunk,
            query_chunk_size=query_chunk,
            cooldown_s=cooldown_s,
            bootstrap_resamples=n_boot,
            bootstrap_seed=boot_seed,
            dense_adapter_doc_nlls=dense_map,
            sdpa_doc_nlls=sdpa_doc_nlls,
            batch_size=batch_size,
        )
        random_blk_res = evaluate_oracle_config_nll(
            label=f"baseline_{scope}_random_r{block_size}_K{token_budget}",
            model=model,
            tokenizer=tokenizer,
            docs=docs,
            seq_len=seq_len,
            oracle_cfg=OracleConfig(
                "random", token_budget=token_budget, block_size=block_size, seed=seed
            ),
            device=device,
            lm_head_chunk_size=lm_chunk,
            query_chunk_size=query_chunk,
            cooldown_s=cooldown_s,
            bootstrap_resamples=n_boot,
            bootstrap_seed=boot_seed,
            dense_adapter_doc_nlls=dense_map,
            sdpa_doc_nlls=sdpa_doc_nlls,
            batch_size=batch_size,
        )
        bundle = {
            "dense_adapter": dense_res,
            "oracle_r1": oracle_r1_res,
            "oracle_block_sum": oracle_sum_res,
            "oracle_block_max": oracle_max_res,
            "recent": recent_res,
            f"random_r{block_size}": random_blk_res,
        }

    cache[cache_key] = bundle
    save_json(cache_path, cache)
    return bundle


@torch.no_grad()
def run_indexer_eval(
    *,
    config_path: Path,
    checkpoint_path: Path,
    run_dir: Path,
    scope: str = "screen",
    include_8k: bool = False,
    prefer_device: str | None = None,
    batch_size: int | str = "auto",
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    phase = int(cfg.get("phase", 2))
    seed = int(cfg["training"]["seeds"][0])
    set_seed(seed)
    device = get_device(prefer_device)
    env_info = get_environment_info(device)

    model_repo = cfg["model"]["repo_id"]
    model_rev = cfg["model"]["revision"]
    ec_cfg = cfg["eval_corpus"]
    dataset_sha = ec_cfg["dataset_sha"]
    token_budget = int(cfg["indexer"]["token_budget"])
    lm_chunk = int(cfg["eval"]["lm_head_chunk_size"])
    n_boot = int(cfg["eval"]["bootstrap_resamples"])
    boot_seed = int(cfg["eval"]["bootstrap_seed"])
    safety = cfg.get("gpu_safety", {})
    cooldown_s = float(safety.get("inter_doc_cooldown_ms", 100)) / 1000.0
    chunk_map = {int(k): int(v) for k, v in safety.get("chunk_sizes", {}).items()}

    dev_docs = load_corpus_split(Path(ec_cfg["dir"]), ec_cfg["split"])
    sdpa_by_len = _load_phase0_sdpa_doc_nlls(Path("runs/phase0_baseline_qwen3_0.6b/nll_results.json"))

    tokenizer = AutoTokenizer.from_pretrained(model_repo, revision=model_rev)
    dtype = torch.bfloat16 if device.type in ("xpu", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_repo, revision=model_rev, dtype=dtype, attn_implementation="eager"
    ).to(device)
    model.eval()

    indexer_bank, ckpt_meta = IndexerBank.load_checkpoint(checkpoint_path, map_location=device)
    indexer_bank = indexer_bank.to(device=device, dtype=torch.float32)
    indexer_bank.eval()
    r = int(indexer_bank.config.block_size)
    pool = str(indexer_bank.config.teacher_pool)

    seq_lens = [2048, 4096]
    if include_8k:
        seq_lens.append(8192)

    cache_path = (
        Path("runs/phase2_indexer/baselines_dev_cache.json")
        if r == 1
        else Path("runs/phase3_qsa/baselines_dev_cache.json")
    )
    nll_by_len: dict[str, Any] = {}
    learned_key = f"learned_r{r}"
    random_key = f"random_r{r}"
    primary_oracle_key = "oracle_r1" if r == 1 else f"oracle_block_{pool}"

    for seq_len in seq_lens:
        qc = chunk_map.get(seq_len, 128)
        eligible = [d for d in dev_docs if int(d["token_count"]) >= seq_len]
        if seq_len == 8192:
            docs_eval = _select_balanced_docs(eligible, max_docs=12)
        elif scope == "screen":
            docs_eval = _select_screen_docs(eligible, int(ec_cfg["screen_docs_per_domain"]), seq_len)
        else:
            docs_eval = eligible

        baselines = _load_or_compute_frozen_baselines(
            cache_path=cache_path,
            model_sha=model_rev,
            dataset_sha=dataset_sha,
            scope="balanced12" if seq_len == 8192 else scope,
            seq_len=seq_len,
            token_budget=token_budget,
            block_size=r,
            seed=seed,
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

        learned_res = evaluate_learned_indexer_nll(
            label=f"learned_r{r}_{scope}",
            model=model,
            tokenizer=tokenizer,
            indexer_bank=indexer_bank,
            docs=docs_eval,
            seq_len=seq_len,
            token_budget=token_budget,
            device=device,
            lm_head_chunk_size=lm_chunk,
            query_chunk_size=qc,
            cooldown_s=cooldown_s,
            bootstrap_resamples=n_boot,
            bootstrap_seed=boot_seed,
            dense_adapter_doc_nlls=baselines["dense_adapter"]["per_doc_nll"],
            oracle_primary_doc_nlls=baselines[primary_oracle_key]["per_doc_nll"],
            oracle_r1_doc_nlls=baselines["oracle_r1"]["per_doc_nll"],
            recent_doc_nlls=baselines["recent"]["per_doc_nll"],
            random_doc_nlls=baselines[random_key]["per_doc_nll"],
            sdpa_doc_nlls=sdpa_by_len.get(seq_len, {}),
            batch_size=batch_size,
        )

        len_entry: dict[str, Any] = {
            "seq_len": seq_len,
            "num_docs": len(docs_eval),
            "dense_adapter": _strip_per_doc(baselines["dense_adapter"]),
            "oracle_r1": _strip_per_doc(baselines["oracle_r1"]),
            learned_key: _strip_per_doc(learned_res),
            "recent": _strip_per_doc(baselines["recent"]),
            random_key: _strip_per_doc(baselines[random_key]),
        }
        if r > 1:
            len_entry["oracle_block_sum"] = _strip_per_doc(baselines["oracle_block_sum"])
            len_entry["oracle_block_max"] = _strip_per_doc(baselines["oracle_block_max"])
        nll_by_len[str(seq_len)] = len_entry

    # Passkey retrieval on Learned Indexer (clean greedy decode with diagnostics=None)
    ret_cfg = cfg["eval"]["retrieval"]
    ret_by_len: dict[str, Any] = {}
    for seq_len in seq_lens:
        qc = chunk_map.get(seq_len, 128)
        ret_backend = IndexedSparseAttentionBackend(indexer_bank=indexer_bank, token_budget=token_budget)
        ret_adapter = Qwen3Adapter(query_chunk_size=qc, attention_backend=ret_backend)
        ret_adapter.install(model)
        try:
            ret_res = evaluate_retrieval_length(
                model,
                tokenizer,
                dev_docs,
                context_len=seq_len,
                depths=[float(d) for d in ret_cfg["depths"]],
                seeds=[int(s) for s in ret_cfg["seeds"]],
                max_new_tokens=int(ret_cfg["max_new_tokens"]),
                device=device,
            )
        finally:
            ret_adapter.uninstall(model)
        ret_by_len[str(seq_len)] = ret_res

    eval_payload = {
        "scope": scope,
        "checkpoint": str(checkpoint_path.as_posix()),
        "checkpoint_metadata": ckpt_meta,
        "block_size": r,
        "teacher_pool": pool,
        "indexer_kv_bytes_per_token_bf16": indexer_bank.kv_bytes_per_token(torch.bfloat16),
        "by_length": nll_by_len,
    }
    eval_path = run_dir / f"eval_{scope}.json"
    ret_path = run_dir / "retrieval.json"
    save_json(eval_path, eval_payload)
    save_json(ret_path, {"checkpoint_metadata": ckpt_meta, "by_length": ret_by_len})

    gate_key = "gate3_criteria" if phase == 3 else "gate2_criteria"
    gate_cfg = cfg.get(gate_key, cfg.get("gate2_criteria", {}))
    max_dnll = float(gate_cfg.get("max_delta_nll", 0.03))
    max_ret_drop = float(gate_cfg.get("max_retrieval_em_drop_pp", 2.0))
    min_red = float(gate_cfg.get("min_score_target_reduction_ratio", 1.0))

    e2k = nll_by_len["2048"][learned_key]
    e4k = nll_by_len["4096"][learned_key]
    e4k_diag = e4k.get("diagnostics_global") or {}
    pass_2k = (e2k.get("delta_total_vs_dense_adapter") or {}).get("mean", 999.0) <= max_dnll
    pass_4k = (e4k.get("delta_total_vs_dense_adapter") or {}).get("mean", 999.0) <= max_dnll
    pass_ret2k = (1.0 - float(ret_by_len["2048"].get("retrieval_em") or 0.0)) * 100.0 <= max_ret_drop
    pass_ret4k = (1.0 - float(ret_by_len["4096"].get("retrieval_em") or 0.0)) * 100.0 <= max_ret_drop
    pass_red = True if r == 1 else float(e4k_diag.get("score_target_reduction_ratio") or 0.0) >= min_red

    parent_run = (
        "p2_r1_5m_v2_s42"
        if phase == 3
        else "phase1_oracle_all_block_oracle_sum_r4_K512_n4096"
    )
    manifest = make_run_record(
        run_id=str(ckpt_meta.get("run_id") or run_dir.name),
        phase=phase,
        parent_run=parent_run,
        status="passed" if (pass_2k and pass_4k and pass_ret2k and pass_ret4k and pass_red) else "failed",
        seed=int(ckpt_meta.get("seed", seed)),
        environment=env_info,
        model_sha=model_rev,
        tokenizer_sha=model_rev,
        dataset_sha=dataset_sha,
        config={
            "dtype": "bf16_backbone_fp32_indexer" if device.type in ("xpu", "cuda") else "fp32",
            "sequence_length": 4096,
            "block_size": r,
            "token_budget": token_budget,
            "candidate_budget": None,
            "group_size": None,
            "sparse_layers": indexer_bank.layer_indices,
            "kv_mode": "independent",
            "train_tokens": int(ckpt_meta.get("tokens_seen", 0)),
        },
        metrics={
            "nll": e4k.get("token_weighted_nll"),
            "ppl": e4k.get("ppl"),
            "retrieval_em": ret_by_len["4096"].get("retrieval_em"),
            "mass_recall": e4k_diag.get("mass_recall_eligible_mean"),
            "candidate_recall": e4k_diag.get("candidate_recall_eligible_mean"),
            "prefill_ms": None,
            "decode_ms_per_token": None,
            "peak_vram_bytes": e4k.get("peak_vram_allocated_bytes"),
            "kv_bytes_per_token": None,
        },
        artifact_paths=[str(eval_path.as_posix()), str(ret_path.as_posix())],
        command=f"uv run python -m hhsa.eval.indexer_eval --config {config_path.as_posix()} --scope {scope}",
        notes=(
            f"Learned r={r} ({pool}) Indexer ({scope}): "
            f"N=2048 Δtotal={(e2k.get('delta_total_vs_dense_adapter') or {}).get('mean')}, "
            f"Δidx={(e2k.get('delta_indexer_additional_vs_oracle') or {}).get('mean')}, "
            f"Ret@2K={ret_by_len['2048'].get('retrieval_em')}; "
            f"N=4096 Δtotal={(e4k.get('delta_total_vs_dense_adapter') or {}).get('mean')}, "
            f"Δidx={(e4k.get('delta_indexer_additional_vs_oracle') or {}).get('mean')}, "
            f"Ret@4K={ret_by_len['4096'].get('retrieval_em')}, "
            f"score_target_reduction={e4k_diag.get('score_target_reduction_ratio')}."
        ),
    )
    save_run_manifest(run_dir, manifest, f"manifest_{scope}.yaml" if scope != "full" else "manifest.yaml")

    del model
    empty_cache(device)
    return eval_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Phase 2/3 Indexer.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase2.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--scope", choices=["screen", "full"], default="screen")
    parser.add_argument("--include-8k", action="store_true")
    parser.add_argument("--batch-size", type=str, default="auto")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    run_indexer_eval(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        run_dir=args.run_dir,
        scope=args.scope,
        include_8k=args.include_8k,
        prefer_device=args.device,
        batch_size=parse_batch_size_arg(args.batch_size),
    )


if __name__ == "__main__":
    main()
