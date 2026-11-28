"""Phase 1 Oracle Sparse Attention evaluation harness (O1-O4 + retrieval)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.oracle import OracleAttentionBackend, OracleConfig, OracleDiagnostics
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.eval.nll import compute_batch_nll, compute_document_nll, paired_bootstrap_ci, prepare_nll_batch
from hhsa.eval.retrieval import evaluate_retrieval_length
from hhsa.utils.batch_tuner import probe_optimal_batch_size
from hhsa.utils.device import empty_cache, get_device, get_environment_info, set_seed, synchronize
from hhsa.utils.run_log import make_run_record, save_json, save_run_manifest


@dataclass
class _EvalRuntime:
    cfg: dict[str, Any]
    device: torch.device
    env_info: dict[str, Any]
    model_repo: str
    model_rev: str
    dataset_sha: str
    dev_docs: list[dict[str, Any]]
    sdpa_by_len: dict[int, dict[str, float]]
    tokenizer: Any
    model: torch.nn.Module
    num_layers: int
    lm_chunk: int
    n_boot: int
    boot_seed: int
    cooldown_s: float
    max_safe_doc_s: float
    chunk_map: dict[int, int]


def _select_screen_docs(docs: list[dict[str, Any]], per_domain: int, min_len: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for dom in ("en", "ja", "code"):
        cands = [d for d in docs if d["domain"] == dom and int(d["token_count"]) >= min_len]
        out.extend(cands[:per_domain])
    return out


def _select_balanced_docs(docs: list[dict[str, Any]], max_docs: int) -> list[dict[str, Any]]:
    """Select up to max_docs balanced round-robin across EN/JA/Code domains."""
    if len(docs) <= max_docs:
        return list(docs)
    buckets = [
        [d for d in docs if d["domain"] == dom]
        for dom in ("en", "ja", "code")
    ]
    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < max_docs:
        added = False
        for bucket in buckets:
            if idx < len(bucket) and len(out) < max_docs:
                out.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def _evenly_spaced_layers(total_layers: int, count: int) -> list[int]:
    if count >= total_layers:
        return list(range(total_layers))
    if count <= 1:
        return [total_layers // 2]
    return sorted({int(round(i * (total_layers - 1) / (count - 1))) for i in range(count)})


def _load_phase0_sdpa_doc_nlls(phase0_nll_path: Path) -> dict[int, dict[str, float]]:
    if not phase0_nll_path.exists():
        return {}
    with phase0_nll_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    out: dict[int, dict[str, float]] = {}
    for k_str, entry in data.get("by_length", {}).items():
        if entry.get("status") == "ok" and "per_doc" in entry:
            out[int(k_str)] = {d["doc_id"]: float(d["nll"]) for d in entry["per_doc"]}
    return out


def _load_runtime(config_path: Path, prefer_device: str | None) -> _EvalRuntime:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg["seeds"][0]))
    device = get_device(prefer_device)
    env_info = get_environment_info(device)
    model_repo = cfg["model"]["repo_id"]
    model_rev = cfg["model"]["revision"]
    corpus_dir = Path(cfg["corpus"]["dir"])
    dataset_sha = cfg["corpus"]["dataset_sha"]
    eval_cfg = cfg["eval"]
    safety = cfg.get("gpu_safety", {})

    dev_docs = load_corpus_split(corpus_dir, cfg["corpus"].get("split", "dev"))
    sdpa_by_len = _load_phase0_sdpa_doc_nlls(Path("runs/phase0_baseline_qwen3_0.6b/nll_results.json"))

    tokenizer = AutoTokenizer.from_pretrained(model_repo, revision=model_rev)
    dtype = torch.bfloat16 if device.type in ("xpu", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_repo, revision=model_rev, dtype=dtype, attn_implementation="eager"
    ).to(device)
    model.eval()
    num_layers = int(model.config.num_hidden_layers)

    return _EvalRuntime(
        cfg=cfg,
        device=device,
        env_info=env_info,
        model_repo=model_repo,
        model_rev=model_rev,
        dataset_sha=dataset_sha,
        dev_docs=dev_docs,
        sdpa_by_len=sdpa_by_len,
        tokenizer=tokenizer,
        model=model,
        num_layers=num_layers,
        lm_chunk=int(eval_cfg["lm_head_chunk_size"]),
        n_boot=int(eval_cfg["bootstrap_resamples"]),
        boot_seed=int(eval_cfg["bootstrap_seed"]),
        cooldown_s=float(safety.get("inter_doc_cooldown_ms", 100)) / 1000.0,
        max_safe_doc_s=float(safety.get("max_safe_doc_seconds", 35.0)),
        chunk_map={int(k): int(v) for k, v in safety.get("chunk_sizes", {}).items()},
    )


def _cleanup_runtime(rt: _EvalRuntime) -> None:
    del rt.model
    gc.collect()
    empty_cache(rt.device)


def _resolve_candidate_config(
    out_dir: Path,
    seed: int,
    token_budget: int | None,
    block_size: int | None,
    sparse_layers_arg: str | None,
) -> tuple[str, OracleConfig]:
    o3_path = out_dir / "o3_results.json"
    if (
        token_budget is None
        and block_size is None
        and sparse_layers_arg is None
        and o3_path.exists()
    ):
        with o3_path.open("r", encoding="utf-8") as f:
            o3_data = json.load(f)
        cand = o3_data.get("gate1_candidate")
        if cand:
            sl_raw = cand.get("sparse_layers")
            sl = None if (sl_raw is None or sl_raw == "all") else frozenset(int(x) for x in sl_raw)
            return str(cand["name"]), OracleConfig(
                mode=cand["mode"],
                token_budget=int(cand["token_budget"]),
                block_size=int(cand["block_size"]),
                sparse_layers=sl,
                seed=seed,
            )

    k = 512 if token_budget is None else int(token_budget)
    r = 4 if block_size is None else int(block_size)
    if sparse_layers_arg is None or sparse_layers_arg.strip().lower() == "all":
        sl = None
        layer_tag = "all"
    else:
        parsed = [int(x.strip()) for x in sparse_layers_arg.split(",") if x.strip()]
        sl = frozenset(parsed)
        layer_tag = f"L{len(parsed)}"
    mode = "token_oracle" if r == 1 else "block_oracle_sum"
    return f"{layer_tag}_{mode}_r{r}_K{k}", OracleConfig(
        mode=mode,  # type: ignore[arg-type]
        token_budget=k,
        block_size=r,
        sparse_layers=sl,
        seed=seed,
    )


@torch.no_grad()
def evaluate_oracle_config_nll(
    *,
    label: str,
    model: torch.nn.Module,
    tokenizer: Any,
    docs: list[dict[str, Any]],
    seq_len: int,
    oracle_cfg: OracleConfig,
    device: torch.device,
    lm_head_chunk_size: int,
    query_chunk_size: int,
    cooldown_s: float,
    bootstrap_resamples: int,
    bootstrap_seed: int,
    dense_adapter_doc_nlls: dict[str, float] | None = None,
    sdpa_doc_nlls: dict[str, float] | None = None,
    max_safe_doc_seconds: float | None = None,
    batch_size: int | str = "auto",
) -> dict[str, Any]:
    diag = OracleDiagnostics(token_budget=oracle_cfg.token_budget)
    backend = OracleAttentionBackend(oracle_cfg, diagnostics=diag)
    adapter = Qwen3Adapter(query_chunk_size=query_chunk_size, attention_backend=backend)
    adapter.install(model)

    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    if docs:
        sample_ids = tokenizer.encode(docs[0]["text"], add_special_tokens=False)[:seq_len]

        def _probe_oracle(cand_b: int, qc_probe: int) -> None:
            adapter.set_query_chunk_size(qc_probe)
            ids_t, mask_t = prepare_nll_batch([sample_ids] * cand_b, device, pad_token_id=pad_id)
            _ = compute_batch_nll(
                model, ids_t, attention_mask=mask_t, lm_head_chunk_size=lm_head_chunk_size
            )

        probe = probe_optimal_batch_size(
            device=device,
            mode=f"oracle_{oracle_cfg.mode}",
            seq_len=seq_len,
            probe_fn=_probe_oracle,
            requested_batch_size=batch_size,
            configured_query_chunk_size=query_chunk_size,
            configured_cooldown_s=cooldown_s,
            max_items=len(docs),
            profile_key=f"oracle_{oracle_cfg.mode}_{type(model).__name__}",
            cleanup_fn=lambda: (adapter.reset_state(), diag.reset()),
        )
        eff_b = max(1, probe.batch_size)
        eff_qc = probe.query_chunk_size
        eff_cooldown = probe.cooldown_s
        adapter.set_query_chunk_size(eff_qc)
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

            if (
                max_safe_doc_seconds is not None
                and eff_b == 1
                and dt > max_safe_doc_seconds
                and b_start == 0
                and len(docs) > 1
            ):
                print(
                    f"[{label}] single doc took {dt:.1f}s > {max_safe_doc_seconds:.1f}s guard; aborting rest safely.",
                    flush=True,
                )
                return {
                    "label": label,
                    "seq_len": seq_len,
                    "status": "blocked_time_guard",
                    "probe_doc_seconds": dt,
                    "num_docs": 1,
                    "nll": None,
                    "ppl": None,
                }

            if eff_cooldown > 0.0:
                time.sleep(eff_cooldown)
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        msg = str(exc).lower()
        if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in msg or "out_of_device_memory" in msg:
            return {
                "label": label,
                "seq_len": seq_len,
                "status": "oom",
                "num_docs": len(nll_list),
                "nll": None,
                "ppl": None,
                "error": str(exc),
            }
        raise
    finally:
        adapter.uninstall(model)

    tw_nll = total_loss_sum / total_tokens
    doc_mean, ci_lo, ci_hi = paired_bootstrap_ci(
        nll_list, n_resamples=bootstrap_resamples, seed=bootstrap_seed
    )

    delta_adapter: dict[str, Any] | None = None
    if dense_adapter_doc_nlls:
        paired_b = [dense_adapter_doc_nlls[d["doc_id"]] for d in docs if d["doc_id"] in dense_adapter_doc_nlls]
        if len(paired_b) == len(docs):
            dm, dlo, dhi = paired_bootstrap_ci(
                nll_list, paired_b, n_resamples=bootstrap_resamples, seed=bootstrap_seed
            )
            delta_adapter = {"mean": dm, "ci_95": [dlo, dhi]}

    delta_sdpa: dict[str, Any] | None = None
    if sdpa_doc_nlls:
        paired_s = [sdpa_doc_nlls[d["doc_id"]] for d in docs if d["doc_id"] in sdpa_doc_nlls]
        if len(paired_s) == len(docs):
            sm, slo, shi = paired_bootstrap_ci(
                nll_list, paired_s, n_resamples=bootstrap_resamples, seed=bootstrap_seed
            )
            delta_sdpa = {"mean": sm, "ci_95": [slo, shi]}

    diag_global = diag.summary().get("global")
    by_domain = {
        dom: {
            "num_docs": len(vals),
            "nll_mean": float(sum(vals) / len(vals)),
            "ppl": math.exp(sum(vals) / len(vals)),
        }
        for dom, vals in sorted(domain_nlls.items())
    }

    delta_str = f"{delta_adapter['mean']:+.4f}" if delta_adapter else "ref"
    sdpa_str = f"{delta_sdpa['mean']:+.4f}" if delta_sdpa else "n/a"
    mr_str = (
        f"{diag_global['mass_recall_eligible_mean']:.4f}"
        if diag_global and diag_global.get("mass_recall_eligible_mean") is not None
        else "n/a"
    )
    print(
        f"[{label} N={seq_len} n={len(docs)}] nll={tw_nll:.4f} ppl={math.exp(tw_nll):.3f} "
        f"Δadapt={delta_str} Δsdpa={sdpa_str} mass_rec_el={mr_str} ({sum(doc_times):.1f}s)",
        flush=True,
    )

    return {
        "label": label,
        "seq_len": seq_len,
        "status": "ok",
        "num_docs": len(docs),
        "total_eval_tokens": total_tokens,
        "mode": oracle_cfg.mode,
        "token_budget": oracle_cfg.token_budget,
        "block_size": oracle_cfg.block_size,
        "sparse_layers": (
            sorted(oracle_cfg.sparse_layers)
            if oracle_cfg.sparse_layers is not None
            else "all"
        ),
        "seed": oracle_cfg.seed,
        "token_weighted_nll": tw_nll,
        "ppl": math.exp(tw_nll),
        "doc_mean_nll": doc_mean,
        "ci_95": [ci_lo, ci_hi],
        "delta_vs_dense_adapter": delta_adapter,
        "delta_vs_phase0_sdpa": delta_sdpa,
        "oracle_diagnostics": diag_global,
        "by_domain": by_domain,
        "per_doc_nll": per_doc,
        "elapsed_seconds": float(sum(doc_times)),
    }


def _strip_per_doc(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if k != "per_doc_nll"}


@torch.no_grad()
def run_o1(*, config_path: Path, out_dir: Path, prefer_device: str | None = None) -> dict[str, Any]:
    rt = _load_runtime(config_path, prefer_device)
    try:
        per_dom = int(rt.cfg["corpus"]["screen_docs_per_domain"])
        screen_2k = _select_screen_docs(rt.dev_docs, per_dom, 2048)
        qc_2k = rt.chunk_map.get(2048, 256)
        sdpa_2k = rt.sdpa_by_len.get(2048, {})

        dense_2k_scr = evaluate_oracle_config_nll(
            label="O1_dense_adapter",
            model=rt.model,
            tokenizer=rt.tokenizer,
            docs=screen_2k,
            seq_len=2048,
            oracle_cfg=OracleConfig("dense", token_budget=2048, block_size=1),
            device=rt.device,
            lm_head_chunk_size=rt.lm_chunk,
            query_chunk_size=qc_2k,
            cooldown_s=rt.cooldown_s,
            bootstrap_resamples=rt.n_boot,
            bootstrap_seed=rt.boot_seed,
            sdpa_doc_nlls=sdpa_2k,
        )
        dense_map = dense_2k_scr["per_doc_nll"]
        o1_runs: list[dict[str, Any]] = [_strip_per_doc(dense_2k_scr)]

        o1_cfg = rt.cfg["matrices"]["o1"]
        l_single = frozenset({int(o1_cfg["single_layer_idx"])})

        def _run_2k(label: str, ocfg: OracleConfig) -> None:
            res = evaluate_oracle_config_nll(
                label=label,
                model=rt.model,
                tokenizer=rt.tokenizer,
                docs=screen_2k,
                seq_len=2048,
                oracle_cfg=ocfg,
                device=rt.device,
                lm_head_chunk_size=rt.lm_chunk,
                query_chunk_size=qc_2k,
                cooldown_s=rt.cooldown_s,
                bootstrap_resamples=rt.n_boot,
                bootstrap_seed=rt.boot_seed,
                dense_adapter_doc_nlls=dense_map,
                sdpa_doc_nlls=sdpa_2k,
            )
            o1_runs.append(_strip_per_doc(res))

        # Single-layer O1
        for k in o1_cfg["k_values"]:
            for r in o1_cfg["block_sizes"]:
                mode = "token_oracle" if int(r) == 1 else "block_oracle_sum"
                _run_2k(
                    f"O1_L{o1_cfg['single_layer_idx']}_{mode}_r{r}_K{k}",
                    OracleConfig(mode, token_budget=int(k), block_size=int(r), sparse_layers=l_single),  # type: ignore[arg-type]
                )

        # Full-layer O1 + recent controls
        for k in o1_cfg["k_values"]:
            for r in o1_cfg["block_sizes"]:
                mode = "token_oracle" if int(r) == 1 else "block_oracle_sum"
                _run_2k(
                    f"O1_all_{mode}_r{r}_K{k}",
                    OracleConfig(mode, token_budget=int(k), block_size=int(r)),  # type: ignore[arg-type]
                )
            _run_2k(
                f"O1_all_recent_K{k}",
                OracleConfig("recent", token_budget=int(k), block_size=1),
            )

        # Controls at K=512: max pooling and random (r=1, r=4)
        for label, ocfg in (
            ("O1_all_block_oracle_max_r4_K512", OracleConfig("block_oracle_max", token_budget=512, block_size=4)),
            ("O1_all_random_r1_K512", OracleConfig("random", token_budget=512, block_size=1, seed=42)),
            ("O1_all_random_r4_K512", OracleConfig("random", token_budget=512, block_size=4, seed=42)),
        ):
            _run_2k(label, ocfg)

        payload = {"seq_len": 2048, "num_docs": len(screen_2k), "runs": o1_runs}
        save_json(out_dir / "o1_results.json", payload)
        return payload
    finally:
        _cleanup_runtime(rt)


@torch.no_grad()
def run_o2_o3(*, config_path: Path, out_dir: Path, prefer_device: str | None = None) -> dict[str, Any]:
    rt = _load_runtime(config_path, prefer_device)
    try:
        per_dom = int(rt.cfg["corpus"]["screen_docs_per_domain"])
        screen_4k = _select_screen_docs(rt.dev_docs, per_dom, 4096)
        qc_4k = rt.chunk_map.get(4096, 256)
        sdpa_4k = rt.sdpa_by_len.get(4096, {})
        o2_cfg = rt.cfg["matrices"]["o2"]
        o2_k = int(o2_cfg["token_budget"])
        max_dnll = float(rt.cfg["gate1_criteria"]["max_delta_nll"])

        dense_4k_scr = evaluate_oracle_config_nll(
            label="O2_dense_adapter",
            model=rt.model,
            tokenizer=rt.tokenizer,
            docs=screen_4k,
            seq_len=4096,
            oracle_cfg=OracleConfig("dense", token_budget=4096, block_size=1),
            device=rt.device,
            lm_head_chunk_size=rt.lm_chunk,
            query_chunk_size=qc_4k,
            cooldown_s=rt.cooldown_s,
            bootstrap_resamples=rt.n_boot,
            bootstrap_seed=rt.boot_seed,
            sdpa_doc_nlls=sdpa_4k,
        )
        dense_map = dense_4k_scr["per_doc_nll"]
        o2_runs: list[dict[str, Any]] = [_strip_per_doc(dense_4k_scr)]

        def _run_4k(label: str, ocfg: OracleConfig) -> dict[str, Any]:
            res = evaluate_oracle_config_nll(
                label=label,
                model=rt.model,
                tokenizer=rt.tokenizer,
                docs=screen_4k,
                seq_len=4096,
                oracle_cfg=ocfg,
                device=rt.device,
                lm_head_chunk_size=rt.lm_chunk,
                query_chunk_size=qc_4k,
                cooldown_s=rt.cooldown_s,
                bootstrap_resamples=rt.n_boot,
                bootstrap_seed=rt.boot_seed,
                dense_adapter_doc_nlls=dense_map,
                sdpa_doc_nlls=sdpa_4k,
            )
            return _strip_per_doc(res)

        for r in o2_cfg["block_sizes"]:
            mode = "token_oracle" if int(r) == 1 else "block_oracle_sum"
            o2_runs.append(
                _run_4k(
                    f"O2_all_{mode}_r{r}_K{o2_k}",
                    OracleConfig(mode, token_budget=o2_k, block_size=int(r)),  # type: ignore[arg-type]
                )
            )

        for label, ocfg in (
            ("O2_all_block_oracle_max_r4_K512", OracleConfig("block_oracle_max", token_budget=o2_k, block_size=4)),
            ("O2_all_recent_K512", OracleConfig("recent", token_budget=o2_k, block_size=1)),
            ("O2_all_random_r4_K512", OracleConfig("random", token_budget=o2_k, block_size=4, seed=42)),
        ):
            o2_runs.append(_run_4k(label, ocfg))

        # Select O2 adopted block size: prefer r=4 if passing, else largest passing r, else fallback r=4
        passing_o2 = [
            run
            for run in o2_runs
            if run.get("mode") in ("block_oracle_sum", "token_oracle")
            and (run.get("delta_vs_dense_adapter") or {}).get("mean", 999.0) <= max_dnll
        ]
        if passing_o2:
            r4_pass = [x for x in passing_o2 if x["block_size"] == 4]
            adopted_o2 = r4_pass[0] if r4_pass else max(passing_o2, key=lambda x: x["block_size"])
        else:
            r4_cand = [x for x in o2_runs if x.get("mode") == "block_oracle_sum" and x["block_size"] == 4]
            adopted_o2 = r4_cand[0]

        adopted_r = int(adopted_o2["block_size"])
        adopted_mode = str(adopted_o2["mode"])
        adopted_k = o2_k
        save_json(
            out_dir / "o2_results.json",
            {
                "seq_len": 4096,
                "num_docs": len(screen_4k),
                "adopted_setting": {"mode": adopted_mode, "block_size": adopted_r, "token_budget": adopted_k},
                "runs": o2_runs,
            },
        )

        # ---- O3: Replaced layers & placement at N=4096 ----
        o3_cfg = rt.cfg["matrices"]["o3"]
        o3_runs: list[dict[str, Any]] = []
        half = rt.num_layers // 2
        layer_specs: list[tuple[str, list[int]]] = [
            ("count_1_L14", [half]),
            ("count_7_even", _evenly_spaced_layers(rt.num_layers, 7)),
            ("count_14_even", _evenly_spaced_layers(rt.num_layers, half)),
            ("count_14_first_half", list(range(0, half))),
            ("count_14_second_half", list(range(half, rt.num_layers))),
        ]
        if o3_cfg.get("include_skip_early_3", True):
            layer_specs.append(("count_25_skip_L0_L2", list(range(3, rt.num_layers))))

        for name, l_list in layer_specs:
            o3_runs.append(
                _run_4k(
                    f"O3_{name}_{adopted_mode}_r{adopted_r}_K{adopted_k}",
                    OracleConfig(
                        adopted_mode,  # type: ignore[arg-type]
                        token_budget=adopted_k,
                        block_size=adopted_r,
                        sparse_layers=frozenset(l_list),
                    ),
                )
            )
        o3_runs.append({**adopted_o2, "label": f"O3_count_28_all_{adopted_mode}_r{adopted_r}_K{adopted_k}"})

        # Fallback K=1024 r=4 if all-28 at r=4 K=512 exceeded max_delta_nll
        r4_all28 = [x for x in o2_runs if x.get("mode") == "block_oracle_sum" and x["block_size"] == 4]
        r4_dnll = (r4_all28[0].get("delta_vs_dense_adapter") or {}).get("mean", 999.0) if r4_all28 else 999.0
        if (adopted_o2.get("delta_vs_dense_adapter") or {}).get("mean", 999.0) > max_dnll or r4_dnll > max_dnll:
            o3_runs.append(
                _run_4k(
                    "O3_fallback_all_block_oracle_sum_r4_K1024",
                    OracleConfig("block_oracle_sum", token_budget=1024, block_size=4),
                )
            )

        # Select primary Gate 1 candidate
        if (adopted_o2.get("delta_vs_dense_adapter") or {}).get("mean", 999.0) <= max_dnll:
            gate1_cand = {
                "name": f"all_{adopted_mode}_r{adopted_r}_K{adopted_k}",
                "mode": adopted_mode,
                "token_budget": adopted_k,
                "block_size": adopted_r,
                "sparse_layers": "all",
            }
        else:
            passing_o3 = [
                x
                for x in o3_runs
                if (x.get("delta_vs_dense_adapter") or {}).get("mean", 999.0) <= max_dnll
            ]
            if passing_o3:
                best = max(
                    passing_o3,
                    key=lambda x: (
                        rt.num_layers if x["sparse_layers"] == "all" else len(x["sparse_layers"]),
                        -x["token_budget"],
                    ),
                )
                gate1_cand = {
                    "name": best["label"],
                    "mode": best["mode"],
                    "token_budget": int(best["token_budget"]),
                    "block_size": int(best["block_size"]),
                    "sparse_layers": best["sparse_layers"],
                }
            else:
                gate1_cand = {
                    "name": "all_block_oracle_sum_r4_K1024",
                    "mode": "block_oracle_sum",
                    "token_budget": 1024,
                    "block_size": 4,
                    "sparse_layers": "all",
                }

        o3_payload = {
            "seq_len": 4096,
            "num_docs": len(screen_4k),
            "adopted_setting": {"mode": adopted_mode, "block_size": adopted_r, "token_budget": adopted_k},
            "gate1_candidate": gate1_cand,
            "runs": o3_runs,
        }
        save_json(out_dir / "o3_results.json", o3_payload)
        return o3_payload
    finally:
        _cleanup_runtime(rt)


@torch.no_grad()
def run_confirm(
    *,
    config_path: Path,
    out_dir: Path,
    token_budget: int | None = None,
    block_size: int | None = None,
    sparse_layers_arg: str | None = None,
    prefer_device: str | None = None,
) -> dict[str, Any]:
    rt = _load_runtime(config_path, prefer_device)
    try:
        seed = int(rt.cfg["seeds"][0])
        gate1_name, gate1_cfg = _resolve_candidate_config(
            out_dir, seed, token_budget, block_size, sparse_layers_arg
        )
        max_dnll = float(rt.cfg["gate1_criteria"]["max_delta_nll"])
        max_ret_drop = float(rt.cfg["gate1_criteria"]["max_retrieval_em_drop_pp"])

        full_2k = [d for d in rt.dev_docs if int(d["token_count"]) >= 2048]
        full_4k = [d for d in rt.dev_docs if int(d["token_count"]) >= 4096]
        qc_2k = rt.chunk_map.get(2048, 256)
        qc_4k = rt.chunk_map.get(4096, 256)
        sdpa_2k = rt.sdpa_by_len.get(2048, {})
        sdpa_4k = rt.sdpa_by_len.get(4096, {})

        dense_2k_full = evaluate_oracle_config_nll(
            label="full_dev_dense_adapter_2048",
            model=rt.model,
            tokenizer=rt.tokenizer,
            docs=full_2k,
            seq_len=2048,
            oracle_cfg=OracleConfig("dense", token_budget=2048, block_size=1),
            device=rt.device,
            lm_head_chunk_size=rt.lm_chunk,
            query_chunk_size=qc_2k,
            cooldown_s=rt.cooldown_s,
            bootstrap_resamples=rt.n_boot,
            bootstrap_seed=rt.boot_seed,
            sdpa_doc_nlls=sdpa_2k,
        )
        dense_4k_full = evaluate_oracle_config_nll(
            label="full_dev_dense_adapter_4096",
            model=rt.model,
            tokenizer=rt.tokenizer,
            docs=full_4k,
            seq_len=4096,
            oracle_cfg=OracleConfig("dense", token_budget=4096, block_size=1),
            device=rt.device,
            lm_head_chunk_size=rt.lm_chunk,
            query_chunk_size=qc_4k,
            cooldown_s=rt.cooldown_s,
            bootstrap_resamples=rt.n_boot,
            bootstrap_seed=rt.boot_seed,
            sdpa_doc_nlls=sdpa_4k,
        )

        confirm_configs: list[tuple[str, OracleConfig]] = [(gate1_name, gate1_cfg)]
        if not (gate1_cfg.mode == "token_oracle" and gate1_cfg.block_size == 1):
            confirm_configs.append(
                (
                    f"token_oracle_r1_K{gate1_cfg.token_budget}",
                    OracleConfig(
                        "token_oracle",
                        token_budget=gate1_cfg.token_budget,
                        block_size=1,
                        sparse_layers=gate1_cfg.sparse_layers,
                        seed=seed,
                    ),
                )
            )
        confirm_configs.append(
            (
                f"recent_K{gate1_cfg.token_budget}",
                OracleConfig(
                    "recent",
                    token_budget=gate1_cfg.token_budget,
                    block_size=1,
                    sparse_layers=gate1_cfg.sparse_layers,
                    seed=seed,
                ),
            )
        )

        full_2k_runs: list[dict[str, Any]] = [_strip_per_doc(dense_2k_full)]
        full_4k_runs: list[dict[str, Any]] = [_strip_per_doc(dense_4k_full)]

        for cname, ccfg in confirm_configs:
            full_2k_runs.append(
                _strip_per_doc(
                    evaluate_oracle_config_nll(
                        label=f"full_dev_{cname}_2048",
                        model=rt.model,
                        tokenizer=rt.tokenizer,
                        docs=full_2k,
                        seq_len=2048,
                        oracle_cfg=ccfg,
                        device=rt.device,
                        lm_head_chunk_size=rt.lm_chunk,
                        query_chunk_size=qc_2k,
                        cooldown_s=rt.cooldown_s,
                        bootstrap_resamples=rt.n_boot,
                        bootstrap_seed=rt.boot_seed,
                        dense_adapter_doc_nlls=dense_2k_full["per_doc_nll"],
                        sdpa_doc_nlls=sdpa_2k,
                    )
                )
            )
            full_4k_runs.append(
                _strip_per_doc(
                    evaluate_oracle_config_nll(
                        label=f"full_dev_{cname}_4096",
                        model=rt.model,
                        tokenizer=rt.tokenizer,
                        docs=full_4k,
                        seq_len=4096,
                        oracle_cfg=ccfg,
                        device=rt.device,
                        lm_head_chunk_size=rt.lm_chunk,
                        query_chunk_size=qc_4k,
                        cooldown_s=rt.cooldown_s,
                        bootstrap_resamples=rt.n_boot,
                        bootstrap_seed=rt.boot_seed,
                        dense_adapter_doc_nlls=dense_4k_full["per_doc_nll"],
                        sdpa_doc_nlls=sdpa_4k,
                    )
                )
            )

        cand_meta = {
            "name": gate1_name,
            "mode": gate1_cfg.mode,
            "token_budget": gate1_cfg.token_budget,
            "block_size": gate1_cfg.block_size,
            "sparse_layers": sorted(gate1_cfg.sparse_layers) if gate1_cfg.sparse_layers is not None else "all",
        }
        full_confirm = {"gate1_candidate": cand_meta, "2048": full_2k_runs, "4096": full_4k_runs}
        save_json(out_dir / "full_dev_confirm.json", full_confirm)

        # ---- Retrieval verification on Gate 1 candidate (N=2048, N=4096) ----
        ret_cfg = rt.cfg["eval"]["retrieval"]
        ret_by_len: dict[str, Any] = {}
        for ctx_len in (2048, 4096):
            q_chunk = rt.chunk_map.get(ctx_len, 256)
            ret_backend = OracleAttentionBackend(gate1_cfg)
            ret_adapter = Qwen3Adapter(query_chunk_size=q_chunk, attention_backend=ret_backend)
            ret_adapter.install(rt.model)
            try:
                ret_res = evaluate_retrieval_length(
                    rt.model,
                    rt.tokenizer,
                    rt.dev_docs,
                    context_len=ctx_len,
                    depths=[float(d) for d in ret_cfg["depths"]],
                    seeds=[int(s) for s in ret_cfg["seeds"]],
                    max_new_tokens=int(ret_cfg["max_new_tokens"]),
                    device=rt.device,
                )
            finally:
                ret_adapter.uninstall(rt.model)
            ret_by_len[str(ctx_len)] = ret_res
            print(
                f"[Retrieval N={ctx_len} {gate1_name}] em={ret_res.get('retrieval_em')} "
                f"({ret_res.get('correct')}/{ret_res.get('total')})",
                flush=True,
            )

        save_json(out_dir / "retrieval_oracle.json", {"gate1_candidate": cand_meta, "by_length": ret_by_len})

        # Gate 1 Section 15 manifest at N=4096
        cand_2k = full_2k_runs[1]
        cand_4k = full_4k_runs[1]
        cand_diag = cand_4k.get("oracle_diagnostics") or {}
        pass_2k_nll = (cand_2k.get("delta_vs_dense_adapter") or {}).get("mean", 999.0) <= max_dnll
        pass_4k_nll = (cand_4k.get("delta_vs_dense_adapter") or {}).get("mean", 999.0) <= max_dnll
        pass_2k_ret = (1.0 - float(ret_by_len["2048"].get("retrieval_em") or 0.0)) * 100.0 <= max_ret_drop
        pass_4k_ret = (1.0 - float(ret_by_len["4096"].get("retrieval_em") or 0.0)) * 100.0 <= max_ret_drop
        manifest = make_run_record(
            run_id=f"phase1_oracle_{gate1_name}_n4096",
            phase=1,
            parent_run="phase0_baseline_qwen3_0.6b_n4096",
            status="passed" if (pass_2k_nll and pass_4k_nll and pass_2k_ret and pass_4k_ret) else "failed",
            seed=seed,
            environment=rt.env_info,
            model_sha=rt.model_rev,
            tokenizer_sha=rt.model_rev,
            dataset_sha=rt.dataset_sha,
            config={
                "dtype": "bf16" if rt.device.type in ("xpu", "cuda") else "fp32",
                "sequence_length": 4096,
                "block_size": gate1_cfg.block_size,
                "token_budget": gate1_cfg.token_budget,
                "candidate_budget": None,
                "group_size": None,
                "sparse_layers": (
                    sorted(gate1_cfg.sparse_layers)
                    if gate1_cfg.sparse_layers is not None
                    else list(range(rt.num_layers))
                ),
                "kv_mode": "independent",
                "train_tokens": 0,
            },
            metrics={
                "nll": cand_4k.get("token_weighted_nll"),
                "ppl": cand_4k.get("ppl"),
                "retrieval_em": ret_by_len["4096"].get("retrieval_em"),
                "mass_recall": cand_diag.get("mass_recall_eligible_mean"),
                "candidate_recall": None,
                "prefill_ms": None,
                "decode_ms_per_token": None,
                "peak_vram_bytes": None,
                "kv_bytes_per_token": None,
            },
            artifact_paths=[
                str((out_dir / "full_dev_confirm.json").as_posix()),
                str((out_dir / "retrieval_oracle.json").as_posix()),
            ],
            command="uv run python -m hhsa.eval.oracle_eval --stage confirm",
            notes=(
                f"Gate1 candidate {gate1_name}: "
                f"N=2048 Δadapt={(cand_2k.get('delta_vs_dense_adapter') or {}).get('mean')}, "
                f"N=4096 Δadapt={(cand_4k.get('delta_vs_dense_adapter') or {}).get('mean')}, "
                f"Δsdpa={(cand_4k.get('delta_vs_phase0_sdpa') or {}).get('mean')}, "
                f"Ret@2K={ret_by_len['2048'].get('retrieval_em')}, "
                f"Ret@4K={ret_by_len['4096'].get('retrieval_em')}."
            ),
        )
        save_run_manifest(out_dir, manifest, "manifest.yaml")
        return full_confirm
    finally:
        _cleanup_runtime(rt)


@torch.no_grad()
def run_o4_long_context(
    *,
    config_path: Path,
    out_dir: Path,
    token_budget: int | None = None,
    block_size: int | None = None,
    sparse_layers_arg: str | None = None,
    prefer_device: str | None = None,
) -> dict[str, Any]:
    rt = _load_runtime(config_path, prefer_device)
    try:
        seed = int(rt.cfg["seeds"][0])
        gate1_name, oracle_cfg = _resolve_candidate_config(
            out_dir, seed, token_budget, block_size, sparse_layers_arg
        )
        sparse_layers_list = (
            sorted(oracle_cfg.sparse_layers)
            if oracle_cfg.sparse_layers is not None
            else list(range(rt.num_layers))
        )
        ret_cfg = rt.cfg["eval"]["retrieval"]
        o4_cfg = rt.cfg["matrices"]["o4"]
        max_o4_docs = int(o4_cfg.get("max_docs", 12))

        o4_by_len: dict[str, Any] = {}
        stop_escalating = False
        stop_reason: str | None = None

        for seq_len_raw in o4_cfg["seq_lens"]:
            seq_len = int(seq_len_raw)
            qc = rt.chunk_map.get(seq_len, 64)
            eligible_all = [d for d in rt.dev_docs if int(d["token_count"]) >= seq_len]
            docs_eval = _select_balanced_docs(eligible_all, max_docs=max_o4_docs)

            if stop_escalating:
                o4_by_len[str(seq_len)] = {
                    "seq_len": seq_len,
                    "status": "blocked",
                    "reason": stop_reason,
                    "num_eligible_docs": len(eligible_all),
                    "num_eval_docs": 0,
                    "dense_adapter": None,
                    "oracle": None,
                    "retrieval": None,
                }
                continue

            if not docs_eval:
                o4_by_len[str(seq_len)] = {
                    "seq_len": seq_len,
                    "status": "no_eligible_docs",
                    "num_eligible_docs": 0,
                    "num_eval_docs": 0,
                }
                continue

            dense_res = evaluate_oracle_config_nll(
                label=f"O4_dense_adapter_{seq_len}",
                model=rt.model,
                tokenizer=rt.tokenizer,
                docs=docs_eval,
                seq_len=seq_len,
                oracle_cfg=OracleConfig("dense", token_budget=seq_len, block_size=1),
                device=rt.device,
                lm_head_chunk_size=rt.lm_chunk,
                query_chunk_size=qc,
                cooldown_s=rt.cooldown_s,
                bootstrap_resamples=rt.n_boot,
                bootstrap_seed=rt.boot_seed,
                sdpa_doc_nlls=rt.sdpa_by_len.get(seq_len),
                max_safe_doc_seconds=rt.max_safe_doc_s,
            )
            if dense_res.get("status") != "ok":
                stop_escalating = True
                stop_reason = (
                    f"N={seq_len} dense probe stopped by display-GPU guard "
                    f"({dense_res.get('status')}, probe_s={dense_res.get('probe_doc_seconds')})"
                )
                o4_by_len[str(seq_len)] = {
                    "seq_len": seq_len,
                    "status": "blocked",
                    "reason": stop_reason,
                    "num_eligible_docs": len(eligible_all),
                    "num_eval_docs": 0,
                    "dense_adapter": dense_res,
                    "oracle": None,
                    "retrieval": None,
                }
                continue

            oracle_res = evaluate_oracle_config_nll(
                label=f"O4_{gate1_name}_{seq_len}",
                model=rt.model,
                tokenizer=rt.tokenizer,
                docs=docs_eval,
                seq_len=seq_len,
                oracle_cfg=oracle_cfg,
                device=rt.device,
                lm_head_chunk_size=rt.lm_chunk,
                query_chunk_size=qc,
                cooldown_s=rt.cooldown_s,
                bootstrap_resamples=rt.n_boot,
                bootstrap_seed=rt.boot_seed,
                dense_adapter_doc_nlls=dense_res["per_doc_nll"],
                sdpa_doc_nlls=rt.sdpa_by_len.get(seq_len),
                max_safe_doc_seconds=rt.max_safe_doc_s,
            )
            if oracle_res.get("status") != "ok":
                stop_escalating = True
                stop_reason = (
                    f"N={seq_len} oracle stopped by display-GPU guard "
                    f"({oracle_res.get('status')}, probe_s={oracle_res.get('probe_doc_seconds')})"
                )
                o4_by_len[str(seq_len)] = {
                    "seq_len": seq_len,
                    "status": "blocked",
                    "reason": stop_reason,
                    "num_eligible_docs": len(eligible_all),
                    "num_eval_docs": 0,
                    "dense_adapter": _strip_per_doc(dense_res),
                    "oracle": oracle_res,
                    "retrieval": None,
                }
                continue

            avg_doc_s = float(oracle_res["elapsed_seconds"]) / max(1, len(docs_eval))
            ret_res: dict[str, Any] | None = None
            if seq_len <= 8192 or avg_doc_s < (rt.max_safe_doc_s * 0.5):
                ret_backend = OracleAttentionBackend(oracle_cfg)
                ret_adapter = Qwen3Adapter(query_chunk_size=qc, attention_backend=ret_backend)
                ret_adapter.install(rt.model)
                try:
                    ret_res = evaluate_retrieval_length(
                        rt.model,
                        rt.tokenizer,
                        rt.dev_docs,
                        context_len=seq_len,
                        depths=[float(d) for d in ret_cfg["depths"]],
                        seeds=[int(s) for s in ret_cfg["seeds"]],
                        max_new_tokens=int(ret_cfg["max_new_tokens"]),
                        device=rt.device,
                    )
                finally:
                    ret_adapter.uninstall(rt.model)
                print(
                    f"[Retrieval O4 N={seq_len} {gate1_name}] em={ret_res.get('retrieval_em')} "
                    f"({ret_res.get('correct')}/{ret_res.get('total')})",
                    flush=True,
                )

            o4_by_len[str(seq_len)] = {
                "seq_len": seq_len,
                "status": "ok",
                "num_eligible_docs": len(eligible_all),
                "num_eval_docs": len(docs_eval),
                "dense_adapter": _strip_per_doc(dense_res),
                "oracle": _strip_per_doc(oracle_res),
                "retrieval": ret_res,
            }

            if avg_doc_s * 3.0 > rt.max_safe_doc_s:
                stop_escalating = True
                stop_reason = (
                    f"Skipped N>{seq_len} to protect display GPU: "
                    f"N={seq_len} oracle avg doc={avg_doc_s:.1f}s (projected next > {rt.max_safe_doc_s:.1f}s)"
                )

        # Save Section 15 YAML manifests for every O4 length (ok or blocked)
        for seq_len_raw in o4_cfg["seq_lens"]:
            seq_len = int(seq_len_raw)
            entry = o4_by_len.get(str(seq_len), {})
            is_ok = entry.get("status") == "ok"
            oracle_entry = entry.get("oracle") or {}
            ret_entry = entry.get("retrieval") or {}
            manifest = make_run_record(
                run_id=f"phase1_oracle_o4_n{seq_len}",
                phase=1,
                parent_run=f"phase0_baseline_qwen3_0.6b_n{seq_len}",
                status="passed" if is_ok else "blocked",
                seed=seed,
                environment=rt.env_info,
                model_sha=rt.model_rev,
                tokenizer_sha=rt.model_rev,
                dataset_sha=rt.dataset_sha,
                config={
                    "dtype": "bf16" if rt.device.type in ("xpu", "cuda") else "fp32",
                    "sequence_length": seq_len,
                    "block_size": oracle_cfg.block_size,
                    "token_budget": oracle_cfg.token_budget,
                    "candidate_budget": None,
                    "group_size": None,
                    "sparse_layers": sparse_layers_list,
                    "kv_mode": "independent",
                    "train_tokens": 0,
                },
                metrics={
                    "nll": oracle_entry.get("token_weighted_nll") if is_ok else None,
                    "ppl": oracle_entry.get("ppl") if is_ok else None,
                    "retrieval_em": ret_entry.get("retrieval_em") if is_ok and ret_entry else None,
                    "mass_recall": (
                        (oracle_entry.get("oracle_diagnostics") or {}).get("mass_recall_eligible_mean")
                        if is_ok
                        else None
                    ),
                    "candidate_recall": None,
                    "prefill_ms": None,
                    "decode_ms_per_token": None,
                    "peak_vram_bytes": None,
                    "kv_bytes_per_token": None,
                },
                failure_reason=None if is_ok else entry.get("reason", entry.get("status")),
                artifact_paths=[str((out_dir / "o4_results.json").as_posix())],
                command="uv run python -m hhsa.eval.oracle_eval --stage o4",
            )
            save_run_manifest(out_dir, manifest, f"manifest_o4_n{seq_len}.yaml")

        out_payload = {
            "gate1_candidate": {
                "name": gate1_name,
                "mode": oracle_cfg.mode,
                "token_budget": oracle_cfg.token_budget,
                "block_size": oracle_cfg.block_size,
                "sparse_layers": sorted(oracle_cfg.sparse_layers) if oracle_cfg.sparse_layers is not None else "all",
            },
            "by_length": o4_by_len,
        }
        save_json(out_dir / "o4_results.json", out_payload)
        return out_payload
    finally:
        _cleanup_runtime(rt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 Oracle evaluations.")
    parser.add_argument("--stage", choices=["o1", "o2_o3", "confirm", "o4"], required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase1_oracle"))
    parser.add_argument("--token-budget", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--sparse-layers", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.stage == "o1":
        run_o1(config_path=args.config, out_dir=args.out_dir, prefer_device=args.device)
    elif args.stage == "o2_o3":
        run_o2_o3(config_path=args.config, out_dir=args.out_dir, prefer_device=args.device)
    elif args.stage == "confirm":
        run_confirm(
            config_path=args.config,
            out_dir=args.out_dir,
            token_budget=args.token_budget,
            block_size=args.block_size,
            sparse_layers_arg=args.sparse_layers,
            prefer_device=args.device,
        )
    else:
        run_o4_long_context(
            config_path=args.config,
            out_dir=args.out_dir,
            token_budget=args.token_budget,
            block_size=args.block_size,
            sparse_layers_arg=args.sparse_layers,
            prefer_device=args.device,
        )


if __name__ == "__main__":
    main()
