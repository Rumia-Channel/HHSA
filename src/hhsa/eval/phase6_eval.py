"""Phase 6 independent KV optimization evaluation harness (6a shared, 6b compressed, 6c quantized).

Evaluates each Phase 6 KV optimization arm independently on top of the accepted Phase 5
baseline (`p5_selective_reuse_g4`) or Dense baseline, measuring NLL/PPL with document-level
paired bootstrap 95% CI, Passkey retrieval EM, exact `kv_bytes_per_token` (including
quantization scale/zero-point overhead), compression ratio, and Peak VRAM (`AGENTS.md` §11).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.cache.compressed_kv_cache import CompressedKVBackend, CompressedKVConfig
from hhsa.cache.quantized_kv_cache import QuantizedKVBackend, QuantizedKVConfig
from hhsa.cache.shared_kv_cache import SharedKVBackend, SharedKVConfig
from hhsa.core.indexer import IndexerBank
from hhsa.core.phase5_reuse import Phase5Config, Phase5ReuseBackend
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.eval.nll import compute_document_nll, paired_bootstrap_ci
from hhsa.eval.retrieval import evaluate_retrieval_length
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.training.host_loading import load_host_backbone
from hhsa.utils.device import (
    empty_cache,
    get_device,
    get_environment_info,
    max_memory_allocated,
    max_memory_reserved,
    reset_peak_memory_stats,
    set_seed,
    synchronize,
)
from hhsa.utils.run_log import make_run_record, save_json, save_run_manifest


def _build_phase6_backend(
    arm_cfg: dict[str, Any],
    inner_backend: Any,
    layer_indices: list[int],
) -> tuple[Any, Any]:
    """Wrap `inner_backend` with a single independent Phase 6 KV mechanism."""
    family = str(arm_cfg["family"])
    if family == "6c_quantized":
        key_bits_raw = arm_cfg.get("key_bits")
        value_bits_raw = arm_cfg.get("value_bits")
        qcfg = QuantizedKVConfig(
            bits=int(arm_cfg.get("bits", 8)),
            group_size=int(arm_cfg.get("group_size", 64)),
            scale_dtype=str(arm_cfg.get("scale_dtype", "float16")),
            quantize_recent_window=int(arm_cfg.get("quantize_recent_window", 0)),
            key_bits=(int(key_bits_raw) if key_bits_raw is not None else None),
            value_bits=(int(value_bits_raw) if value_bits_raw is not None else None),
            key_quant_axis=str(arm_cfg.get("key_quant_axis", "per_token")),
            value_quant_axis=str(arm_cfg.get("value_quant_axis", "per_token")),
            sink_tokens=int(arm_cfg.get("sink_tokens", 0)),
        )
        backend = QuantizedKVBackend(inner_backend, qcfg)
        return backend, backend.kv_cache
    if family == "6b_compressed":
        ccfg = CompressedKVConfig(
            compress_block_size=int(arm_cfg["compress_block_size"]),
            recent_window=int(arm_cfg.get("recent_window", 512)),
            sink_tokens=int(arm_cfg.get("sink_tokens", 4)),
        )
        backend = CompressedKVBackend(inner_backend, ccfg)
        return backend, backend.kv_cache
    if family == "6a_shared":
        scfg = SharedKVConfig(
            share_group_size=int(arm_cfg.get("share_group_size", 2)),
            warmup_independent_layers=int(arm_cfg.get("warmup_independent_layers", 0)),
            follower_to_donor=(
                {int(k): int(v) for k, v in arm_cfg["follower_to_donor"].items()}
                if arm_cfg.get("follower_to_donor")
                else None
            ),
            share_keys=bool(arm_cfg.get("share_keys", True)),
            share_values=bool(arm_cfg.get("share_values", True)),
        )
        backend = SharedKVBackend(inner_backend, layer_indices, scfg)
        return backend, backend.kv_cache
    raise ValueError(f"Unknown Phase 6 family: {family!r}")


def _evaluate_backend_on_docs(
    model: torch.nn.Module,
    tokenizer: Any,
    adapter: Any,
    backend: Any,
    kv_cache_tracker: Any | None,
    docs: list[dict[str, Any]],
    seq_len: int,
    device: torch.device,
    *,
    query_chunk_size: int = 256,
) -> dict[str, Any]:
    """Compute per-document NLL and exact KV cache byte accounting for a single backend."""
    adapter.set_attention_backend(backend)
    adapter.set_query_chunk_size(query_chunk_size)
    if kv_cache_tracker is not None:
        kv_cache_tracker.clear()

    reset_peak_memory_stats(device)
    synchronize(device)
    t0 = time.perf_counter()

    doc_nlls: dict[str, float] = {}
    doc_tokens: dict[str, int] = {}
    total_nll_sum = 0.0
    total_tok = 0
    last_kv_summary: dict[str, Any] | None = None

    for doc in docs:
        ids = tokenizer.encode(doc["text"], add_special_tokens=False)
        if len(ids) < seq_len:
            continue
        input_ids = torch.tensor([ids[:seq_len]], dtype=torch.long, device=device)
        if kv_cache_tracker is not None:
            kv_cache_tracker.clear()
        nll, n_tok = compute_document_nll(model, input_ids)
        doc_nlls[doc["doc_id"]] = float(nll)
        doc_tokens[doc["doc_id"]] = int(n_tok)
        total_nll_sum += float(nll) * int(n_tok)
        total_tok += int(n_tok)
        if kv_cache_tracker is not None:
            last_kv_summary = kv_cache_tracker.summary()

    synchronize(device)
    elapsed_s = time.perf_counter() - t0
    mean_nll = (total_nll_sum / total_tok) if total_tok > 0 else float("nan")
    return {
        "seq_len": seq_len,
        "num_docs": len(doc_nlls),
        "total_tokens": total_tok,
        "nll": mean_nll,
        "ppl": math.exp(mean_nll) if math.isfinite(mean_nll) else float("nan"),
        "doc_nlls": doc_nlls,
        "doc_tokens": doc_tokens,
        "elapsed_s": elapsed_s,
        "peak_vram_alloc_bytes": max_memory_allocated(device),
        "peak_vram_reserved_bytes": max_memory_reserved(device),
        "kv_summary": last_kv_summary,
    }


def _select_eligible_docs(
    docs: list[dict[str, Any]],
    tokenizer: Any,
    seq_len: int,
    max_docs: int | None,
) -> list[dict[str, Any]]:
    eligible: list[dict[str, Any]] = []
    for doc in docs:
        ids = tokenizer.encode(doc["text"], add_special_tokens=False)
        if len(ids) >= seq_len:
            eligible.append(doc)
            if max_docs is not None and len(eligible) >= max_docs:
                break
    return eligible


def _evaluate_gate6(
    arm_results: dict[str, Any],
    criteria: dict[str, Any],
    eval_lengths: list[int],
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    max_dd = float(criteria.get("max_delta_nll_vs_dense", 0.03))
    max_dp5 = float(criteria.get("max_delta_nll_vs_phase5", 0.03))
    max_ret_drop = float(criteria.get("max_retrieval_drop_pp", 2.0)) / 100.0
    min_comp = float(criteria.get("min_kv_compression_ratio", 1.05))

    for n in eval_lengths:
        key = str(n)
        if key not in arm_results["lengths"]:
            reasons.append(f"missing_length_{n}")
            continue
        row = arm_results["lengths"][key]
        if row["delta_nll_vs_dense"] > max_dd:
            reasons.append(f"N={n}: delta_dense={row['delta_nll_vs_dense']:+.4f} > {max_dd}")
        if row["delta_nll_vs_phase5"] is not None and row["delta_nll_vs_phase5"] > max_dp5:
            reasons.append(f"N={n}: delta_p5={row['delta_nll_vs_phase5']:+.4f} > {max_dp5}")
        kv = row.get("kv_summary") or {}
        comp = kv.get("compression_ratio")
        if comp is None or comp < min_comp:
            reasons.append(f"N={n}: compression_ratio={comp} < {min_comp}")
        ret = row.get("retrieval")
        if ret is not None and ret.get("delta_em_vs_dense") is not None:
            if ret["delta_em_vs_dense"] < -max_ret_drop:
                reasons.append(
                    f"N={n}: delta_em_vs_dense={ret['delta_em_vs_dense']:+.4f} < {-max_ret_drop:+.4f}"
                )
    return (len(reasons) == 0), reasons


def _assemble_phase6_summary(
    *,
    base_mode: str,
    checkpoint: Path | None,
    split: str,
    seed: int,
    dataset_sha: str | None,
    model_sha: str | None,
    environment: dict[str, Any],
    eval_lengths: list[int],
    criteria: dict[str, Any],
    dense_by_len: dict[int, dict[str, Any]],
    p5_by_len: dict[int, dict[str, Any]],
    arm_reports: dict[str, Any],
    arms_requested: list[str],
) -> dict[str, Any]:
    """Build the JSON-serializable Phase 6 result payload from current progress."""
    return {
        "phase": 6,
        "base_mode": base_mode,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "split": split,
        "seed": seed,
        "dataset_sha": dataset_sha,
        "model_sha": model_sha,
        "environment": environment,
        "eval_lengths": eval_lengths,
        "gate6_criteria": criteria,
        "arms_requested": list(arms_requested),
        "baselines": {
            "dense": {
                str(k): {kk: vv for kk, vv in v.items() if kk not in ("doc_nlls", "doc_tokens")}
                for k, v in dense_by_len.items()
            },
            "phase5": {
                str(k): {kk: vv for kk, vv in v.items() if kk not in ("doc_nlls", "doc_tokens")}
                for k, v in p5_by_len.items()
            },
        },
        "arms": arm_reports,
        "passing_arms": [k for k, v in arm_reports.items() if v["gate6_passed"]],
    }


def run_phase6_eval(
    *,
    config_path: Path,
    checkpoint: Path | None,
    run_dir: Path,
    arms: list[str] | None = None,
    lengths: list[int] | None = None,
    host: str | None = None,
    model_root: Path | None = None,
    split: str = "dev",
    seed: int = 42,
    skip_retrieval: bool = False,
    base_mode: str = "phase5",
) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    set_seed(seed)
    device = get_device()
    dtype = torch.bfloat16 if device.type in ("cuda", "xpu") else torch.float32
    env_info = get_environment_info(device)

    model_repo = str(cfg["model"]["repo"])
    model_rev = str(cfg["model"]["revision"])
    qc = int(cfg["eval"].get("query_chunk_size", 256))
    bb = load_host_backbone(
        host_key=host,
        model_repo=model_repo,
        model_rev=model_rev,
        model_root=model_root,
        device=device,
        dtype=dtype,
        query_chunk_size=qc,
    )
    model, tokenizer, adapter = bb.model, bb.tokenizer, bb.adapter
    model.eval()
    adapter.install(model)

    eval_dir = Path(cfg["corpus"]["eval_dir"])
    docs = load_corpus_split(eval_dir, split)
    eval_manifest = eval_dir / "manifest.yaml"
    dataset_sha = (
        yaml.safe_load(eval_manifest.read_text(encoding="utf-8")).get("dataset_sha")
        if eval_manifest.is_file()
        else None
    )

    eval_lengths = [int(x) for x in (lengths or cfg["eval"]["lengths"])]
    max_docs_map = {int(k): int(v) for k, v in cfg["eval"].get("max_docs", {}).items()}
    ret_depths = [float(d) for d in cfg["eval"].get("retrieval_depths", [0.1, 0.3, 0.5, 0.7, 0.9])]
    ret_seeds = [int(s) for s in cfg["eval"].get("retrieval_seeds", [42, 43, 44])]
    n_boot = int(cfg["eval"].get("bootstrap_resamples", 1000))

    # Build Phase 5 baseline inner backend (if checkpoint supplied and base_mode == 'phase5').
    indexer_bank: IndexerBank | None = None
    phase5_backend: Phase5ReuseBackend | None = None
    if base_mode == "phase5":
        if checkpoint is None:
            raise ValueError("base_mode='phase5' requires --checkpoint")
        indexer_bank, _meta = IndexerBank.load_checkpoint(checkpoint, map_location=device)
        indexer_bank = indexer_bank.to(device=device, dtype=torch.float32)
        indexer_bank.eval()
        p5_cfg_raw = cfg["baseline_phase5"]
        p5_cfg = Phase5Config(
            group_size=int(p5_cfg_raw["group_size"]),
            candidate_budget=int(p5_cfg_raw["candidate_budget"]),
            token_budget=int(p5_cfg_raw["token_budget"]),
            mandatory_sink_blocks=int(p5_cfg_raw.get("mandatory_sink_blocks", 1)),
            default_follower_mode=str(p5_cfg_raw.get("default_follower_mode", "reindex")),
            layer_mode_overrides={
                int(k): str(v) for k, v in (p5_cfg_raw.get("layer_mode_overrides") or {}).items()
            },
        )
        phase5_backend = Phase5ReuseBackend(indexer_bank, p5_cfg)
        layer_indices = list(indexer_bank.layer_indices)
    else:
        layer_indices = list(range(int(model.config.num_hidden_layers)))

    all_arms: dict[str, dict[str, Any]] = cfg["arms"]
    selected_arms = arms or list(all_arms.keys())
    for a in selected_arms:
        if a not in all_arms:
            raise ValueError(f"Unknown arm {a!r}; available: {sorted(all_arms)}")

    run_dir.mkdir(parents=True, exist_ok=True)
    dense_by_len: dict[int, dict[str, Any]] = {}
    p5_by_len: dict[int, dict[str, Any]] = {}
    eligible_by_len: dict[int, list[dict[str, Any]]] = {}
    arm_reports: dict[str, Any] = {}
    criteria = cfg.get("gate6_criteria", {})

    results_path = run_dir / "phase6_results.json"

    def _flush_results() -> dict[str, Any]:
        """Persist current progress so a later arm failure never discards earlier results."""
        payload = _assemble_phase6_summary(
            base_mode=base_mode,
            checkpoint=checkpoint,
            split=split,
            seed=seed,
            dataset_sha=dataset_sha,
            model_sha=bb.model_sha,
            environment=env_info,
            eval_lengths=eval_lengths,
            criteria=criteria,
            dense_by_len=dense_by_len,
            p5_by_len=p5_by_len,
            arm_reports=arm_reports,
            arms_requested=selected_arms,
        )
        save_json(results_path, payload)
        return payload

    # Create the artifact immediately so even a baseline failure preserves run metadata.
    _flush_results()

    for seq_len in eval_lengths:
        elig = _select_eligible_docs(docs, tokenizer, seq_len, max_docs_map.get(seq_len))
        eligible_by_len[seq_len] = elig
        print(f"[Phase 6] Baseline Dense N={seq_len} ({len(elig)} docs)...", flush=True)
        d_res = _evaluate_backend_on_docs(
            model, tokenizer, adapter, dense_attention_reference, None, elig, seq_len, device, query_chunk_size=qc
        )
        if not skip_retrieval:
            adapter.set_attention_backend(dense_attention_reference)
            d_ret = evaluate_retrieval_length(
                model,
                tokenizer,
                docs,
                context_len=seq_len,
                depths=ret_depths,
                seeds=ret_seeds,
                max_new_tokens=16,
                device=device,
                batch_size=1,
            )
            d_res["retrieval"] = {"em": d_ret["retrieval_em"], "num_trials": d_ret["num_trials"]}
        dense_by_len[seq_len] = d_res
        empty_cache(device)

        if phase5_backend is not None:
            print(f"[Phase 6] Baseline Phase5 N={seq_len} ({len(elig)} docs)...", flush=True)
            p5_res = _evaluate_backend_on_docs(
                model, tokenizer, adapter, phase5_backend, None, elig, seq_len, device, query_chunk_size=qc
            )
            if not skip_retrieval:
                adapter.set_attention_backend(phase5_backend)
                p5_ret = evaluate_retrieval_length(
                    model,
                    tokenizer,
                    docs,
                    context_len=seq_len,
                    depths=ret_depths,
                    seeds=ret_seeds,
                    max_new_tokens=16,
                    device=device,
                    batch_size=1,
                )
                p5_res["retrieval"] = {"em": p5_ret["retrieval_em"], "num_trials": p5_ret["num_trials"]}
            p5_by_len[seq_len] = p5_res
            empty_cache(device)

    inner = phase5_backend if phase5_backend is not None else dense_attention_reference

    for arm_name in selected_arms:
        arm_cfg = all_arms[arm_name]
        arm_lengths_out: dict[str, Any] = {}
        for seq_len in eval_lengths:
            elig = eligible_by_len[seq_len]
            p6_backend, kv_tracker = _build_phase6_backend(arm_cfg, inner, layer_indices)
            print(f"[Phase 6] Arm={arm_name} N={seq_len} ({len(elig)} docs)...", flush=True)
            res = _evaluate_backend_on_docs(
                model, tokenizer, adapter, p6_backend, kv_tracker, elig, seq_len, device, query_chunk_size=qc
            )
            d_base = dense_by_len[seq_len]
            common_ids = sorted(set(res["doc_nlls"]) & set(d_base["doc_nlls"]))
            dd_mean, dd_lo, dd_hi = paired_bootstrap_ci(
                [res["doc_nlls"][i] for i in common_ids],
                [d_base["doc_nlls"][i] for i in common_ids],
                n_resamples=n_boot,
                seed=seed,
            )
            dd_ci = {"mean": dd_mean, "ci_low": dd_lo, "ci_high": dd_hi}
            delta_dense = res["nll"] - d_base["nll"]
            delta_p5 = None
            dp5_ci = None
            if seq_len in p5_by_len:
                p5_base = p5_by_len[seq_len]
                delta_p5 = res["nll"] - p5_base["nll"]
                common_p5 = sorted(set(res["doc_nlls"]) & set(p5_base["doc_nlls"]))
                p5_mean, p5_lo, p5_hi = paired_bootstrap_ci(
                    [res["doc_nlls"][i] for i in common_p5],
                    [p5_base["doc_nlls"][i] for i in common_p5],
                    n_resamples=n_boot,
                    seed=seed,
                )
                dp5_ci = {"mean": p5_mean, "ci_low": p5_lo, "ci_high": p5_hi}

            ret_out = None
            if not skip_retrieval:
                p6_backend_r, _ = _build_phase6_backend(arm_cfg, inner, layer_indices)
                adapter.set_attention_backend(p6_backend_r)
                r_eval = evaluate_retrieval_length(
                    model,
                    tokenizer,
                    docs,
                    context_len=seq_len,
                    depths=ret_depths,
                    seeds=ret_seeds,
                    max_new_tokens=16,
                    device=device,
                    batch_size=1,
                )
                d_em = d_base["retrieval"]["em"]
                p5_em = p5_by_len[seq_len]["retrieval"]["em"] if seq_len in p5_by_len else None
                ret_out = {
                    "em": r_eval["retrieval_em"],
                    "num_trials": r_eval["num_trials"],
                    "delta_em_vs_dense": r_eval["retrieval_em"] - d_em,
                    "delta_em_vs_phase5": (r_eval["retrieval_em"] - p5_em) if p5_em is not None else None,
                }

            arm_lengths_out[str(seq_len)] = {
                "nll": res["nll"],
                "ppl": res["ppl"],
                "num_docs": res["num_docs"],
                "total_tokens": res["total_tokens"],
                "delta_nll_vs_dense": delta_dense,
                "delta_nll_vs_dense_ci95": dd_ci,
                "delta_nll_vs_phase5": delta_p5,
                "delta_nll_vs_phase5_ci95": dp5_ci,
                "kv_summary": res["kv_summary"],
                "retrieval": ret_out,
                "peak_vram_alloc_bytes": res["peak_vram_alloc_bytes"],
                "peak_vram_reserved_bytes": res["peak_vram_reserved_bytes"],
                "elapsed_s": res["elapsed_s"],
            }
            empty_cache(device)

        arm_report = {
            "arm": arm_name,
            "config": arm_cfg,
            "lengths": arm_lengths_out,
        }
        passed, reasons = _evaluate_gate6(arm_report, criteria, eval_lengths)
        arm_report["gate6_passed"] = passed
        arm_report["gate6_failure_reasons"] = reasons
        arm_reports[arm_name] = arm_report
        print(
            f"[Phase 6] {arm_name} -> gate6_passed={passed}"
            + (f" reasons={reasons}" if reasons else ""),
            flush=True,
        )
        _flush_results()

    adapter.uninstall(model)
    summary = _flush_results()

    # Pick best passing arm (if any) for top-level manifest summary.
    passing = summary["passing_arms"]
    first_n = str(eval_lengths[0])
    rep_arm = arm_reports[passing[0]] if passing else arm_reports[selected_arms[0]]
    rep_len = rep_arm["lengths"][first_n]
    record = make_run_record(
        run_id=run_dir.name,
        phase=6,
        status="passed" if passing else "failed",
        seed=seed,
        environment=env_info,
        model_sha=bb.model_sha,
        dataset_sha=dataset_sha,
        config={
            "dtype": str(dtype),
            "sequence_length": max(eval_lengths),
            "kv_mode": ",".join(passing) if passing else "none_passed",
            "arms_evaluated": selected_arms,
        },
        metrics={
            "nll": rep_len["nll"],
            "ppl": rep_len["ppl"],
            "retrieval_em": (rep_len["retrieval"] or {}).get("em"),
            "peak_vram_bytes": rep_len["peak_vram_alloc_bytes"],
            "kv_bytes_per_token": (rep_len["kv_summary"] or {}).get("kv_bytes_per_token"),
        },
        failure_reason=None if passing else "; ".join(rep_arm["gate6_failure_reasons"]),
        artifact_paths=[str((run_dir / "phase6_results.json").as_posix())],
    )
    save_run_manifest(run_dir, record)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase6.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm", action="append", default=None)
    parser.add_argument("--length", type=int, action="append", default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--model-root", type=Path, default=None)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-mode", choices=("phase5", "dense"), default="phase5")
    parser.add_argument("--skip-retrieval", action="store_true")
    args = parser.parse_args()
    run_phase6_eval(
        config_path=args.config,
        checkpoint=args.checkpoint,
        run_dir=args.run_dir,
        arms=args.arm,
        lengths=args.length,
        host=args.host,
        model_root=args.model_root,
        split=args.split,
        seed=args.seed,
        skip_retrieval=args.skip_retrieval,
        base_mode=args.base_mode,
    )


if __name__ == "__main__":
    main()
