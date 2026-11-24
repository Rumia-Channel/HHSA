"""Orchestrate Phase 0 baseline evaluations and write Section 15 run manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from hhsa.eval.benchmark import run_phase0_benchmark
from hhsa.eval.layer_stats import run_phase0_layer_stats
from hhsa.eval.nll import run_phase0_nll
from hhsa.eval.retrieval import run_phase0_retrieval
from hhsa.utils.device import get_device, get_environment_info
from hhsa.utils.run_log import make_run_record, save_run_manifest


def _load_or_run(path: Path, skip_existing: bool, fn: Any, *args: Any) -> dict[str, Any]:
    if skip_existing and path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return fn(*args)


def run_all_phase0(
    *,
    config_path: Path,
    corpus_dir: Path,
    out_dir: Path,
    prefer_device: str | None = None,
    skip_existing: bool = False,
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with (corpus_dir / "manifest.yaml").open("r", encoding="utf-8") as f:
        corpus_manifest = yaml.safe_load(f)

    device = get_device(prefer_device)
    env_info = get_environment_info(device)
    model_sha = cfg["model"]["revision"]
    dataset_sha = corpus_manifest["dataset_sha"]
    seed = int(cfg["seeds"][0])

    nll_res = _load_or_run(
        out_dir / "nll_results.json", skip_existing, run_phase0_nll, config_path, corpus_dir, out_dir, prefer_device
    )
    retrieval_res = _load_or_run(
        out_dir / "retrieval_results.json", skip_existing, run_phase0_retrieval, config_path, corpus_dir, out_dir, prefer_device
    )
    layer_res = _load_or_run(
        out_dir / "layer_stats.json", skip_existing, run_phase0_layer_stats, config_path, corpus_dir, out_dir, prefer_device
    )
    bench_res = _load_or_run(
        out_dir / "benchmark_results.json", skip_existing, run_phase0_benchmark, config_path, corpus_dir, out_dir, prefer_device
    )

    nll_2k = nll_res["by_length"]["2048"]
    ret_2k = retrieval_res["by_length"].get("2048", {})
    bench_2k = bench_res["by_length"].get("2048", {})

    # Primary N=2048 baseline manifest matching AGENTS.md Section 15 schema
    primary_record = make_run_record(
        run_id="phase0_baseline_qwen3_0.6b",
        phase=0,
        status="passed",
        seed=seed,
        environment=env_info,
        model_sha=model_sha,
        tokenizer_sha=model_sha,
        dataset_sha=dataset_sha,
        config={
            "dtype": "bf16" if device.type in ("xpu", "cuda") else "fp32",
            "sequence_length": 2048,
            "block_size": None,
            "token_budget": None,
            "candidate_budget": None,
            "group_size": None,
            "sparse_layers": [],
            "kv_mode": "independent",
            "train_tokens": 0,
        },
        metrics={
            "nll": nll_2k.get("token_weighted_nll"),
            "ppl": nll_2k.get("ppl"),
            "retrieval_em": ret_2k.get("retrieval_em"),
            "mass_recall": None,
            "candidate_recall": None,
            "prefill_ms": (bench_2k.get("prefill_ms") or {}).get("median") if isinstance(bench_2k.get("prefill_ms"), dict) else None,
            "decode_ms_per_token": (bench_2k.get("decode_ms_per_token") or {}).get("median") if isinstance(bench_2k.get("decode_ms_per_token"), dict) else None,
            "peak_vram_bytes": bench_2k.get("peak_allocated_vram_bytes"),
            "kv_bytes_per_token": bench_2k.get("kv_bytes_per_token_measured"),
        },
        artifact_paths=[
            str((out_dir / "nll_results.json").as_posix()),
            str((out_dir / "retrieval_results.json").as_posix()),
            str((out_dir / "layer_stats.json").as_posix()),
            str((out_dir / "benchmark_results.json").as_posix()),
            str((corpus_dir / "manifest.yaml").as_posix()),
        ],
        command="uv run python -m hhsa.eval.run_phase0",
        notes=(
            f"Adapter NLL check max |dNLL|={nll_res['adapter_check']['max_abs_delta_nll']:.3e}; "
            f"Observer collected on {layer_res['num_docs']} stratified dev docs at N=2048."
        ),
    )
    save_run_manifest(out_dir, primary_record, "manifest.yaml")

    # Per-length sub-manifests for N=4096, 8192, 16384, 32768
    for length in (4096, 8192, 16384, 32768):
        key = str(length)
        n_entry = nll_res["by_length"].get(key, {})
        r_entry = retrieval_res["by_length"].get(key, {})
        b_entry = bench_res["by_length"].get(key, {})

        b_status = b_entry.get("status")
        r_status = r_entry.get("status")
        n_status = n_entry.get("status")
        if b_status == "oom" or r_status == "oom" or n_status == "oom":
            sub_status = "failed"
            fail_reason = "XPU out of memory"
        elif b_status in ("skipped_tdr_guard", "skipped_vram_guard"):
            sub_status = "blocked"
            fail_reason = b_entry.get("reason")
        else:
            sub_status = "passed"
            fail_reason = None

        sub_record = make_run_record(
            run_id=f"phase0_baseline_qwen3_0.6b_n{length}",
            phase=0,
            parent_run="phase0_baseline_qwen3_0.6b",
            status=sub_status,
            seed=seed,
            environment=env_info,
            model_sha=model_sha,
            tokenizer_sha=model_sha,
            dataset_sha=dataset_sha,
            config={
                "dtype": "bf16" if device.type in ("xpu", "cuda") else "fp32",
                "sequence_length": length,
                "block_size": None,
                "token_budget": None,
                "candidate_budget": None,
                "group_size": None,
                "sparse_layers": [],
                "kv_mode": "independent",
                "train_tokens": 0,
            },
            metrics={
                "nll": n_entry.get("token_weighted_nll"),
                "ppl": n_entry.get("ppl"),
                "retrieval_em": r_entry.get("retrieval_em"),
                "mass_recall": None,
                "candidate_recall": None,
                "prefill_ms": (b_entry.get("prefill_ms") or {}).get("median") if isinstance(b_entry.get("prefill_ms"), dict) else None,
                "decode_ms_per_token": (b_entry.get("decode_ms_per_token") or {}).get("median") if isinstance(b_entry.get("decode_ms_per_token"), dict) else None,
                "peak_vram_bytes": b_entry.get("peak_allocated_vram_bytes"),
                "kv_bytes_per_token": b_entry.get("kv_bytes_per_token_measured"),
            },
            failure_reason=fail_reason,
            artifact_paths=[
                str((out_dir / "nll_results.json").as_posix()),
                str((out_dir / "retrieval_results.json").as_posix()),
                str((out_dir / "benchmark_results.json").as_posix()),
            ],
            command="uv run python -m hhsa.eval.run_phase0",
        )
        save_run_manifest(out_dir, sub_record, f"manifest_n{length}.yaml")

    return primary_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Phase 0 baseline suite.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase0.yaml"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/eval_corpus_v1"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase0_baseline_qwen3_0.6b"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    run_all_phase0(
        config_path=args.config,
        corpus_dir=args.corpus_dir,
        out_dir=args.out_dir,
        prefer_device=args.device,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
