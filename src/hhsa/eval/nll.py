"""Chunked-LM-head NLL evaluation and paired bootstrap confidence intervals."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.utils.device import empty_cache, get_device, set_seed, synchronize
from hhsa.utils.run_log import save_json


@torch.no_grad()
def compute_document_nll(
    model: torch.nn.Module,
    input_ids: torch.LongTensor,
    *,
    lm_head_chunk_size: int = 512,
) -> tuple[float, int]:
    """Compute exact token-level NLL without materializing full [1, N, V] FP32 logits."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"Expected [1, T] input_ids, got {tuple(input_ids.shape)}")
    seq_len = input_ids.shape[1]
    if seq_len < 2:
        raise ValueError("Sequence length must be >= 2 for next-token NLL")

    backbone = model.model if hasattr(model, "model") else model
    outputs = backbone(input_ids=input_ids, use_cache=False)
    hidden = outputs.last_hidden_state[:, :-1, :]  # [1, T-1, H]
    targets = input_ids[:, 1:]  # [1, T-1]

    num_tokens = seq_len - 1
    loss_sum = 0.0
    for start in range(0, num_tokens, lm_head_chunk_size):
        end = min(start + lm_head_chunk_size, num_tokens)
        logits_chunk = model.lm_head(hidden[:, start:end, :]).float()
        loss_chunk = F.cross_entropy(
            logits_chunk.reshape(-1, logits_chunk.shape[-1]),
            targets[:, start:end].reshape(-1),
            reduction="sum",
        )
        loss_sum += float(loss_chunk.item())

    return loss_sum / num_tokens, num_tokens


def paired_bootstrap_ci(
    values_a: list[float] | np.ndarray,
    values_b: list[float] | np.ndarray | None = None,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute mean and 95% percentile bootstrap CI for values_a or (values_a - values_b)."""
    arr_a = np.asarray(values_a, dtype=np.float64)
    if arr_a.size == 0:
        raise ValueError("Cannot compute bootstrap CI of empty sequence")
    if values_b is not None:
        arr_b = np.asarray(values_b, dtype=np.float64)
        if arr_a.shape != arr_b.shape:
            raise ValueError(f"Shape mismatch for paired bootstrap: {arr_a.shape} vs {arr_b.shape}")
        target = arr_a - arr_b
    else:
        target = arr_a

    rng = np.random.default_rng(seed)
    n = target.shape[0]
    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_means = target[indices].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return float(target.mean()), float(ci_low), float(ci_high)


def _evaluate_length(
    model: torch.nn.Module,
    tokenizer: Any,
    docs: list[dict[str, Any]],
    seq_len: int,
    device: torch.device,
    *,
    lm_head_chunk_size: int,
    n_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    eligible = [d for d in docs if int(d["token_count"]) >= seq_len]
    if not eligible:
        return {
            "seq_len": seq_len,
            "num_docs": 0,
            "token_weighted_nll": None,
            "ppl": None,
            "doc_mean_nll": None,
            "ci_95": None,
            "by_domain": {},
            "status": "no_eligible_docs",
        }

    doc_nlls: list[float] = []
    doc_results: list[dict[str, Any]] = []
    domain_nlls: dict[str, list[float]] = {}
    total_loss_sum = 0.0
    total_tokens = 0

    try:
        for idx, doc in enumerate(eligible):
            ids = tokenizer.encode(doc["text"], add_special_tokens=False)[:seq_len]
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            nll, n_tok = compute_document_nll(
                model, input_ids, lm_head_chunk_size=lm_head_chunk_size
            )
            doc_nlls.append(nll)
            domain_nlls.setdefault(doc["domain"], []).append(nll)
            doc_results.append(
                {
                    "doc_id": doc["doc_id"],
                    "domain": doc["domain"],
                    "nll": nll,
                    "eval_tokens": n_tok,
                }
            )
            total_loss_sum += nll * n_tok
            total_tokens += n_tok
            if (idx + 1) % 25 == 0 or (idx + 1) == len(eligible):
                print(
                    f"[NLL N={seq_len}] {idx + 1}/{len(eligible)} docs "
                    f"(running nll={total_loss_sum / total_tokens:.4f})",
                    flush=True,
                )
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            empty_cache(device)
            return {
                "seq_len": seq_len,
                "num_docs": len(doc_nlls),
                "total_eligible_docs": len(eligible),
                "token_weighted_nll": None,
                "ppl": None,
                "status": "oom",
                "error": str(exc),
            }
        raise

    synchronize(device)
    tw_nll = total_loss_sum / total_tokens
    mean_nll, ci_low, ci_high = paired_bootstrap_ci(
        doc_nlls, n_resamples=n_resamples, seed=bootstrap_seed
    )
    by_domain: dict[str, Any] = {}
    for dom, vals in sorted(domain_nlls.items()):
        d_mean, d_low, d_high = paired_bootstrap_ci(
            vals, n_resamples=n_resamples, seed=bootstrap_seed
        )
        by_domain[dom] = {
            "num_docs": len(vals),
            "nll_mean": d_mean,
            "ppl": math.exp(d_mean),
            "ci_95": [d_low, d_high],
        }

    return {
        "seq_len": seq_len,
        "num_docs": len(eligible),
        "total_eval_tokens": total_tokens,
        "token_weighted_nll": tw_nll,
        "ppl": math.exp(tw_nll),
        "doc_mean_nll": mean_nll,
        "ci_95": [ci_low, ci_high],
        "by_domain": by_domain,
        "per_doc": doc_results,
        "status": "ok",
    }


def run_phase0_nll(
    config_path: Path, corpus_dir: Path, out_dir: Path, prefer_device: str | None = None
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg["seeds"][0]))
    device = get_device(prefer_device)
    model_repo = cfg["model"]["repo_id"]
    model_rev = cfg["model"]["revision"]
    nll_cfg = cfg["eval"]["nll"]
    chunk_size = int(nll_cfg["lm_head_chunk_size"])
    n_resamples = int(nll_cfg["bootstrap_resamples"])
    boot_seed = int(nll_cfg["bootstrap_seed"])

    tokenizer = AutoTokenizer.from_pretrained(model_repo, revision=model_rev)
    dtype = torch.bfloat16 if device.type in ("xpu", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_repo,
        revision=model_rev,
        dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    dev_docs = load_corpus_split(corpus_dir, "dev")
    by_length: dict[str, Any] = {}
    for seq_len in (2048, 4096, 8192):
        by_length[str(seq_len)] = _evaluate_length(
            model,
            tokenizer,
            dev_docs,
            seq_len,
            device,
            lm_head_chunk_size=chunk_size,
            n_resamples=n_resamples,
            bootstrap_seed=boot_seed,
        )

    # Verify unmodified eager vs Qwen3Adapter NLL on first N=adapter_check_docs docs at N=2048
    check_n = int(nll_cfg["adapter_check_docs"])
    check_docs = dev_docs[:check_n]
    model.set_attn_implementation("eager")
    eager_nlls: list[float] = []
    for doc in check_docs:
        ids = tokenizer.encode(doc["text"], add_special_tokens=False)[:2048]
        t_ids = torch.tensor([ids], dtype=torch.long, device=device)
        nll, _ = compute_document_nll(model, t_ids, lm_head_chunk_size=chunk_size)
        eager_nlls.append(nll)

    adapter = Qwen3Adapter(query_chunk_size=256)
    adapter.install(model)
    adapter_nlls: list[float] = []
    for doc in check_docs:
        ids = tokenizer.encode(doc["text"], add_special_tokens=False)[:2048]
        t_ids = torch.tensor([ids], dtype=torch.long, device=device)
        nll, _ = compute_document_nll(model, t_ids, lm_head_chunk_size=chunk_size)
        adapter_nlls.append(nll)
    adapter.uninstall(model)

    deltas = [abs(a - e) for a, e in zip(adapter_nlls, eager_nlls)]
    max_delta = max(deltas) if deltas else 0.0
    adapter_check = {
        "num_docs": len(check_docs),
        "doc_ids": [d["doc_id"] for d in check_docs],
        "eager_nlls": eager_nlls,
        "adapter_nlls": adapter_nlls,
        "max_abs_delta_nll": max_delta,
        "threshold": float(nll_cfg["adapter_check_max_delta_nll"]),
        "passed": max_delta <= float(nll_cfg["adapter_check_max_delta_nll"]),
    }
    print(f"[NLL Adapter Check] max |ΔNLL| = {max_delta:.6e} (passed={adapter_check['passed']})")

    result = {
        "model_repo": model_repo,
        "model_revision": model_rev,
        "dtype": str(dtype),
        "device": str(device),
        "split": "dev",
        "by_length": by_length,
        "adapter_check": adapter_check,
    }
    save_json(out_dir / "nll_results.json", result)
    del model
    import gc

    gc.collect()
    empty_cache(device)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 0 baseline NLL evaluation.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase0.yaml"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/eval_corpus_v1"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase0_baseline_qwen3_0.6b"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    run_phase0_nll(args.config, args.corpus_dir, args.out_dir, args.device)


if __name__ == "__main__":
    main()
