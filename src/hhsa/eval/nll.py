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
from hhsa.utils.batch_tuner import probe_optimal_batch_size
from hhsa.utils.device import empty_cache, get_device, parse_batch_size_arg, set_seed, synchronize
from hhsa.utils.run_log import save_json


def prepare_nll_batch(
    token_seqs: list[list[int]],
    device: torch.device,
    *,
    pad_token_id: int = 0,
) -> tuple[torch.LongTensor, torch.LongTensor | None]:
    """Pack token ID lists into `[B, T_max]` tensor (+ right-pad `attention_mask` if lengths differ)."""
    if not token_seqs:
        raise ValueError("token_seqs must be non-empty")
    lengths = [len(s) for s in token_seqs]
    max_len = max(lengths)
    if all(ln == max_len for ln in lengths):
        return torch.tensor(token_seqs, dtype=torch.long, device=device), None
    b = len(token_seqs)
    input_ids = torch.full((b, max_len), int(pad_token_id), dtype=torch.long, device=device)
    attn_mask = torch.zeros((b, max_len), dtype=torch.long, device=device)
    for bi, seq in enumerate(token_seqs):
        ln = len(seq)
        input_ids[bi, :ln] = torch.tensor(seq, dtype=torch.long, device=device)
        attn_mask[bi, :ln] = 1
    return input_ids, attn_mask


@torch.no_grad()
def compute_batch_nll(
    model: torch.nn.Module,
    input_ids: torch.LongTensor,
    *,
    attention_mask: torch.LongTensor | None = None,
    lm_head_chunk_size: int = 512,
) -> list[tuple[float, int]]:
    """Compute exact per-document next-token NLL across `[B, T]` without full `[B, T, V]` logits."""
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids [B, T], got {tuple(input_ids.shape)}")
    b, seq_len = input_ids.shape
    if seq_len < 2:
        raise ValueError("Sequence length must be >= 2 for next-token NLL")
    if b == 1 and attention_mask is None:
        nll, n_tok = compute_document_nll(model, input_ids, lm_head_chunk_size=lm_head_chunk_size)
        return [(nll, n_tok)]

    backbone = model.model if hasattr(model, "model") else model
    outputs = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = outputs.last_hidden_state[:, :-1, :]
    targets = input_ids[:, 1:]

    if attention_mask is not None:
        tok_valid = attention_mask[:, :-1].bool() & attention_mask[:, 1:].bool()
        tok_counts = tok_valid.sum(dim=-1).tolist()
    else:
        tok_valid = None
        tok_counts = [seq_len - 1] * b

    num_tokens = seq_len - 1
    tok_chunk = max(32, int(lm_head_chunk_size) // max(1, b))
    loss_sums = torch.zeros(b, dtype=torch.float64, device=hidden.device)
    for start in range(0, num_tokens, tok_chunk):
        end = min(start + tok_chunk, num_tokens)
        logits_chunk = model.lm_head(hidden[:, start:end, :]).float()
        ce = F.cross_entropy(
            logits_chunk.reshape(-1, logits_chunk.shape[-1]),
            targets[:, start:end].reshape(-1),
            reduction="none",
        ).view(b, end - start)
        if tok_valid is not None:
            ce = ce.masked_fill(~tok_valid[:, start:end], 0.0)
        loss_sums += ce.to(torch.float64).sum(dim=-1)

    loss_cpu = loss_sums.detach().cpu().tolist()
    return [
        (float(loss_cpu[i] / max(1, int(tok_counts[i]))), int(tok_counts[i]))
        for i in range(b)
    ]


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
    batch_size: int | str = "auto",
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

    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    sample_ids = tokenizer.encode(eligible[0]["text"], add_special_tokens=False)[:seq_len]

    def _probe_nll(cand_b: int, _qc: int) -> None:
        ids_t, mask_t = prepare_nll_batch([sample_ids] * cand_b, device, pad_token_id=pad_id)
        _ = compute_batch_nll(
            model, ids_t, attention_mask=mask_t, lm_head_chunk_size=lm_head_chunk_size
        )

    probe = probe_optimal_batch_size(
        device=device,
        mode="nll_phase0",
        seq_len=seq_len,
        probe_fn=_probe_nll,
        requested_batch_size=batch_size,
        max_items=len(eligible),
        profile_key=f"p0_{type(model).__name__}",
    )
    eff_b = max(1, probe.batch_size)

    doc_nlls: list[float] = []
    doc_results: list[dict[str, Any]] = []
    domain_nlls: dict[str, list[float]] = {}
    total_loss_sum = 0.0
    total_tokens = 0

    try:
        for b_start in range(0, len(eligible), eff_b):
            b_docs = eligible[b_start : b_start + eff_b]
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
            for doc, (nll, n_tok) in zip(b_docs, batch_res):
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
            processed = b_start + len(b_docs)
            if processed % 25 < eff_b or processed == len(eligible):
                print(
                    f"[NLL N={seq_len} B={eff_b}] {processed}/{len(eligible)} docs "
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
    config_path: Path,
    corpus_dir: Path,
    out_dir: Path,
    prefer_device: str | None = None,
    batch_size: int | str = "auto",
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
            batch_size=batch_size,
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
    parser.add_argument("--batch-size", type=str, default="auto")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    run_phase0_nll(
        args.config, args.corpus_dir, args.out_dir, args.device, parse_batch_size_arg(args.batch_size)
    )


if __name__ == "__main__":
    main()
