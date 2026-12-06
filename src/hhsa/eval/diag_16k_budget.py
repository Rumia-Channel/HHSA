"""16K budget-vs-indexer diagnostic (`docs/long_context_indexer_training.md` §3.2).

Compares Dense, Token Oracle, Block Oracle (r=4), independent learned QSA (Phase 3), and
Phase 5 selective reuse across K in {256, 512, 1024, 2048} at N=16384 on identical dev
documents and Passkey trials to separate token-budget scarcity from Indexer selection error.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch

from hhsa.core.indexer import IndexerBank
from hhsa.core.oracle import OracleAttentionBackend, OracleConfig
from hhsa.core.phase5_reuse import Phase5Config, Phase5ReuseBackend
from hhsa.core.sparse_attention import IndexedSparseAttentionBackend
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.eval.nll import compute_document_nll, paired_bootstrap_ci
from hhsa.eval.retrieval import evaluate_retrieval_length
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.training.host_loading import load_host_backbone
from hhsa.utils.device import empty_cache, get_device, get_environment_info, set_seed
from hhsa.utils.run_log import save_json


def _eval_backend(
    model: torch.nn.Module,
    tokenizer: Any,
    adapter: Any,
    backend: Any,
    docs: list[dict[str, Any]],
    all_dev_docs: list[dict[str, Any]],
    *,
    seq_len: int,
    depths: list[float],
    seeds: list[int],
    device: torch.device,
    query_chunk: int,
) -> dict[str, Any]:
    adapter.set_attention_backend(backend)
    adapter.set_query_chunk_size(query_chunk)
    doc_nlls: dict[str, float] = {}
    tot_nll, tot_tok = 0.0, 0
    for d in docs:
        ids = tokenizer.encode(d["text"], add_special_tokens=False)
        if len(ids) < seq_len:
            continue
        inp = torch.tensor([ids[:seq_len]], dtype=torch.long, device=device)
        nll, ntok = compute_document_nll(model, inp)
        doc_nlls[d["doc_id"]] = float(nll)
        tot_nll += float(nll) * int(ntok)
        tot_tok += int(ntok)
    mean_nll = tot_nll / tot_tok if tot_tok > 0 else float("nan")
    ret = evaluate_retrieval_length(
        model,
        tokenizer,
        all_dev_docs,
        context_len=seq_len,
        depths=depths,
        seeds=seeds,
        max_new_tokens=16,
        device=device,
        batch_size=1,
    )
    empty_cache(device)
    return {
        "num_docs": len(doc_nlls),
        "total_tokens": tot_tok,
        "nll": mean_nll,
        "ppl": math.exp(mean_nll) if math.isfinite(mean_nll) else float("nan"),
        "doc_nlls": doc_nlls,
        "retrieval_em": ret["retrieval_em"],
        "retrieval_by_depth": ret["by_depth"],
        "num_trials": ret["num_trials"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--p3-checkpoint", type=Path, required=True)
    parser.add_argument("--p4b-checkpoint", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval_corpus_v1"))
    parser.add_argument("--seq-len", type=int, default=16384)
    parser.add_argument("--max-docs", type=int, default=11)
    parser.add_argument("--budgets", type=str, default="256,512,1024,2048")
    parser.add_argument("--query-chunk", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    dtype = torch.bfloat16 if device.type in ("cuda", "xpu") else torch.float32
    bb = load_host_backbone(
        host_key=None,
        model_repo="Qwen/Qwen3-0.6B-Base",
        model_rev="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        model_root=args.model_root,
        device=device,
        dtype=dtype,
        query_chunk_size=args.query_chunk,
    )
    model, tokenizer, adapter = bb.model, bb.tokenizer, bb.adapter
    model.eval()
    adapter.install(model)

    all_dev = load_corpus_split(args.eval_dir, "dev")
    elig = []
    for d in all_dev:
        if len(tokenizer.encode(d["text"], add_special_tokens=False)) >= args.seq_len:
            elig.append(d)
            if len(elig) >= args.max_docs:
                break

    p3_bank, _ = IndexerBank.load_checkpoint(args.p3_checkpoint, map_location=device)
    p3_bank = p3_bank.to(device=device, dtype=torch.float32).eval()
    p4b_bank, _ = IndexerBank.load_checkpoint(args.p4b_checkpoint, map_location=device)
    p4b_bank = p4b_bank.to(device=device, dtype=torch.float32).eval()

    depths = [0.1, 0.3, 0.5, 0.7, 0.9]
    seeds = [42, 43, 44]
    budgets = [int(x) for x in args.budgets.split(",")]

    print(f"[16K Diag] Dense baseline ({len(elig)} docs, N={args.seq_len})...", flush=True)
    dense = _eval_backend(
        model, tokenizer, adapter, dense_attention_reference, elig, all_dev,
        seq_len=args.seq_len, depths=depths, seeds=seeds, device=device, query_chunk=args.query_chunk,
    )

    # Exact accepted Phase 5 Gate 5 selective reuse layers (runs/phase5_reuse/summary_3seeds.json)
    p5_overrides = {i: "reuse" for i in (1, 5, 7, 9, 10, 13, 14, 15, 17, 19, 21, 22, 23, 27)}
    results: dict[str, Any] = {}
    for k in budgets:
        c_bud = max(2048, 2 * k)
        arms = {
            "token_oracle": OracleAttentionBackend(OracleConfig(mode="token_oracle", token_budget=k, block_size=1)),
            "block_oracle_r4": OracleAttentionBackend(OracleConfig(mode="block_oracle_sum", token_budget=k, block_size=4)),
            "p3_qsa_r4": IndexedSparseAttentionBackend(p3_bank, token_budget=k),
            "p5_selective_reuse_g4": Phase5ReuseBackend(
                p4b_bank,
                Phase5Config(
                    group_size=4,
                    candidate_budget=c_bud,
                    token_budget=k,
                    mandatory_sink_blocks=1,
                    default_follower_mode="reindex",
                    layer_mode_overrides=p5_overrides,
                ),
            ),
        }
        k_out: dict[str, Any] = {}
        for name, backend in arms.items():
            print(f"[16K Diag] K={k} arm={name}...", flush=True)
            res = _eval_backend(
                model, tokenizer, adapter, backend, elig, all_dev,
                seq_len=args.seq_len, depths=depths, seeds=seeds, device=device, query_chunk=args.query_chunk,
            )
            common = sorted(set(res["doc_nlls"]) & set(dense["doc_nlls"]))
            m, lo, hi = paired_bootstrap_ci(
                [res["doc_nlls"][i] for i in common],
                [dense["doc_nlls"][i] for i in common],
                n_resamples=1000,
                seed=42,
            )
            k_out[name] = {
                "nll": res["nll"],
                "ppl": res["ppl"],
                "delta_nll_vs_dense": res["nll"] - dense["nll"],
                "delta_nll_ci95": [lo, hi],
                "retrieval_em": res["retrieval_em"],
                "retrieval_by_depth": res["retrieval_by_depth"],
                "candidate_budget": c_bud if name == "p5_selective_reuse_g4" else None,
            }
            print(
                f"  -> K={k} {name}: dNLL={res['nll']-dense['nll']:+.4f} RetEM={res['retrieval_em']:.4f}",
                flush=True,
            )
        results[str(k)] = k_out

    adapter.uninstall(model)
    report = {
        "seq_len": args.seq_len,
        "num_docs": dense["num_docs"],
        "environment": get_environment_info(device),
        "dense": {k: v for k, v in dense.items() if k != "doc_nlls"},
        "by_budget": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, report)


if __name__ == "__main__":
    main()
