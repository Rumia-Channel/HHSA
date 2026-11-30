"""Recall-grid evaluation harness: measures structured-retrieval quality of sparse backends.

Integrates hhsa.recall_grid with the hybrid_quality backend ladder. For each generated item
the model answers greedily under native eager (dense baseline) and each sparse arm; answers
are graded with the exact-match grader and misses are classified.

Evidence-block recall is captured during the same forward passes as generation (no extra
prefills): Oracle backends are observed per query row, restricted to rows at/after the
question region (standalone-doc token count cutoff); learned backends expose the final decode
step's selection through last_selected_positions (requires BOTH return_selected_positions
and record_last_scores, since position recording is gated on the latter).

Known coordinate caveat: evidence blocks are derived from the standalone document tokenization,
while prompts concatenate doc + "\\n\\n" + question; BPE merges across the junction can shift
positions near the document end by a few tokens. Blocks are r-sized windows, so boundary
blocks can be misaligned slightly. Reported in output as positional_caveat.

GPU required for model evaluation; aggregation/observer logic is CPU-testable without torch.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from hhsa.core.indexer import IndexerBank  # noqa: F401  (used transitively by _build_backends)
from hhsa.eval.hybrid_quality import _build_backends
from hhsa.eval.phase7_portability import HOSTS
from hhsa.recall_grid.eval_logic import (
    POSITIONAL_CAVEAT,
    SelectionObserver,
    _build_docs_lookup,
    _evidence_for_item,
    _evidence_recall_from_captures,
    _pair_counts,
    aggregate_rows,
)
from hhsa.recall_grid.io import read_dataset
from hhsa.recall_grid.scoring import analysis, score
from hhsa.recall_grid.tokenize import HFTokenizerAdapter, span_blocks_with_overlap, validate_spans
from hhsa.utils.device import get_environment_info, set_seed
from hhsa.utils.run_log import make_run_record, save_json, save_run_manifest

SEED = 42
ORACLE_MODES = {"token-oracle", "block-oracle"}

def _prompt(doc: str, item: dict, lang: str) -> str:
    from hhsa.recall_grid.core import INSTR, QUESTION_PREFIX

    qline = QUESTION_PREFIX[lang] + item["q"]
    return doc + "\n\n" + qline + "\n\n" + INSTR[lang].format(item["fmt"])


def _greedy_answer(model, tokenizer, ids, cache_argument, max_new_tokens) -> tuple[str, str]:
    """Greedy generation with early stop once a complete ANSWER: line exists.

    Returns (text, finish) where finish is "eos", "len", or "answer". Early stop fires only on
    a newline after ANSWER:, never on answer length, so long list answers cannot be truncated.
    The greedy token prefix is identical to unbroken generation.
    """
    eos = model.generation_config.eos_token_id
    stop = {eos} if isinstance(eos, int) else set(eos or [])
    generated: list[int] = []
    result = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    for i in range(max_new_tokens):
        scores = result.logits[:, -1]
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("Non-finite retrieval logits")
        token = scores.argmax(dim=-1, keepdim=True)
        number = int(token.item())
        if number in stop:
            return tokenizer.decode(generated, skip_special_tokens=True), "eos"
        generated.append(number)
        tail = tokenizer.decode(generated[-12:], skip_special_tokens=True)
        if "ANSWER:" in tail and "\n" in tail.split("ANSWER:", 1)[1]:
            return tokenizer.decode(generated, skip_special_tokens=True), "answer"
        if i + 1 < max_new_tokens:
            cache = getattr(result, cache_argument)
            if cache is None:
                raise RuntimeError(f"Model did not return {cache_argument} for cached Decode")
            result = model(input_ids=token, use_cache=True, logits_to_keep=1, **{cache_argument: cache})
    return tokenizer.decode(generated, skip_special_tokens=True), "len"


@torch.inference_mode()
def _generate_arm(model, tokenizer, host, triples, args, device, backend=None, adapter=None, cutoffs=None) -> tuple[list[dict], dict]:
    """Greedy-generate answers for every (doc, item, prompt_ids) triple.

    With backend+adapter, per-item selection capture runs on the same forward passes:
    Oracle backends get a cutoff-restricted SelectionObserver; learned backends are read
    through last_selected_positions after generation (final decode step selection).
    Flag prerequisites (return_selected_positions + record_last_scores) are set by the caller.
    """
    rows = []
    captures = {}
    for doc, item, prompt_ids in triples:
        observer = None
        if backend is not None and adapter is not None:
            # All backends route through the shared sparse-core execution path, which passes the
            # FINAL attention selection mask to the observer (verified at run_sparse_core_chunk):
            # for hierarchical/reuse modes this is the post-reindex/reuse selection, not the pool.
            observer = SelectionObserver(cutoffs[(doc["hid"], item["id"])])
            adapter.set_observer(observer)
            if hasattr(backend, "last_selected_positions"):
                backend.last_selected_positions = {}
        text, finish = _greedy_answer(model, tokenizer, prompt_ids, host.cache_argument, args.max_new_tokens)
        capture = {"observer": observer, "last_selected": {}}
        if backend is not None and hasattr(backend, "last_selected_positions"):
            capture["last_selected"] = {
                int(k): v.clone() for k, v in (backend.last_selected_positions or {}).items()
            }
            backend.last_selected_positions = {}
        if adapter is not None:
            adapter.set_observer(None)
        captures[(doc["hid"], item["id"])] = capture
        ok, partial, ans, tagged = score(item, text)
        rows.append(
            {
                "L": doc["L"],
                "hid": doc["hid"],
                "id": item["id"],
                "type": item["type"],
                "bin": item["bin"],
                "case": item["case"],
                "ok": ok,
                "partial": round(partial, 3),
                "want": item["want"],
                "got": ans[:200],
                "tagged": tagged,
                "finish": finish,
                "out": text[-800:],
            }
        )
    return rows, captures


def _run(args, host, device, meta, documents, metrics) -> None:
    model_dir = args.model_root / host.repo / host.revision
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    factory = AutoModelForCausalLM if host.remote_code else AutoModelForImageTextToText
    model = (
        factory.from_pretrained(
            model_dir,
            local_files_only=True,
            trust_remote_code=host.remote_code,
            attn_implementation="eager",
            dtype=torch.bfloat16,
        )
        .eval()
        .to(device)
    )
    adapter = host.adapter()
    spec = adapter.get_model_spec(model)
    layers = adapter.full_attention_layers(model)
    backends, checkpoint = _build_backends(args, host, spec, layers, device)
    adapter.set_query_chunk_size(args.query_chunk)
    lang = meta.get("lang", "en")
    tok = HFTokenizerAdapter(tokenizer, desc=str(host.repo))

    report = {
        "dataset": {"seed": meta.get("seed"), "split": meta.get("split"), "lang": lang, "lengths": meta.get("lengths")},
        "checkpoint": checkpoint,
        "diagnostic_only": args.diagnostic_only,
        "baseline": "native eager",
        "full_attention_layers": list(layers),
        "positional_caveat": POSITIONAL_CAVEAT,
        "lengths": {},
    }

    for L in sorted({d["L"] for d in documents}):
        docs_L = [d for d in documents if d["L"] == L]
        docs_lookup = _build_docs_lookup(docs_L)
        triples: list[tuple] = []
        conv_map: dict[tuple, dict] = {}
        cutoffs: dict[tuple, int] = {}
        for doc in docs_L:
            for item in doc["items"]:
                conv = _evidence_for_item(tok, doc["doc"], item, args.block_size)
                prompt = _prompt(doc["doc"], item, lang)
                ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
                if ids.shape[1] > spec.max_position_embeddings:
                    continue
                key = (doc["hid"], item["id"])
                triples.append((doc, item, ids))
                conv_map[key] = conv
                cutoffs[key] = conv["n_tokens"]
        if args.max_items_per_length:
            triples = triples[: args.max_items_per_length]
            keep = {(d["hid"], it["id"]) for d, it, _ids in triples}
            conv_map = {k: v for k, v in conv_map.items() if k in keep}
            cutoffs = {k: v for k, v in cutoffs.items() if k in keep}
        if not triples:
            print(f"{args.host} L={L}: no items within the host context limit", flush=True)
            continue

        baseline_rows, _ = _generate_arm(model, tokenizer, host, triples, args, device)
        dense_aggr = aggregate_rows(baseline_rows)
        report["lengths"][str(L)] = {"items": len(triples), "dense": {"aggregate": dense_aggr}, "arms": {}}
        print(f"{args.host} L={L} dense: EM={dense_aggr['em']:.3f} ({dense_aggr['ok']}/{dense_aggr['n']})", flush=True)

        adapter.install(model)
        try:
            for mode, backend in backends.items():
                # position recording in all three learned backends is gated on record_last_scores;
                # both flags are required for last_selected_positions to be populated.
                if hasattr(backend, "return_selected_positions"):
                    backend.return_selected_positions = True
                if hasattr(backend, "record_last_scores"):
                    backend.record_last_scores = True
                adapter.set_attention_backend(backend)
                rows, captures = _generate_arm(
                    model, tokenizer, host, triples, args, device, backend=backend, adapter=adapter, cutoffs=cutoffs
                )
                aggr = aggregate_rows(rows)
                pair = _pair_counts(baseline_rows, rows)
                recall = _evidence_recall_from_captures(captures, conv_map, args.block_size)
                miss = analysis(rows, docs_lookup)
                report["lengths"][str(L)]["arms"][mode] = {
                    "aggregate": aggr,
                    "pairing": pair,
                    "miss_analysis": {"classes": miss["classes"], "by_type": miss["by_type"]},
                    "evidence_recall": recall,
                }
                print(
                    f"{args.host} L={L} {mode}: EM={aggr['em']:.3f}; ΔEM={pair['delta_em_pp']:+.2f}pp ({pair['status']})",
                    flush=True,
                )
        finally:
            adapter.uninstall(model)
        save_json(args.run_dir / "recall_quality.json", report)
        metrics["completed_lengths"] = sorted({int(x) for x in report["lengths"]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=HOSTS)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="recall-grid dataset (jsonl or jsonl.gz)")
    parser.add_argument(
        "--mode",
        choices=("token-oracle", "block-oracle", "indexer", "hierarchical", "fixed-reuse", "adaptive-reuse"),
        action="append",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--diagnostic-only", action="store_true")
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--candidate-budget", type=int, default=2048)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--sink-blocks", type=int, default=1)
    parser.add_argument("--adaptive-threshold", type=float, default=0.08)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-items-per-length", type=int, default=None)
    parser.add_argument("--query-chunk", type=int, default=256)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device", choices=("cuda", "xpu", "cpu"), default="cuda")
    args = parser.parse_args()
    args.mode = list(dict.fromkeys(args.mode or ["block-oracle"]))
    if min(args.budget, args.block_size, args.query_chunk, args.max_new_tokens) < 1:
        parser.error("budgets and chunk sizes must be positive")
    learned = any(m not in ORACLE_MODES for m in args.mode)
    if learned != (args.checkpoint is not None):
        parser.error("learned modes require --checkpoint; Oracle-only runs do not use it")
    if args.device != "cpu" and not getattr(torch, args.device).is_available():
        parser.error(f"{args.device} is unavailable")
    host = HOSTS[args.host]
    device = torch.device(args.device)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    set_seed(SEED)
    status, failure, metrics = "failed", None, {"completed_lengths": []}
    try:
        meta, documents = read_dataset(args.data)
        _run(args, host, device, meta, documents, metrics)
        status = "passed"
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        save_run_manifest(
            args.run_dir,
            make_run_record(
                run_id=args.run_dir.name,
                phase=7,
                status=status,
                seed=SEED,
                environment=get_environment_info(device),
                model_sha=host.revision,
                tokenizer_sha=host.revision,
                config=config,
                metrics=metrics,
                failure_reason=failure,
                artifact_paths=[str(args.run_dir / "manifest.yaml")]
                + ([str(args.run_dir / "recall_quality.json")] if (args.run_dir / "recall_quality.json").is_file() else []),
                command=shlex.join([sys.executable, "-m", "hhsa.eval.hybrid_recall", *sys.argv[1:]]),
                notes="Passed means the evaluation executed, not that sparse quality passed any gate.",
            ),
        )


if __name__ == "__main__":
    main()
