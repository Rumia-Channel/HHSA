"""Recall-grid evaluation harness: measures structured-retrieval quality of sparse backends.

Integrates hhsa.recall_grid with the hybrid_quality backend ladder. For each generated item
the model answers greedily under native eager (dense baseline) and each sparse arm; answers
are graded with the exact-match grader. Evidence-block recall uses per-tokenizer conversion
of character evidence spans into r-sized blocks and the backends' captured selections
(observer sel_mask for Oracle, last_selected_positions for learned backends).

Answer generation accuracy (EM) and evidence recall are complementary: EM measures end-to-end
behavior, recall measures whether evidence blocks were attended at all. All measurements are
per host tokenizer; datasets are tokenizer-agnostic.

GPU required for model evaluation; dataset utilities and grader are CPU-tested separately.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from hhsa.core.indexer import IndexerBank
from hhsa.eval.hybrid_quality import _build_backends, _greedy
from hhsa.eval.phase7_portability import HOSTS
from hhsa.recall_grid.io import read_dataset
from hhsa.recall_grid.scoring import analysis, score
from hhsa.recall_grid.solver import solve  # noqa: F401  (kept for dataset sanity tooling)
from hhsa.recall_grid.tokenize import HFTokenizerAdapter, span_blocks_with_overlap, validate_spans
from hhsa.utils.device import get_environment_info, set_seed
from hhsa.utils.run_log import make_run_record, save_json, save_run_manifest

SEED = 42
ORACLES = {"token-oracle", "block-oracle"}


class SelectionObserver:
    """Captures per-layer selection masks for Oracle backends (which do not expose positions).

    Memory-bounded: keeps only boolean presence per key position per layer for query rows of
    interest. Positions come from key_positions; rows are query positions >= min_query_pos.
    """

    def __init__(self, key_len: int, min_query_pos: int = 0) -> None:
        self.key_len = key_len
        self.min_query_pos = min_query_pos
        self.hits: dict[int, set[int]] = defaultdict(set)

    def on_attention_chunk(self, layer_idx, q_pos, key_pos, probs, sel_mask) -> None:
        # probs [B,H,Tqc,Tk]; sel_mask [B,Tqc,Tk] bool-ish
        sel = sel_mask[0] if sel_mask.dim() == 3 else sel_mask
        qp = q_pos[0]
        kp = key_pos[0]
        for row in range(sel.shape[0]):
            if int(qp[row]) < self.min_query_pos:
                continue
            idxs = torch.nonzero(sel[row], as_tuple=False).flatten().tolist()
            for j in idxs:
                self.hits[int(layer_idx)].add(int(kp[j]))


def _evidence_for_item(tok, doc: str, item: dict, r: int) -> dict:
    """Per-tokenizer evidence/decoy block conversion for one item (r=4 fixed by default)."""
    validate_spans(item["evidence_spans"], doc)
    validate_spans(item["decoy_spans"], doc)
    offsets = tok.offsets(doc)
    conv = span_blocks_with_overlap(offsets, item["evidence_spans"], item["decoy_spans"], r)
    # Depth of the first evidence token in the final document (start positions define depth).
    first_tok = conv["evidence_blocks"][0] * r if conv["evidence_blocks"] else 0
    conv["depth_frac"] = first_tok / max(1, conv["n_tokens"])
    return conv


def _prompt(doc: str, item: dict, lang: str) -> str:
    from hhsa.recall_grid.core import INSTR, QUESTION_PREFIX

    qline = QUESTION_PREFIX[lang] + item["q"]
    return doc + "\n\n" + qline + "\n\n" + INSTR[lang].format(item["fmt"])


def aggregate_rows(rows: list[dict]) -> dict:
    """Length x depth-bin accuracy grid plus per-type breakdowns (reference-compatible)."""
    Ls = sorted({r["L"] for r in rows})
    types = sorted({r["type"] for r in rows})
    bins = sorted({r["bin"] for r in rows})

    def cell(pred):
        sel = [r for r in rows if pred(r)]
        return [sum(r["ok"] for r in sel), len(sel)]

    return {
        "lengths": Ls,
        "n": len(rows),
        "ok": sum(r["ok"] for r in rows),
        "em": sum(r["ok"] for r in rows) / max(1, len(rows)),
        "partial_mean": sum(r["partial"] for r in rows) / max(1, len(rows)),
        "grid": {str(b): {str(L): cell(lambda r, b=b, L=L: r["bin"] == b and r["L"] == L) for L in Ls} for b in bins},
        "types": {t: {str(L): cell(lambda r, t=t, L=L: r["type"] == t and r["L"] == L) for L in Ls} for t in types},
        "cases": {
            t: {
                c: cell(lambda r, t=t, c=c: r["type"] == t and r["case"] == c)
                for c in sorted({r["case"] for r in rows if r["type"] == t})
            }
            for t in types
        },
    }


def _pair_counts(dense_rows: list[dict], sparse_rows: list[dict]) -> dict:
    """Pair rows by (L, id): dense/sparse correctness cross-tab."""
    dense_by_key = {(r["L"], r["id"]): r for r in dense_rows}
    counts = dict(both_correct=0, dense_only=0, sparse_only=0, both_wrong=0)
    n_pairs = 0
    for sr in sparse_rows:
        dr = dense_by_key.get((sr["L"], sr["id"]))
        if dr is None:
            continue
        n_pairs += 1
        x, y = dr["ok"], sr["ok"]
        counts[
            "both_correct" if x and y else "dense_only" if x else "sparse_only" if y else "both_wrong"
        ] += 1
    dense_correct = counts["both_correct"] + counts["dense_only"]
    sparse_correct = counts["both_correct"] + counts["sparse_only"]
    return {
        **counts,
        "pairs": n_pairs,
        "dense_em": dense_correct / max(1, n_pairs),
        "sparse_em": sparse_correct / max(1, n_pairs),
        "delta_em_pp": 100 * (sparse_correct - dense_correct) / max(1, n_pairs),
        "dense_correct_retention": counts["both_correct"] / dense_correct if dense_correct else None,
        "status": "measured" if dense_correct else "unidentifiable_dense_zero",
    }


@torch.inference_mode()
def _generate_arm(model, tokenizer, host, docs_items, args, device) -> list[dict]:
    """Greedy-generate answers for every item; returns graded rows."""
    rows = []
    for doc, item, prompt_ids in docs_items:
        text = _greedy(model, tokenizer, prompt_ids, host.cache_argument, args.max_new_tokens)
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
                "finish": None,  # greedy loop has no explicit length termination flag; hit cap => not tagged
                "out": text[-800:],
            }
        )
    return rows


@torch.inference_mode()
def _evidence_recall_arm(model, tokenizer, host, backend, docs_conv, args, device, adapter) -> dict:
    """Per-layer evidence-block recall measured on prefill selections.

    For each document, run the prompt prefill once and capture which key positions each layer
    selected. Recall denominators use evidence blocks derived from the host tokenizer.
    NOTE: selections here are prefill selections across the whole prompt (diagnostic proxy);
    they are not the selection state at answer-generation steps.
    """
    per_layer: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    per_item_rows = []
    observer_needed = isinstance(backend.__class__.__name__, str) and "Oracle" in backend.__class__.__name__
    for doc, items, prompt_ids in docs_conv:
        key_len = int(prompt_ids.shape[1])
        observer = SelectionObserver(key_len, min_query_pos=max(0, key_len - 512)) if observer_needed else None
        adapter.set_observer(observer)
        if hasattr(backend, "last_selected_positions"):
            backend.last_selected_positions = {}
        model(input_ids=prompt_ids, use_cache=False, logits_to_keep=1)
        adapter.set_observer(None)

        selected_by_layer: dict[int, set[int]] = defaultdict(set)
        if observer is not None:
            for layer, hits in observer.hits.items():
                selected_by_layer[layer] |= hits
        lsp = getattr(backend, "last_selected_positions", None) or {}
        for layer, pos in lsp.items():
            selected_by_layer[int(layer)] |= set(pos.flatten().tolist())

        for item, conv in items:
            ev = set(conv["evidence_blocks"])
            decoy = set(conv["decoy_blocks"])
            overlap = set(conv["overlap_blocks"])
            for layer, sel in selected_by_layer.items():
                sel_blocks = {p // args.block_size for p in sel}
                hit = len(ev & sel_blocks)
                decoy_hit = len((decoy - overlap) & sel_blocks)
                stats = per_layer[layer]
                stats["n"] += 1
                stats["ev_hit"] += hit
                stats["ev_total"] += len(ev)
                stats["full"] += float(hit == len(ev) and len(ev) > 0)
                stats["decoy_hit"] += decoy_hit
                stats["decoy_total"] += len(decoy - overlap)
                stats["overlap_items"] += float(bool(overlap))
            per_item_rows.append(
                {
                    "hid": doc["hid"],
                    "id": item["id"],
                    "evidence_blocks": sorted(ev),
                    "decoy_blocks": sorted(decoy - overlap),
                    "overlap": sorted(overlap),
                    "n_tokens": conv["n_tokens"],
                }
            )
    layers_summary = {}
    for layer, st in sorted(per_layer.items()):
        n = max(1.0, st["n"])
        layers_summary[str(layer)] = {
            "evidence_recall": st["ev_hit"] / max(1.0, st["ev_total"]),
            "all_evidence_capture": st["full"] / n,
            "decoy_capture": st["decoy_hit"] / max(1.0, st["decoy_total"]) if st["decoy_total"] else None,
            "overlap_item_rate": st["overlap_items"] / n,
            "items": int(st["n"]),
        }
    return {"layers": layers_summary, "items": per_item_rows, "note": "prefill selections; not decode-time selection state"}


def _run(args, host, device, meta, documents, metrics) -> None:
    model_dir = args.model_root / host.repo / host.revision
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    factory = AutoModelForCausalLM if host.remote_code else AutoModelForImageTextToText
    model = factory.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=host.remote_code, attn_implementation="eager", dtype=torch.bfloat16
    ).eval().to(device)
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
        "lengths": {},
    }

    # Prepare per-length item sets. Items belong to documents; generation prompts are
    # per (doc, item) pairs, capped by --max-items-per-length for cost control.
    for L in sorted({d["L"] for d in documents}):
        docs_L = [d for d in documents if d["L"] == L]
        pairs: list[tuple] = []
        for doc in docs_L:
            for item in doc["items"]:
                conv = _evidence_for_item(tok, doc["doc"], item, args.block_size)
                prompt = _prompt(doc["doc"], item, lang)
                ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
                if ids.shape[1] > spec.max_position_embeddings:
                    continue
                pairs.append((doc, item, conv, ids))
        if args.max_items_per_length:
            pairs = pairs[: args.max_items_per_length]
        if not pairs:
            print(f"{args.host} L={L}: no items within the host context limit", flush=True)
            continue

        gen_items = [(d, it, ids) for d, it, _c, ids in pairs]
        conv_items = [(d, [(it, c)], ids) for d, it, c, ids in pairs]

        baseline_rows = _generate_arm(model, tokenizer, host, gen_items, args, device)
        dense_aggr = aggregate_rows(baseline_rows)
        report["lengths"][str(L)] = {
            "items": len(gen_items),
            "dense": {"aggregate": dense_aggr},
            "arms": {},
        }
        print(f"{args.host} L={L} dense: EM={dense_aggr['em']:.3f} ({dense_aggr['ok']}/{dense_aggr['n']})", flush=True)

        adapter.install(model)
        try:
            for mode, backend in backends.items():
                # enable selection capture for learned backends
                if hasattr(backend, "return_selected_positions"):
                    backend.return_selected_positions = True
                adapter.set_attention_backend(backend)
                rows = _generate_arm(model, tokenizer, host, gen_items, args, device)
                aggr = aggregate_rows(rows)
                pair = _pair_counts(baseline_rows, rows)
                recall = _evidence_recall_arm(model, tokenizer, host, backend, conv_items, args, device, adapter)
                docs_lookup = {}
                for d, items, _ids in conv_items:
                    docs_lookup[d["hid"]] = (d["doc"], {it["id"]: it for it, _c in items})
                miss = analysis(rows, docs_lookup)
                report["lengths"][str(L)]["arms"][mode] = {
                    "aggregate": aggr,
                    "pairing": pair,
                    "miss_analysis": {"classes": miss["classes"], "by_type": miss["by_type"]},
                    "evidence_recall": {k: v for k, v in recall.items() if k != "items"},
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
    parser.add_argument("--mode", choices=("token-oracle", "block-oracle", "indexer", "hierarchical", "fixed-reuse", "adaptive-reuse"), action="append")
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
    learned = any(m not in ORACLES for m in args.mode)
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
