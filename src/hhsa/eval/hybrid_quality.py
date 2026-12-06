"""Pair native eager and sparse quality on the same pinned Qwen3.5 or LFM3 host."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shlex
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from hhsa.core.hierarchical_indexer import HierarchicalConfig, HierarchicalSparseAttentionBackend
from hhsa.core.indexer import IndexerBank
from hhsa.core.oracle import OracleAttentionBackend, OracleConfig
from hhsa.core.phase5_reuse import Phase5Config, Phase5ReuseBackend
from hhsa.core.sparse_attention import IndexedSparseAttentionBackend
from hhsa.eval.nll import paired_bootstrap_ci
from hhsa.eval.phase7_portability import HOSTS, SEED
from hhsa.eval.retrieval import build_passkey_prompt_tokens, score_retrieval_exact_match
from hhsa.utils.device import get_environment_info, set_seed
from hhsa.utils.run_log import make_run_record, save_json, save_run_manifest

ORACLES = {"token-oracle": "token_oracle", "block-oracle": "block_oracle_sum"}
MODES = (*ORACLES, "indexer", "hierarchical", "fixed-reuse", "adaptive-reuse")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_split(path: Path, split: str) -> list[dict]:
    docs, ids, hashes = [], set(), set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            doc = json.loads(line)
            doc_id, text = doc["doc_id"], doc["text"]
            if doc["split"] != split or not doc_id or not doc["domain"] or not text.strip():
                raise ValueError(f"Invalid label or missing content for {doc_id!r} in {path}")
            sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if doc_id in ids or sha in hashes or doc.get("text_sha256", sha) != sha:
                raise ValueError(f"Duplicate document or text SHA-256 mismatch for {doc_id!r} in {path}")
            docs.append({"doc_id": doc_id, "text": text, "text_sha256": sha, "domain": doc["domain"]})
            ids.add(doc_id)
            hashes.add(sha)
    if not docs:
        raise ValueError(f"No {split} documents in {path}")
    return docs


def _load_corpus(path: Path, split: str, expected_file_sha: str | None = None) -> tuple[list[dict], dict]:
    split_path = path / f"{split}.jsonl" if path.is_dir() else path
    file_sha = _sha256(split_path)
    if expected_file_sha is not None and expected_file_sha != file_sha:
        raise ValueError(f"Split file SHA-256 mismatch: {split_path}")
    docs = _read_split(split_path, split)
    provenance = {"file": str(split_path), "file_sha256": file_sha, "frozen_dataset_sha256": None}
    if path.is_dir():
        # Check the frozen corpus identity, without tokenizing or evaluating its other split.
        other_split = "test" if split == "dev" else "dev"
        other = _read_split(path / f"{other_split}.jsonl", other_split)
        entries = sorted((label, doc["doc_id"], doc["text_sha256"])
                         for label, rows in ((split, docs), (other_split, other)) for doc in rows)
        if len({doc_id for _, doc_id, _ in entries}) != len(entries) or len({sha for _, _, sha in entries}) != len(entries):
            raise ValueError("Frozen corpus has documents shared across dev and test")
        frozen_sha = hashlib.sha256(json.dumps(entries, ensure_ascii=False).encode("utf-8")).hexdigest()
        with (path / "manifest.yaml").open(encoding="utf-8") as stream:
            expected = yaml.safe_load(stream)["dataset_sha"]
        if frozen_sha != expected:
            raise ValueError(f"Frozen dataset SHA-256 mismatch: expected {expected}, got {frozen_sha}")
        provenance["frozen_dataset_sha256"] = frozen_sha
    return docs, provenance


def _prepare_documents(tokenizer, docs: list[dict], length: int, limit: int | None) -> list[tuple[dict, list[int]]]:
    selected = []
    for doc in docs:
        ids = tokenizer.encode(doc["text"], add_special_tokens=False, truncation=True, max_length=length)
        if len(ids) == length:
            selected.append(({k: doc[k] for k in ("doc_id", "domain", "text_sha256")}, ids))
            if len(selected) == limit:
                break
    if not selected:
        raise ValueError(f"No document reaches {length} tokens with this host tokenizer")
    return selected


def _prepare_trials(tokenizer, docs, length, depths, seeds, max_new_tokens) -> list[dict]:
    background = [doc["text"] for doc in docs if doc["domain"] == "en"] or [doc["text"] for doc in docs]
    trials = []
    for seed in seeds:
        rng = random.Random(seed + length)
        shuffled = background.copy()
        rng.shuffle(shuffled)
        for i, depth in enumerate(depths):
            ids, expected = build_passkey_prompt_tokens(
                tokenizer, shuffled[i:] + shuffled[:i], target_tokens=length, depth=depth,
                key_id=f"K{seed}_{i}", magic_number=str(rng.randint(100000, 999999)),
                reserve_answer_tokens=max_new_tokens + 16,
            )
            trials.append({"seed": seed, "depth": depth, "ids": ids, "expected": expected})
    return trials


@torch.inference_mode()
def _document_nll(model, ids: torch.Tensor, lm_head_chunk: int) -> float:
    # Run the public model forward so the hybrid adapter's request lifetime is honored.
    # Capture only final hidden states, not every layer or a full [1,T,V] logits tensor.
    hidden = None

    def capture(_module, _args, output):
        nonlocal hidden
        hidden = output.last_hidden_state

    with model.model.register_forward_hook(capture):
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
    if hidden is None or hidden.shape[:2] != ids.shape:
        raise RuntimeError("Expected the backbone's final hidden states for all input tokens")
    head = model.get_output_embeddings()
    count = ids.shape[1] - 1
    chunks = []
    for start in range(0, count, lm_head_chunk):
        end = min(start + lm_head_chunk, count)
        logits = head(hidden[:, start:end]).float()
        chunks.append(F.cross_entropy(logits.flatten(0, 1), ids[0, start + 1:end + 1], reduction="sum"))
    result = math.fsum(torch.stack(chunks).tolist()) / count
    if not math.isfinite(result):
        raise ValueError("Non-finite document NLL")
    return result


@torch.inference_mode()
def _greedy(model, tokenizer, ids, cache_argument, max_new_tokens) -> str:
    eos = model.generation_config.eos_token_id
    stop = {eos} if isinstance(eos, int) else set(eos or [])
    generated = []
    result = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    for i in range(max_new_tokens):
        scores = result.logits[:, -1]
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("Non-finite retrieval logits")
        token = scores.argmax(dim=-1, keepdim=True)
        number = int(token.item())
        if number in stop:
            break
        generated.append(number)
        if i + 1 < max_new_tokens:
            cache = getattr(result, cache_argument)
            if cache is None:
                raise RuntimeError(f"Model did not return {cache_argument} for cached Decode")
            result = model(input_ids=token, use_cache=True, logits_to_keep=1, **{cache_argument: cache})
    return tokenizer.decode(generated, skip_special_tokens=True)


def _evaluate_arm(model, tokenizer, host, documents, trials, args, device) -> tuple[list[float], list[dict]]:
    losses = [_document_nll(model, torch.tensor([ids], device=device), args.lm_head_chunk)
              for _, ids in documents]
    outputs = []
    for spec in trials:
        text = _greedy(model, tokenizer, torch.tensor([spec["ids"]], device=device),
                       host.cache_argument, args.max_new_tokens)
        outputs.append({"text": text, "correct": score_retrieval_exact_match(text, spec["expected"])})
    return losses, outputs


def _ci(deltas: list[float], resamples: int) -> list[float] | None:
    return list(paired_bootstrap_ci(deltas, n_resamples=resamples, seed=SEED)[1:]) if len(deltas) > 1 else None


def _nll_summary(dense: Sequence[float], other: Sequence[float], resamples: int) -> dict:
    baseline = math.fsum(dense) / len(dense)
    candidate = math.fsum(other) / len(other)
    deltas = [b - a for a, b in zip(dense, other, strict=True)]
    return {"documents": len(dense), "dense_nll": baseline, "sparse_nll": candidate,
            "dense_ppl": math.exp(baseline), "sparse_ppl": math.exp(candidate),
            "delta_nll": math.fsum(deltas) / len(deltas), "delta_nll_ci95_by_document": _ci(deltas, resamples)}


def _retrieval_summary(trials, dense, other, resamples: int) -> dict:
    counts = dict(both_correct=0, dense_only=0, sparse_only=0, both_wrong=0)
    clusters = defaultdict(list)
    for trial, a, b in zip(trials, dense, other, strict=True):
        x, y = a["correct"], b["correct"]
        counts["both_correct" if x and y else "dense_only" if x else "sparse_only" if y else "both_wrong"] += 1
        clusters[trial["seed"]].append(int(y) - int(x))
    n = len(trials)
    dense_correct = counts["both_correct"] + counts["dense_only"]
    sparse_correct = counts["both_correct"] + counts["sparse_only"]
    delta = 100 * (sparse_correct - dense_correct) / n
    return {**counts, "trials": n, "dense_em": dense_correct / n, "sparse_em": sparse_correct / n,
            "delta_em_pp": delta, "dense_correct_retention": counts["both_correct"] / dense_correct if dense_correct else None,
            "delta_em_pp_ci95_by_seed": _ci([100 * sum(v) / len(v) for v in clusters.values()], resamples) if dense_correct else None,
            "status": "measured" if dense_correct else "unidentifiable_dense_zero"}


def _compare(documents, trials, baseline, other, resamples):
    dense_nll, dense_trials = baseline
    nll, outputs = other
    by_domain = defaultdict(list)
    doc_rows = []
    for (doc, ids), a, b in zip(documents, dense_nll, nll, strict=True):
        by_domain[doc["domain"]].append((a, b))
        doc_rows.append({**doc, "eval_tokens": len(ids) - 1, "dense_nll": a, "sparse_nll": b})
    summary = _nll_summary(dense_nll, nll, resamples)
    return {"nll": summary, "by_domain": {d: _nll_summary(*zip(*pairs, strict=True), resamples)
             for d, pairs in sorted(by_domain.items())}, "documents": doc_rows,
            "retrieval": _retrieval_summary(trials, dense_trials, outputs, resamples),
            "retrieval_trials": [{"seed": t["seed"], "depth": t["depth"], "expected": t["expected"],
                                  "prompt_tokens": len(t["ids"]), "dense": a, "sparse": b}
                                 for t, a, b in zip(trials, dense_trials, outputs, strict=True)]}


def _build_backends(args, host, spec, layers, device):
    bank, provenance = None, None
    if args.checkpoint is not None:
        bank, metadata = IndexerBank.load_checkpoint(args.checkpoint)
        ckpt_model_sha = metadata.get("model_sha")
        if ckpt_model_sha is None:
            for manifest_name in ("train_manifest.yaml", "manifest.yaml"):
                mpath = Path(args.checkpoint).parent / manifest_name
                if mpath.is_file():
                    with mpath.open("r", encoding="utf-8") as fh:
                        mdata = yaml.safe_load(fh) or {}
                    if isinstance(mdata, dict) and mdata.get("model_sha"):
                        ckpt_model_sha = mdata["model_sha"]
                        break
        if ckpt_model_sha != host.revision:
            raise ValueError("Checkpoint metadata.model_sha must match this host's pinned revision")
        if (bank.hidden_size != spec.hidden_size or bank.num_layers != spec.num_layers
                or not bank.layer_indices or not set(bank.layer_indices).issubset(layers)):
            raise ValueError("Checkpoint geometry or sparse layers do not match this host's full-attention layers")
        if metadata.get("kind") == "synthetic_smoke" and not args.diagnostic_only:
            raise ValueError("Synthetic smoke checkpoints require --diagnostic-only")
        config = bank.config
        provenance = {"path": str(args.checkpoint), "sha256": _sha256(args.checkpoint),
                      "kind": metadata.get("kind"), "layers": bank.layer_indices, "block_size": config.block_size}
        bank.to(device).eval()
    backends = {}
    for mode in args.mode:
        if mode in ORACLES:
            backends[mode] = OracleAttentionBackend(OracleConfig(ORACLES[mode], args.budget, args.block_size))
        elif mode == "indexer":
            backends[mode] = IndexedSparseAttentionBackend(bank, args.budget)
        else:
            config = dict(group_size=args.group_size, candidate_budget=args.candidate_budget,
                          token_budget=args.budget, mandatory_sink_blocks=args.sink_blocks,
                          follower_to_leader=getattr(args, "follower_to_leader", None))
            if bank.config.block_size == 1:
                raise ValueError(f"{mode} requires a block Indexer checkpoint (block_size > 1)")
            if mode == "hierarchical":
                backends[mode] = HierarchicalSparseAttentionBackend(bank, HierarchicalConfig(**config))
            else:
                phase5 = Phase5Config(**config, default_follower_mode="reuse" if mode == "fixed-reuse" else "reindex",
                                      adaptive_mode="query_drift_reuse" if mode == "adaptive-reuse" else "fixed",
                                      adaptive_threshold=args.adaptive_threshold)
                backends[mode] = Phase5ReuseBackend(bank, phase5)
    return backends, provenance


def _run(args, host, device, docs, provenance, metrics) -> None:
    model_dir = args.model_root / host.repo / host.revision
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    factory = AutoModelForCausalLM if host.remote_code else AutoModelForImageTextToText
    model = factory.from_pretrained(model_dir, local_files_only=True, trust_remote_code=host.remote_code,
                                    attn_implementation="eager", dtype=getattr(torch, args.dtype)).eval().to(device)
    adapter = host.adapter()
    spec = adapter.get_model_spec(model)
    layers = adapter.full_attention_layers(model)
    backends, checkpoint = _build_backends(args, host, spec, layers, device)
    adapter.set_query_chunk_size(args.query_chunk)
    report = {"split": args.split, "corpus": provenance, "checkpoint": checkpoint,
              "diagnostic_only": args.diagnostic_only, "baseline": "native eager", "quality_gate": "not_evaluated",
              "full_attention_layers": list(layers), "lengths": {}}
    metrics.update(quality_gate="not_evaluated", diagnostic_only=args.diagnostic_only,
                   full_attention_layers=list(layers), completed_lengths=[], comparisons=list(backends))
    for length in args.length:
        if length > spec.max_position_embeddings:
            raise ValueError(f"Context length {length} exceeds the host limit {spec.max_position_embeddings}")
        documents = _prepare_documents(tokenizer, docs, length, args.max_docs)
        trials = _prepare_trials(tokenizer, docs, length, args.depth, args.retrieval_seed, args.max_new_tokens)
        baseline = _evaluate_arm(model, tokenizer, host, documents, trials, args, device)
        compare = {}
        adapter.install(model)
        try:
            for mode, backend in backends.items():
                adapter.set_attention_backend(backend)
                result = _evaluate_arm(model, tokenizer, host, documents, trials, args, device)
                compare[mode] = _compare(documents, trials, baseline, result, args.bootstrap)
                nll = compare[mode]["nll"]["delta_nll"]
                retrieval = compare[mode]["retrieval"]
                print(f"{args.host} N={length} {mode}: ΔNLL={nll:+.5f}; ΔEM={retrieval['delta_em_pp']:+.2f} pp "
                      f"({retrieval['status']})", flush=True)
        finally:
            adapter.uninstall(model)
        report["lengths"][str(length)] = {"nll_documents": len(documents), "available_documents": len(docs),
                                           "eval_tokens": len(documents) * (length - 1), "arms": compare}
        save_json(args.run_dir / "quality.json", report)
        metrics["completed_lengths"].append(length)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=HOSTS)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path("data/eval_corpus_v1"), help="Frozen corpus directory or held-out JSONL")
    parser.add_argument("--corpus-sha256", help="Expected raw SHA-256 of the chosen split file")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--length", type=int, action="append")
    parser.add_argument("--mode", choices=MODES, action="append")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--diagnostic-only", action="store_true", help="Mark a smoke run; permits synthetic smoke weights")
    parser.add_argument("--max-docs", type=int, help="Take the first N eligible documents in file order")
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=4, help="Oracle block size; learned modes read it from the checkpoint")
    parser.add_argument("--candidate-budget", type=int, default=2048)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--sink-blocks", type=int, default=1)
    parser.add_argument("--follower-to-leader", type=str, default=None,
                        help="Explicit selective follower:leader map (e.g. '11:7,19:15,23:15')")
    parser.add_argument("--adaptive-threshold", type=float, default=0.08)
    parser.add_argument("--depth", type=float, action="append")
    parser.add_argument("--retrieval-seed", type=int, action="append")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--query-chunk", type=int, default=256)
    parser.add_argument("--lm-head-chunk", type=int, default=128)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device", choices=("cuda", "xpu", "cpu"), default="cuda")
    args = parser.parse_args()
    args.length = list(dict.fromkeys(args.length or [2048]))
    args.mode = list(dict.fromkeys(args.mode or ["block-oracle"]))
    args.depth = list(dict.fromkeys(args.depth or [0.1, 0.3, 0.5, 0.7, 0.9]))
    args.retrieval_seed = list(dict.fromkeys(args.retrieval_seed or [42, 43, 44]))
    if min(args.length) < 2 or not all(0 <= d <= 1 for d in args.depth):
        parser.error("length must be >= 2 and Passkey depths must be in [0, 1]")
    if min(args.budget, args.block_size, args.query_chunk, args.lm_head_chunk, args.max_new_tokens, args.bootstrap) < 1:
        parser.error("budgets, chunk sizes and bootstrap count must be positive")
    if args.follower_to_leader is not None:
        parsed_f2l: dict[int, int] = {}
        for tok in args.follower_to_leader.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                f_s, l_s = tok.split(":")
                parsed_f2l[int(f_s)] = int(l_s)
            except ValueError:
                parser.error(f"--follower-to-leader item must be 'follower:leader', got {tok!r}")
        args.follower_to_leader = parsed_f2l
    if args.max_docs is not None and args.max_docs < 1:
        parser.error("--max-docs must be positive")
    if args.split == "test" and (args.diagnostic_only or args.max_docs is not None):
        parser.error("diagnostic and document-limited runs must not use the sealed test split")
    learned = any(mode not in ORACLES for mode in args.mode)
    if learned != (args.checkpoint is not None):
        parser.error("learned modes require --checkpoint; Oracle-only runs do not use it")
    if args.device != "cpu" and not getattr(torch, args.device).is_available():
        parser.error(f"{args.device} is unavailable")
    host = HOSTS[args.host]
    device = torch.device(args.device)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    set_seed(SEED)
    if args.dtype == "float32":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    status, failure, provenance, metrics = "failed", None, {}, {}
    try:
        docs, provenance = _load_corpus(args.corpus, args.split, args.corpus_sha256)
        _run(args, host, device, docs, provenance, metrics)
        status = "passed"
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        config["corpus_provenance"] = provenance
        save_run_manifest(args.run_dir, make_run_record(
            run_id=args.run_dir.name, phase=7, status=status, seed=SEED,
            environment=get_environment_info(device), model_sha=host.revision, tokenizer_sha=host.revision,
            dataset_sha=provenance.get("frozen_dataset_sha256"), config=config, metrics=metrics,
            failure_reason=failure, artifact_paths=[str(args.run_dir / "manifest.yaml")] +
            ([str(args.run_dir / "quality.json")] if (args.run_dir / "quality.json").is_file() else []),
            command=shlex.join([sys.executable, "-m", "hhsa.eval.hybrid_quality", *sys.argv[1:]]),
            notes="Passed means the evaluation executed, not that sparse quality or Gate 7 passed.",
        ))


if __name__ == "__main__":
    main()
