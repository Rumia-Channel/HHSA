"""G2 recall-specialized distillation arm ablation evaluation (Arm A baseline vs B/C/D/E/F).

Self-contained CLI comparing trained Indexer checkpoints under identical conditions:

- Sparse NLL/PPL at every requested sequence length on the same eligible documents,
  with paired bootstrap 95% CIs versus the Dense adapter baseline and versus the first
  arm (conventionally ``arm_A``).
- Passkey retrieval EM (depths 0.1..0.9, seeds 42/43/44, batch size 1) through
  :func:`hhsa.eval.retrieval.evaluate_retrieval_length`.
- Optional objective recall-grid diagnostics: Indexer score chunks from a single sparse
  prefill are consumed through the backend diagnostics hook and scored with
  :func:`hhsa.training.recall_distillation.compute_recall_diagnostics`, yielding
  evidence-block recall, all-evidence recall, worst gold rank, and decoy capture rate
  on question rows without any generation.

The report is a single structured JSON document written to ``--out``.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from hhsa.core.indexer import IndexerBank
from hhsa.core.sparse_attention import IndexedSparseAttentionBackend
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.eval.nll import compute_document_nll, paired_bootstrap_ci
from hhsa.eval.retrieval import evaluate_retrieval_length
from hhsa.recall_grid.tokenize import HFTokenizerAdapter
from hhsa.training.host_loading import HostBackbone, load_host_backbone
from hhsa.training.recall_distillation import (
    _load_recall_jsonl,
    _prepare_recall_sample,
    compute_recall_diagnostics,
)
from hhsa.utils.device import empty_cache, get_device, set_seed
from hhsa.utils.run_log import save_json

SCHEMA = "hhsa.g2-ablation/1"
SEED = 42
DEPTHS = (0.1, 0.3, 0.5, 0.7, 0.9)
RETRIEVAL_SEEDS = (42, 43, 44)
RETRIEVAL_MAX_NEW_TOKENS = 16
RETRIEVAL_BATCH_SIZE = 1
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
LM_HEAD_CHUNK_SIZE = 512
DOMAIN_ORDER = ("en", "ja", "code")
RECALL_METRICS = (
    "answer_block_recall",
    "all_evidence_recall",
    "worst_gold_rank",
    "decoy_capture_rate",
)


@dataclass(frozen=True)
class ArmSpec:
    """One ``--arm NAME=CHECKPOINT`` ablation entry."""

    name: str
    checkpoint: Path


def parse_arm_specs(raw_specs: list[str]) -> list[ArmSpec]:
    """Parse repeatable ``NAME=CHECKPOINT`` arguments, rejecting duplicate or empty parts."""
    if not raw_specs:
        raise ValueError("At least one --arm NAME=CHECKPOINT_PATH is required")
    parsed: list[ArmSpec] = []
    seen: set[str] = set()
    for raw in raw_specs:
        text = str(raw).strip()
        if "=" not in text:
            raise ValueError(f"--arm must be NAME=CHECKPOINT_PATH, got {raw!r}")
        name, path_text = text.split("=", 1)
        name = name.strip()
        path_text = path_text.strip()
        if not name:
            raise ValueError(f"--arm has an empty name: {raw!r}")
        if not path_text:
            raise ValueError(f"--arm {name!r} has an empty checkpoint path")
        if name in seen:
            raise ValueError(f"Duplicate --arm name {name!r}")
        seen.add(name)
        parsed.append(ArmSpec(name=name, checkpoint=Path(path_text)))
    return parsed


def parse_lengths(raw: str) -> list[int]:
    """Parse comma-separated sequence lengths, preserving order and dropping duplicates."""
    if raw is None or not str(raw).strip():
        raise ValueError("--lengths must not be empty")
    lengths: list[int] = []
    for part in str(raw).split(","):
        text = part.strip()
        if not text:
            raise ValueError(f"--lengths contains an empty entry: {raw!r}")
        try:
            value = int(text)
        except ValueError as exc:
            raise ValueError(f"--lengths entry {text!r} is not an integer") from exc
        if value < 2:
            raise ValueError(f"--lengths entry {value} must be >= 2 for next-token NLL")
        if value not in lengths:
            lengths.append(value)
    if not lengths:
        raise ValueError("--lengths must contain at least one positive length")
    return lengths


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the G2 arm ablation evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate G2 recall-specialized Indexer distillation arms under identical conditions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        required=True,
        help="Root of local org/model/revision folders (or hub cache root).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Registered host key (e.g. qwen35, lfm3); None keeps Qwen3-0.6B-Base behavior.",
    )
    parser.add_argument("--model-repo", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--model-rev", default="da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
    parser.add_argument(
        "--arm",
        action="append",
        default=None,
        required=True,
        metavar="NAME=CHECKPOINT_PATH",
        help="Repeatable arm checkpoint, e.g. arm_A=runs/.../indexer.pt. The first arm is the reference.",
    )
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval_corpus_v1"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--lengths", default="4096,8192,16384", help="Comma-separated sequence lengths.")
    parser.add_argument("--max-docs", type=int, default=16, help="Max eligible docs per length (domain-balanced).")
    parser.add_argument("--budget", type=int, default=512, help="Sparse attention token budget K.")
    parser.add_argument(
        "--recall-data",
        type=Path,
        default=None,
        help="Optional recall-grid .jsonl.gz providing objective evidence/decoy diagnostics.",
    )
    parser.add_argument("--recall-max-items", type=int, default=32)
    parser.add_argument("--query-chunk", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True, help="Structured JSON report path.")
    return parser


def select_eval_docs(docs: list[dict[str, Any]], max_docs: int) -> list[dict[str, Any]]:
    """Select at most ``max_docs`` docs, round-robin across domains in deterministic order."""
    if max_docs < 1:
        raise ValueError(f"max_docs must be >= 1, got {max_docs}")
    if len(docs) <= max_docs:
        return list(docs)

    buckets: dict[str, list[dict[str, Any]]] = {}
    for doc in docs:
        buckets.setdefault(str(doc.get("domain", "unknown")), []).append(doc)
    ordered_domains = list(DOMAIN_ORDER) + sorted(
        domain for domain in buckets if domain not in DOMAIN_ORDER
    )

    selected: list[dict[str, Any]] = []
    index = 0
    while len(selected) < max_docs:
        added = False
        for domain in ordered_domains:
            bucket = buckets.get(domain)
            if bucket is not None and index < len(bucket):
                selected.append(bucket[index])
                added = True
                if len(selected) >= max_docs:
                    break
        if not added:
            break
        index += 1
    return selected


def _ppl(nll: float | None) -> float | None:
    if nll is None:
        return None
    try:
        return math.exp(float(nll))
    except OverflowError:
        return None


def _paired_delta(values: list[float], reference: list[float]) -> dict[str, Any] | None:
    if not values or not reference or len(values) != len(reference):
        return None
    mean, ci_low, ci_high = paired_bootstrap_ci(
        values, reference, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    return {"mean": float(mean), "ci_95": [float(ci_low), float(ci_high)]}


def _nll_summary(
    doc_nlls: list[float],
    per_doc: list[dict[str, Any]],
    *,
    total_loss_sum: float,
    total_tokens: int,
) -> dict[str, Any]:
    if not per_doc:
        return {
            "status": "no_eligible_docs",
            "num_docs": 0,
            "total_eval_tokens": 0,
            "token_weighted_nll": None,
            "ppl": None,
            "doc_mean_nll": None,
            "ci_95": None,
            "per_doc": [],
        }
    token_weighted = total_loss_sum / total_tokens
    doc_mean, ci_low, ci_high = paired_bootstrap_ci(
        doc_nlls, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    return {
        "status": "ok",
        "num_docs": len(per_doc),
        "total_eval_tokens": int(total_tokens),
        "token_weighted_nll": float(token_weighted),
        "ppl": _ppl(token_weighted),
        "doc_mean_nll": float(doc_mean),
        "ci_95": [float(ci_low), float(ci_high)],
        "per_doc": per_doc,
    }


@torch.no_grad()
def _evaluate_nll(
    model: torch.nn.Module,
    inputs: list[tuple[dict[str, Any], list[int]]],
    device: torch.device,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Compute per-document NLL for tokenized inputs and return (doc->nll, summary)."""
    doc_nlls: list[float] = []
    doc_map: dict[str, float] = {}
    per_doc: list[dict[str, Any]] = []
    total_loss_sum = 0.0
    total_tokens = 0
    for doc, ids in inputs:
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        nll, n_tok = compute_document_nll(
            model, input_ids, lm_head_chunk_size=LM_HEAD_CHUNK_SIZE
        )
        doc_id = str(doc["doc_id"])
        doc_nlls.append(float(nll))
        doc_map[doc_id] = float(nll)
        per_doc.append(
            {
                "doc_id": doc_id,
                "domain": str(doc.get("domain", "unknown")),
                "nll": float(nll),
                "eval_tokens": int(n_tok),
            }
        )
        total_loss_sum += float(nll) * int(n_tok)
        total_tokens += int(n_tok)
    summary = _nll_summary(
        doc_nlls, per_doc, total_loss_sum=total_loss_sum, total_tokens=total_tokens
    )
    return doc_map, summary


def _build_length_inputs(
    docs: list[dict[str, Any]],
    tokenizer: Any,
    seq_len: int,
) -> list[tuple[dict[str, Any], list[int]]]:
    """Tokenize every selected doc once so Dense and every arm see byte-identical inputs."""
    inputs: list[tuple[dict[str, Any], list[int]]] = []
    for doc in docs:
        ids = tokenizer.encode(str(doc["text"]), add_special_tokens=False)[:seq_len]
        if len(ids) < 2:
            continue
        inputs.append((doc, ids))
    return inputs


def _run_retrieval(
    model: torch.nn.Module,
    tokenizer: Any,
    dev_docs: list[dict[str, Any]],
    seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    try:
        return evaluate_retrieval_length(
            model,
            tokenizer,
            dev_docs,
            context_len=seq_len,
            depths=[float(depth) for depth in DEPTHS],
            seeds=[int(seed) for seed in RETRIEVAL_SEEDS],
            max_new_tokens=RETRIEVAL_MAX_NEW_TOKENS,
            device=device,
            batch_size=RETRIEVAL_BATCH_SIZE,
        )
    except ValueError as exc:
        return {
            "context_len": seq_len,
            "status": "error",
            "retrieval_em": None,
            "num_trials": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }


class _RecallDiagnosticsRecorder:
    """Per-item backend diagnostics hook scoring each Indexer score chunk immediately.

    Consuming scores chunk-by-chunk avoids retaining full ``[Tq, N_blocks]`` matrices for
    every sparse layer (which would scale to several GB at long context). The backend's own
    causal block eligibility mask is passed through unchanged.
    """

    def __init__(
        self,
        *,
        block_size: int,
        topk_blocks: int,
        answer_mask: torch.BoolTensor,
        decoy_mask: torch.BoolTensor,
        question_mask: torch.BoolTensor,
    ) -> None:
        self.block_size = int(block_size)
        self.topk_blocks = int(topk_blocks)
        self.answer_mask = answer_mask
        self.decoy_mask = decoy_mask
        self.question_mask = question_mask
        self.layer_sums: dict[int, dict[str, float]] = {}
        self.layer_counts: dict[int, float] = {}

    def record_chunk(
        self,
        layer_idx: int,
        indexer_scores: torch.Tensor,
        teacher_probs: torch.Tensor,
        effective_mask: torch.BoolTensor,
        sel_mask: torch.BoolTensor,
        *,
        block_eligible_mask: torch.BoolTensor | None = None,
        selected_blocks_mask: torch.BoolTensor | None = None,
        token_to_block: torch.LongTensor | None = None,
        is_contiguous_blocks: bool = False,
        query_positions: torch.LongTensor | None = None,
        key_positions: torch.LongTensor | None = None,
    ) -> None:
        del teacher_probs, sel_mask, selected_blocks_mask, token_to_block
        del is_contiguous_blocks, key_positions
        if query_positions is None:
            raise ValueError("Recall diagnostics require query_positions")
        batch, chunk_len, _ = indexer_scores.shape
        if batch != 1:
            raise ValueError(f"Recall diagnostics expect batch 1, got {batch}")
        q_start = int(query_positions[0, 0].item())
        expected = torch.arange(q_start, q_start + chunk_len, device=query_positions.device)
        if not torch.equal(query_positions[0], expected):
            raise ValueError("Recall diagnostics require a contiguous single-document prefill")

        valid_mask = effective_mask if self.block_size == 1 else block_eligible_mask
        if valid_mask is None:
            raise ValueError(f"Missing block eligibility mask for block_size={self.block_size}")
        question_mask = self.question_mask[:, q_start : q_start + chunk_len]
        diag = compute_recall_diagnostics(
            indexer_scores,
            valid_mask,
            self.answer_mask,
            self.decoy_mask,
            question_mask,
            topk_blocks=self.topk_blocks,
        )
        active = float(diag["active_q_rows"])
        if active <= 0.0:
            return
        sums = self.layer_sums.setdefault(
            int(layer_idx), {metric: 0.0 for metric in RECALL_METRICS}
        )
        for metric in RECALL_METRICS:
            sums[metric] += float(diag[metric]) * active
        self.layer_counts[int(layer_idx)] = self.layer_counts.get(int(layer_idx), 0.0) + active


@torch.no_grad()
def _evaluate_recall_diagnostics(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    adapter: Any,
    backend: IndexedSparseAttentionBackend,
    spec: ArmSpec,
    recall_items: list[dict[str, Any]],
    max_items: int,
    budget: int,
    max_seq_len: int,
) -> dict[str, Any]:
    """Score objective evidence/decoy recall on question rows from Indexer score chunks."""
    block_size = int(backend.indexer_bank.config.block_size)
    topk_blocks = max(1, int(budget) // max(1, block_size))
    tk_adapter = HFTokenizerAdapter(tokenizer, desc=spec.name)

    prepared: list[tuple[list[int], Any]] = []
    rejected = 0
    for item in recall_items[: max(1, int(max_items))]:
        sample = _prepare_recall_sample(
            item,
            tokenizer,
            tk_adapter,
            block_size=block_size,
            max_seq_len=max_seq_len,
        )
        if sample is None:
            rejected += 1
            continue
        prepared.append(sample)

    result: dict[str, Any] = {
        "status": "ok",
        "num_items_loaded": len(recall_items),
        "num_items_considered": min(len(recall_items), max(1, int(max_items))),
        "num_items_used": len(prepared),
        "num_items_rejected": rejected,
        "block_size": block_size,
        "topk_blocks": topk_blocks,
        "max_seq_len": int(max_seq_len),
    }
    if not prepared:
        result["status"] = "no_valid_items"
        result["mean"] = None
        result["layers"] = {}
        return result

    device = next(model.parameters()).device
    adapter.set_attention_backend(backend)
    adapter.reset_state()
    layer_sums: dict[int, dict[str, float]] = {}
    layer_counts: dict[int, float] = {}

    def _merge(recorder: _RecallDiagnosticsRecorder) -> None:
        for layer_idx, sums in recorder.layer_sums.items():
            target = layer_sums.setdefault(layer_idx, {metric: 0.0 for metric in RECALL_METRICS})
            for metric in RECALL_METRICS:
                target[metric] += sums[metric]
        for layer_idx, count in recorder.layer_counts.items():
            layer_counts[layer_idx] = layer_counts.get(layer_idx, 0.0) + count

    try:
        for ids, labels in prepared:
            seq_len = len(ids)
            question_mask = torch.zeros((1, seq_len), dtype=torch.bool, device=device)
            q_start = max(0, min(seq_len, int(labels.question_start_token)))
            q_end = max(q_start, min(seq_len, int(labels.question_end_token)))
            if q_end <= q_start:
                continue
            question_mask[:, q_start:q_end] = True

            num_blocks = seq_len if block_size == 1 else seq_len // block_size
            answer_mask = torch.zeros((1, num_blocks), dtype=torch.bool, device=device)
            decoy_mask = torch.zeros((1, num_blocks), dtype=torch.bool, device=device)
            answer_ids = [b for b in labels.answer_block_ids if 0 <= int(b) < num_blocks]
            decoy_ids = [b for b in labels.decoy_block_ids if 0 <= int(b) < num_blocks]
            if answer_ids:
                answer_mask[0, answer_ids] = True
            if decoy_ids:
                decoy_mask[0, decoy_ids] = True

            recorder = _RecallDiagnosticsRecorder(
                block_size=block_size,
                topk_blocks=topk_blocks,
                answer_mask=answer_mask,
                decoy_mask=decoy_mask,
                question_mask=question_mask,
            )
            backend.diagnostics = recorder
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            model(input_ids=input_ids, use_cache=False)
            _merge(recorder)
            backend.diagnostics = None
    finally:
        backend.diagnostics = None
        adapter.reset_state()

    if not layer_counts:
        result["status"] = "no_active_question_rows"
        result["mean"] = None
        result["layers"] = {}
        return result

    layers: dict[str, Any] = {}
    for layer_idx in sorted(layer_counts):
        count = layer_counts[layer_idx]
        sums = layer_sums[layer_idx]
        entry = {metric: sums[metric] / count for metric in RECALL_METRICS}
        entry["evidence_block_recall"] = entry["answer_block_recall"]
        entry["active_question_rows"] = int(count)
        layers[str(layer_idx)] = entry

    mean = {
        metric: sum(entry[metric] for entry in layers.values()) / len(layers)
        for metric in RECALL_METRICS
    }
    mean["evidence_block_recall"] = mean["answer_block_recall"]
    result["layers"] = layers
    result["mean"] = mean
    result["num_layers_scored"] = len(layers)
    result["active_question_layer_rows"] = int(sum(layer_counts.values()))
    return result


def _validate_bank(bank: IndexerBank, spec: ArmSpec, model_spec: Any) -> None:
    if int(bank.hidden_size) != int(model_spec.hidden_size):
        raise ValueError(
            f"{spec.name}: checkpoint hidden_size {bank.hidden_size} != model hidden_size "
            f"{model_spec.hidden_size}"
        )
    if int(bank.num_layers) != int(model_spec.num_layers):
        raise ValueError(
            f"{spec.name}: checkpoint num_layers {bank.num_layers} != model num_layers "
            f"{model_spec.num_layers}"
        )


def run_eval(
    *,
    model_root: Path,
    host: str | None,
    model_repo: str,
    model_rev: str,
    arms: list[ArmSpec],
    eval_dir: Path,
    split: str,
    lengths: list[int],
    max_docs: int,
    budget: int,
    recall_data: Path | None,
    recall_max_items: int,
    query_chunk: int,
    out: Path,
) -> dict[str, Any]:
    """Run the full arm ablation and write the structured JSON report to ``out``."""
    if budget < 1:
        raise ValueError(f"budget must be >= 1, got {budget}")
    if max_docs < 1:
        raise ValueError(f"max_docs must be >= 1, got {max_docs}")
    if recall_max_items < 1:
        raise ValueError(f"recall_max_items must be >= 1, got {recall_max_items}")
    if query_chunk < 1:
        raise ValueError(f"query_chunk must be >= 1, got {query_chunk}")
    if not arms:
        raise ValueError("At least one arm is required")

    set_seed(SEED)
    device = get_device()
    dtype = torch.bfloat16 if device.type in ("cuda", "xpu") else torch.float32
    backbone: HostBackbone = load_host_backbone(
        host_key=host,
        model_repo=model_repo,
        model_rev=model_rev,
        model_root=model_root,
        device=device,
        dtype=dtype,
        query_chunk_size=query_chunk,
    )
    model = backbone.model
    tokenizer = backbone.tokenizer
    adapter = backbone.adapter
    model.eval()
    model_spec = adapter.get_model_spec(model)
    split_docs = load_corpus_split(eval_dir, split)
    recall_items = _load_recall_jsonl(recall_data) if recall_data is not None else []

    adapter.install(model)
    dense_by_length: dict[str, Any] = {}
    length_inputs: dict[int, list[tuple[dict[str, Any], list[int]]]] = {}
    try:
        for seq_len in lengths:
            eligible = [
                doc for doc in split_docs if int(doc["token_count"]) >= int(seq_len)
            ]
            selected = select_eval_docs(eligible, max_docs)
            inputs = _build_length_inputs(selected, tokenizer, seq_len)
            length_inputs[seq_len] = inputs
            _, summary = _evaluate_nll(model, inputs, device)
            dense_by_length[str(seq_len)] = summary
            print(
                f"[G2 dense N={seq_len}] docs={summary['num_docs']} "
                f"nll={summary['token_weighted_nll']} ppl={summary['ppl']}",
                flush=True,
            )

        raw_arms: dict[str, dict[str, Any]] = {}
        for spec in arms:
            checkpoint_path = spec.checkpoint
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"{spec.name}: checkpoint not found at {checkpoint_path}")
            bank, checkpoint_meta = IndexerBank.load_checkpoint(
                checkpoint_path, map_location=device
            )
            bank = bank.to(device=device, dtype=torch.float32)
            bank.eval()
            _validate_bank(bank, spec, model_spec)
            block_size = int(bank.config.block_size)

            backend = IndexedSparseAttentionBackend(
                indexer_bank=bank,
                token_budget=budget,
            )
            adapter.set_attention_backend(backend)
            adapter.reset_state()

            by_length: dict[str, Any] = {}
            for seq_len in lengths:
                inputs = length_inputs[seq_len]
                dense_summary = dense_by_length[str(seq_len)]
                doc_map, sparse_summary = _evaluate_nll(model, inputs, device)
                dense_doc_map = {
                    str(entry["doc_id"]): float(entry["nll"])
                    for entry in dense_summary.get("per_doc", [])
                }
                ordered_ids = [
                    str(entry["doc_id"]) for entry in sparse_summary.get("per_doc", [])
                ]
                sparse_values = [doc_map[doc_id] for doc_id in ordered_ids]
                if all(doc_id in dense_doc_map for doc_id in ordered_ids):
                    dense_values = [dense_doc_map[doc_id] for doc_id in ordered_ids]
                else:
                    dense_values = []
                delta_dense = _paired_delta(sparse_values, dense_values)
                if delta_dense is not None and sparse_summary["ppl"] is not None and dense_summary["ppl"]:
                    delta_dense["ppl_ratio"] = float(sparse_summary["ppl"] / dense_summary["ppl"])

                retrieval = _run_retrieval(
                    model, tokenizer, split_docs, seq_len, device
                )
                em = retrieval.get("retrieval_em")
                em_text = f"{float(em):.4f}" if em is not None else "n/a"
                delta_text = (
                    f"{delta_dense['mean']:+.4f}" if delta_dense is not None else "n/a"
                )
                print(
                    f"[G2 {spec.name} N={seq_len}] nll={sparse_summary['token_weighted_nll']} "
                    f"dDense={delta_text} EM={em_text}",
                    flush=True,
                )
                by_length[str(seq_len)] = {
                    "status": sparse_summary["status"],
                    "num_docs": sparse_summary["num_docs"],
                    "doc_ids": ordered_ids,
                    "dense": {
                        "token_weighted_nll": dense_summary.get("token_weighted_nll"),
                        "ppl": dense_summary.get("ppl"),
                        "doc_mean_nll": dense_summary.get("doc_mean_nll"),
                    },
                    "sparse": sparse_summary,
                    "delta_nll_vs_dense": delta_dense,
                    "delta_nll_vs_reference": None,
                    "retrieval": retrieval,
                    "_doc_nll": doc_map,
                }

            recall_result: dict[str, Any] | None = None
            if recall_data is not None:
                recall_backend = IndexedSparseAttentionBackend(
                    indexer_bank=bank,
                    token_budget=budget,
                )
                max_seq_len = int(getattr(model.config, "max_position_embeddings", 32768))
                recall_result = _evaluate_recall_diagnostics(
                    model=model,
                    tokenizer=tokenizer,
                    adapter=adapter,
                    backend=recall_backend,
                    spec=spec,
                    recall_items=recall_items,
                    max_items=recall_max_items,
                    budget=budget,
                    max_seq_len=max_seq_len,
                )
                print(
                    f"[G2 {spec.name} recall] status={recall_result['status']} "
                    f"items={recall_result['num_items_used']}/{recall_result['num_items_considered']} "
                    f"mean={recall_result.get('mean')}",
                    flush=True,
                )
                adapter.set_attention_backend(backend)
                adapter.reset_state()

            raw_arms[spec.name] = {
                "checkpoint": str(checkpoint_path),
                "checkpoint_metadata": checkpoint_meta,
                "block_size": block_size,
                "sparse_layers": list(bank.layer_indices),
                "hidden_size": int(bank.hidden_size),
                "num_layers": int(bank.num_layers),
                "by_length": by_length,
                "recall_diagnostics": recall_result,
            }
    finally:
        adapter.uninstall(model)
        del model
        empty_cache(device)

    reference_name = arms[0].name
    reference_docs = {
        seq_len: raw_arms[reference_name]["by_length"][str(seq_len)]["_doc_nll"]
        for seq_len in lengths
    }
    for spec in arms:
        arm_entry = raw_arms[spec.name]
        for seq_len in lengths:
            length_entry = arm_entry["by_length"][str(seq_len)]
            doc_map = length_entry.pop("_doc_nll")
            if spec.name == reference_name:
                continue
            paired_ids = [
                str(entry["doc_id"]) for entry in length_entry["sparse"].get("per_doc", [])
            ]
            reference_map = reference_docs[seq_len]
            if paired_ids and all(doc_id in reference_map for doc_id in paired_ids):
                length_entry["delta_nll_vs_reference"] = _paired_delta(
                    [doc_map[doc_id] for doc_id in paired_ids],
                    [reference_map[doc_id] for doc_id in paired_ids],
                )

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "model_root": str(model_root),
            "host": host,
            "model_repo": model_repo,
            "model_revision": model_rev,
            "arms": [
                {"name": spec.name, "checkpoint": str(spec.checkpoint)} for spec in arms
            ],
            "reference_arm": reference_name,
            "eval_dir": str(eval_dir),
            "split": split,
            "lengths": list(lengths),
            "max_docs": int(max_docs),
            "budget": int(budget),
            "recall_data": str(recall_data) if recall_data is not None else None,
            "recall_max_items": int(recall_max_items),
            "query_chunk": int(query_chunk),
            "out": str(out),
            "retrieval_depths": list(DEPTHS),
            "retrieval_seeds": list(RETRIEVAL_SEEDS),
            "retrieval_max_new_tokens": RETRIEVAL_MAX_NEW_TOKENS,
            "retrieval_batch_size": RETRIEVAL_BATCH_SIZE,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "lm_head_chunk_size": LM_HEAD_CHUNK_SIZE,
            "dense_backend": "adapter dense reference (shared across arms)",
            "sparse_backend": "IndexedSparseAttentionBackend",
        },
        "environment": {"device": str(device), "dtype": str(dtype)},
        "dense_by_length": dense_by_length,
        "arms": raw_arms,
    }
    save_json(out, report)
    return report


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """CLI entry point; returns the structured report for programmatic callers."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        arms = parse_arm_specs(args.arm)
        lengths = parse_lengths(args.lengths)
    except ValueError as exc:
        parser.error(str(exc))
    if args.budget < 1:
        parser.error("--budget must be >= 1")
    if args.max_docs < 1:
        parser.error("--max-docs must be >= 1")
    if args.recall_max_items < 1:
        parser.error("--recall-max-items must be >= 1")
    if args.query_chunk < 1:
        parser.error("--query-chunk must be >= 1")

    report = run_eval(
        model_root=args.model_root,
        host=args.host,
        model_repo=args.model_repo,
        model_rev=args.model_rev,
        arms=arms,
        eval_dir=args.eval_dir,
        split=args.split,
        lengths=lengths,
        max_docs=args.max_docs,
        budget=args.budget,
        recall_data=args.recall_data,
        recall_max_items=args.recall_max_items,
        query_chunk=args.query_chunk,
        out=args.out,
    )
    print(f"[G2 A/B] wrote {args.out} (reference arm: {report['config']['reference_arm']})")
    return report


if __name__ == "__main__":
    main()
