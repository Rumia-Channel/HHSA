"""Wave 1 controlled quality-parity harness (B1 fast runtime, K-1 Dense Prefill, J3 BF16 Indexer).

Hypothesis
----------
The Wave 1 optimizations are *runtime substitutions*: they may change how the same attention
semantics are computed, never which tokens are scored. A controlled six-arm ablation over the
accepted Phase 5 model can therefore establish quality parity:

* ``dense``                 - the unmodified host model (no HHSA adapter installed).
* ``p5_legacy_fp32``        - accepted Phase 5 path: ``fast_runtime=False``,
  ``prefill_mode='sparse'``, ``indexer_dtype='float32'``.
* ``p5_fast_fp32``          - B1/A2 fast runtime only (``fast_runtime=True``,
  ``strict_validation=False``); must be numerically identical to ``p5_legacy_fp32``.
* ``p5_fast_bf16``          - B1/A2 + J3 ``indexer_dtype='bfloat16'``.
* ``p5_fast_hybrid_fp32``   - B1/A2 + K-1 ``prefill_mode='dense_sdpa'``; the Prefill must equal
  the unmodified ``dense`` model while generation keeps the unchanged sparse Decode.
* ``p5_fast_hybrid_bf16``   - B1/A2 + K-1 + J3 combined.

Controlled conditions (identical for all six arms)
--------------------------------------------------
Same eligible documents (first ``--max-docs`` documents of the split that reach each length),
same Passkey trials (depths x retrieval seeds, built once per length), same backbone
weights/dtype, same Indexer checkpoint, same Phase 5 schedule and budgets, same query chunk,
same seed, and the same deterministic greedy decoding rule. Both document sets and trial sets
are fingerprinted into the report so the controlled condition is auditable.

Reported per arm and length
---------------------------
Token-weighted NLL, PPL, paired-bootstrap deltas against ``dense`` and ``p5_legacy_fp32``,
Passkey exact match with per-depth/per-seed breakdowns and EM deltas, Indexer parameter bytes,
Wave 1 dispatch counters, and explicit pre-registered parity flags:

* ``nll_matches_legacy_p5``     - ``|delta_nll_vs_legacy_p5| <= 0.001`` (``p5_fast_fp32`` only)
* ``nll_within_dense_tolerance``- ``delta_nll_vs_dense <= 0.03``      (every Phase 5 arm)
* ``em_within_dense_tolerance`` - ``delta_em_vs_dense >= -0.02``      (every Phase 5 arm)

The JSON artifact is flushed atomically after every completed arm, so a killed or failed run
still leaves the measurements of the arms that finished.

Non-claims
----------
This harness measures **quality parity only**. It does not measure latency, VRAM, or speedups,
and a passing parity flag never implies a speedup. When the ``dense`` arm solves no Passkey
trial the retrieval comparison is reported as unidentifiable rather than as a pass.

Usage
-----
``python -m hhsa.eval.wave1_quality_check --model-root <dir> --checkpoint <indexer.pt>
--out runs/wave1_quality/qc_s42.json``
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shlex
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.hierarchical_indexer import build_layer_search_schedule
from hhsa.core.indexer import IndexerBank
from hhsa.core.phase5_reuse import Phase5Config, Phase5ReuseBackend
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.eval.nll import compute_document_nll, paired_bootstrap_ci
from hhsa.eval.retrieval import build_passkey_prompt_tokens, score_retrieval_exact_match
from hhsa.utils.device import empty_cache, get_device, get_environment_info, set_seed
from hhsa.utils.run_log import hash_file_sha256

# ---------------------------------------------------------------------------
# Frozen defaults (the accepted Phase 5 / Wave 1 conditions)
# ---------------------------------------------------------------------------

DEFAULT_EVAL_DIR = Path("data/eval_corpus_v1")
DEFAULT_LENGTHS: tuple[int, ...] = (4096, 8192, 16384)
DEFAULT_MAX_DOCS = 16
# The accepted Phase 5 Gate-5 `p5_selective_reuse_g4` direct-reuse layers on Qwen3-0.6B.
DEFAULT_REUSE_LAYERS: tuple[int, ...] = (1, 5, 7, 9, 10, 13, 14, 15, 17, 19, 21, 22, 23, 27)
DEFAULT_QUERY_CHUNK = 256
DEFAULT_SEED = 42
DEFAULT_DEPTHS: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)
DEFAULT_RETRIEVAL_SEEDS: tuple[int, ...] = (42, 43, 44)
DEFAULT_MAX_NEW_TOKENS = 16
DEFAULT_BOOTSTRAP_RESAMPLES = 1000
DEFAULT_LM_HEAD_CHUNK = 512
DEFAULT_TOKEN_BUDGET = 512
DEFAULT_CANDIDATE_BUDGET = 2048
DEFAULT_GROUP_SIZE = 4
DEFAULT_WARMUP_FULL_LAYERS = 0
DEFAULT_MANDATORY_SINK_BLOCKS = 1

# Pre-registered parity thresholds (never rewritten after seeing results).
NLL_PARITY_VS_LEGACY_P5 = 0.001
MAX_DELTA_NLL_VS_DENSE = 0.03
MIN_DELTA_EM_VS_DENSE = -0.02

INDEXER_DTYPES: tuple[str, ...] = ("float32", "bfloat16")
_INDEXER_TORCH_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}
MODEL_DTYPES: tuple[str, ...] = ("auto", "bfloat16", "float32")

DENSE_ARM = "dense"
LEGACY_ARM = "p5_legacy_fp32"

_PPL_GUARD = 50.0


# ---------------------------------------------------------------------------
# Arm definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmSpec:
    """One controlled runtime arm; exactly the Wave 1 flags may differ between arms."""

    name: str
    uses_indexer: bool = True
    fast_runtime: bool = False
    strict_validation: bool = True
    prefill_mode: str = "sparse"
    indexer_dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.indexer_dtype not in INDEXER_DTYPES:
            raise ValueError(
                f"indexer_dtype must be one of {INDEXER_DTYPES}, got {self.indexer_dtype!r}"
            )
        if self.prefill_mode not in ("sparse", "dense_sdpa"):
            raise ValueError(
                f"prefill_mode must be 'sparse' or 'dense_sdpa', got {self.prefill_mode!r}"
            )

    def phase5_config(
        self,
        *,
        token_budget: int,
        candidate_budget: int,
        group_size: int,
        warmup_full_layers: int,
        mandatory_sink_blocks: int,
        reuse_layers: Sequence[int],
    ) -> Phase5Config:
        """Build the Phase 5 config for this arm (accepted schedule + arm-specific flags)."""
        if not self.uses_indexer:
            raise ValueError(f"{self.name!r} does not run the Phase 5 backend")
        overrides = {int(layer): "reuse" for layer in reuse_layers}
        config = Phase5Config(
            group_size=int(group_size),
            candidate_budget=int(candidate_budget),
            token_budget=int(token_budget),
            warmup_full_layers=int(warmup_full_layers),
            mandatory_sink_blocks=int(mandatory_sink_blocks),
            default_follower_mode="reindex",
            layer_mode_overrides=overrides or None,
            fast_runtime=bool(self.fast_runtime),
            strict_validation=bool(self.strict_validation),
            prefill_mode=str(self.prefill_mode),
        )
        config.validate()
        return config

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "uses_indexer": self.uses_indexer,
            "fast_runtime": self.fast_runtime,
            "strict_validation": self.strict_validation,
            "prefill_mode": self.prefill_mode,
            "indexer_dtype": self.indexer_dtype,
        }


ARM_ORDER: tuple[str, ...] = (
    DENSE_ARM,
    LEGACY_ARM,
    "p5_fast_fp32",
    "p5_fast_bf16",
    "p5_fast_hybrid_fp32",
    "p5_fast_hybrid_bf16",
)

ARM_SPECS: dict[str, ArmSpec] = {
    DENSE_ARM: ArmSpec(name=DENSE_ARM, uses_indexer=False),
    LEGACY_ARM: ArmSpec(name=LEGACY_ARM),
    "p5_fast_fp32": ArmSpec(
        name="p5_fast_fp32", fast_runtime=True, strict_validation=False
    ),
    "p5_fast_bf16": ArmSpec(
        name="p5_fast_bf16",
        fast_runtime=True,
        strict_validation=False,
        indexer_dtype="bfloat16",
    ),
    "p5_fast_hybrid_fp32": ArmSpec(
        name="p5_fast_hybrid_fp32",
        fast_runtime=True,
        strict_validation=False,
        prefill_mode="dense_sdpa",
    ),
    "p5_fast_hybrid_bf16": ArmSpec(
        name="p5_fast_hybrid_bf16",
        fast_runtime=True,
        strict_validation=False,
        prefill_mode="dense_sdpa",
        indexer_dtype="bfloat16",
    ),
}


# ---------------------------------------------------------------------------
# CLI value parsing
# ---------------------------------------------------------------------------


def parse_lengths(raw: str | Sequence[int] | None) -> list[int]:
    """Parse ``"4096,8192"`` or a sequence into validated, order-preserving lengths."""
    if raw is None:
        return list(DEFAULT_LENGTHS)
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        if not parts:
            raise ValueError("--lengths must list at least one context length")
        try:
            values = [int(part) for part in parts]
        except ValueError as exc:
            raise ValueError(f"invalid --lengths value {raw!r}: {exc}") from exc
    else:
        values = [int(value) for value in raw]
    lengths: list[int] = []
    for length in values:
        if length < 2:
            raise ValueError(f"length must be >= 2 for next-token NLL, got {length}")
        if length not in lengths:
            lengths.append(length)
    if not lengths:
        raise ValueError("--lengths must list at least one context length")
    return lengths


def parse_reuse_layers(raw: str | Sequence[int] | None) -> list[int]:
    """Parse a comma-separated or sequence layer list for Phase 5 direct reuse."""
    if raw is None:
        return list(DEFAULT_REUSE_LAYERS)
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        if not parts:
            return []
        try:
            values = [int(part) for part in parts]
        except ValueError as exc:
            raise ValueError(f"invalid --reuse-layers value {raw!r}: {exc}") from exc
    else:
        values = [int(value) for value in raw]
    layers: list[int] = []
    for layer in values:
        if layer < 0:
            raise ValueError(f"reuse layer indices must be non-negative, got {layer}")
        if layer not in layers:
            layers.append(layer)
    return layers


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def perplexity(nll: float) -> float | None:
    """``exp(nll)`` with an explicit guard; ``None`` instead of a non-finite report value."""
    value = float(nll)
    if not math.isfinite(value) or value > _PPL_GUARD:
        return None
    return float(math.exp(value))


def indexer_param_bytes(bank: IndexerBank) -> int:
    """Exact bytes of the Indexer parameters plus persistent buffers for the bank's dtype."""
    total = sum(int(p.numel() * p.element_size()) for p in bank.parameters())
    total += sum(int(b.numel() * b.element_size()) for b in bank.buffers())
    return int(total)


def indexer_param_count(bank: IndexerBank) -> int:
    return int(sum(p.numel() for p in bank.parameters()))


def indexer_kv_bytes_per_token(bank: IndexerBank) -> float:
    """Indexer key bytes per token at the bank's own dtype (J3 halves this too)."""
    dtype = next((p.dtype for p in bank.parameters()), torch.float32)
    return float(bank.kv_bytes_per_token(dtype))


def nll_within_dense_tolerance(delta: dict[str, Any] | None) -> bool | None:
    """One-sided ``delta_nll_vs_dense <= 0.03`` degradation gate (improvements pass)."""
    return _nll_within(delta, MAX_DELTA_NLL_VS_DENSE, absolute=False)


def nll_matches_legacy_p5(delta: dict[str, Any] | None) -> bool | None:
    """``|delta_nll_vs_legacy_p5| <= 0.001`` for every measured NLL delta basis."""
    return _nll_within(delta, NLL_PARITY_VS_LEGACY_P5, absolute=True)


def _nll_within(
    delta: dict[str, Any] | None, threshold: float, *, absolute: bool
) -> bool | None:
    if not delta:
        return None
    values = [delta.get("mean"), delta.get("token_weighted")]
    measured = [float(v) for v in values if _finite(v)]
    if not measured:
        return None
    if absolute:
        return all(abs(value) <= float(threshold) for value in measured)
    return all(float(value) <= float(threshold) for value in measured)


def em_within_dense_tolerance(delta: dict[str, Any] | None) -> bool | None:
    """``delta_em_vs_dense >= -0.02`` in exact-match fraction units (not percentage points)."""
    if not delta or not _finite(delta.get("mean")):
        return None
    return bool(float(delta["mean"]) >= MIN_DELTA_EM_VS_DENSE)


def _stats_diff(after: dict[str, int], before: dict[str, int]) -> dict[str, int]:
    return {key: int(after.get(key, 0)) - int(before.get(key, 0)) for key in after}


def _stats_sum(total: dict[str, int], part: dict[str, int]) -> None:
    for key, value in part.items():
        total[key] = int(total.get(key, 0)) + int(value)


_RUNTIME_KEYS: tuple[str, ...] = (
    "indexer_attention_calls",
    "fast_forward_calls",
    "dense_prefill_calls",
    "sparse_fast_calls",
    "general_forward_calls",
)


def _zero_runtime() -> dict[str, int]:
    return {key: 0 for key in _RUNTIME_KEYS}


# ---------------------------------------------------------------------------
# Wave 1 dispatch accounting backend
# ---------------------------------------------------------------------------


@dataclass
class RuntimeCounters:
    """Counts how the Phase 5 backend dispatched each attention call.

    ``fast_forward_calls`` counts ``_forward_fast`` entries; ``dense_prefill_calls`` counts the
    K-1 hybrid Prefill substitutions inside them; the remainder is the sparse fast path.
    ``general_forward_calls`` is the legacy general path (total minus fast).
    """

    indexer_attention_calls: int = 0
    fast_forward_calls: int = 0
    dense_prefill_calls: int = 0

    def to_dict(self) -> dict[str, int]:
        fast = int(self.fast_forward_calls)
        dense = int(self.dense_prefill_calls)
        return {
            "indexer_attention_calls": int(self.indexer_attention_calls),
            "fast_forward_calls": fast,
            "dense_prefill_calls": dense,
            "sparse_fast_calls": fast - dense,
            "general_forward_calls": int(self.indexer_attention_calls) - fast,
        }


class CountingPhase5Backend(Phase5ReuseBackend):
    """``Phase5ReuseBackend`` that records which Wave 1 branch handled each layer call.

    The counters are observational only: every call is forwarded unchanged to the parent
    implementation, so enabling them cannot alter numerics.
    """

    def __init__(self, indexer_bank: IndexerBank, config: Phase5Config, **kwargs: Any) -> None:
        super().__init__(indexer_bank, config, **kwargs)
        self.counters = RuntimeCounters()

    def reset_counters(self) -> None:
        self.counters = RuntimeCounters()

    def snapshot(self) -> dict[str, int]:
        return self.counters.to_dict()

    def __call__(
        self,
        inputs: Any,
        query_chunk_size: int | None = None,
        observer: Any = None,
    ) -> Any:
        if self.indexer_bank.has_layer(int(inputs.layer_idx)):
            self.counters.indexer_attention_calls += 1
        return super().__call__(inputs, query_chunk_size=query_chunk_size, observer=observer)

    def _forward_fast(self, inputs: Any, **kwargs: Any) -> Any:
        self.counters.fast_forward_calls += 1
        return super()._forward_fast(inputs, **kwargs)

    def _forward_dense_prefill(self, inputs: Any) -> Any:
        self.counters.dense_prefill_calls += 1
        return super()._forward_dense_prefill(inputs)


# ---------------------------------------------------------------------------
# Controlled inputs: eligible documents and Passkey trials
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DocumentSet:
    """The exact documents (already truncated to ``length`` tokens) every arm must score."""

    length: int
    doc_ids: tuple[str, ...]
    token_ids: tuple[torch.LongTensor, ...]

    @property
    def num_docs(self) -> int:
        return len(self.doc_ids)

    @property
    def eval_tokens(self) -> int:
        return int(sum(max(0, int(t.numel()) - 1) for t in self.token_ids))

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update(json.dumps([self.length, list(self.doc_ids)]).encode("utf-8"))
        for tensor in self.token_ids:
            digest.update(np.asarray(tensor.tolist(), dtype=np.int64).tobytes())
        return digest.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "length": int(self.length),
            "num_docs": self.num_docs,
            "doc_ids": list(self.doc_ids),
            "eval_tokens": self.eval_tokens,
            "fingerprint_sha256": self.fingerprint(),
        }


def prepare_document_sets(
    tokenizer: Any,
    docs: Sequence[dict[str, Any]],
    lengths: Sequence[int],
    max_docs: int,
) -> tuple[dict[str, DocumentSet], list[int]]:
    """Select the first ``max_docs`` documents reaching each length, in file order.

    Every arm scores exactly these token sequences, so the comparison is paired by construction.
    Lengths with no eligible document are reported back to the caller instead of being silently
    dropped mid-run.
    """
    encoded: list[tuple[int, dict[str, Any], list[int]]] = []
    for index, doc in enumerate(docs):
        text = doc.get("text")
        if not isinstance(text, str) or not text:
            continue
        ids = [int(token) for token in tokenizer.encode(text, add_special_tokens=False)]
        encoded.append((index, doc, ids))
    if not encoded:
        raise ValueError("The selected corpus split contains no non-empty text documents")

    document_sets: dict[str, DocumentSet] = {}
    skipped: list[int] = []
    for length in lengths:
        eligible = [
            (index, doc, ids) for index, doc, ids in encoded if len(ids) >= int(length)
        ][: int(max_docs)]
        if not eligible:
            skipped.append(int(length))
            continue
        document_sets[str(int(length))] = DocumentSet(
            length=int(length),
            doc_ids=tuple(
                str(doc.get("doc_id", f"doc_{index:04d}")) for index, doc, _ in eligible
            ),
            token_ids=tuple(
                torch.tensor(ids[: int(length)], dtype=torch.long) for _, _, ids in eligible
            ),
        )
    if not document_sets:
        raise ValueError(
            f"No document reaches any requested length {list(lengths)}; "
            "the quality check would report nothing"
        )
    return document_sets, skipped


def build_passkey_trials(
    tokenizer: Any,
    docs: Sequence[dict[str, Any]],
    *,
    length: int,
    depths: Sequence[float],
    seeds: Sequence[int],
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    """Build the deterministic S-NIAH trials every arm must answer, once per length."""
    haystack = [str(d["text"]) for d in docs if d.get("domain") == "en"] or [
        str(d["text"]) for d in docs
    ]
    if not haystack:
        raise ValueError("Passkey trials require at least one non-empty haystack document")
    trials: list[dict[str, Any]] = []
    for seed in seeds:
        rng = random.Random(int(seed) + int(length))
        shuffled = list(haystack)
        rng.shuffle(shuffled)
        for depth_index, depth in enumerate(depths):
            key_id = f"K{int(seed)}_{depth_index}"
            magic = f"{rng.randint(100000, 999999)}"
            rotated = shuffled[depth_index:] + shuffled[:depth_index]
            ids, expected = build_passkey_prompt_tokens(
                tokenizer,
                rotated,
                target_tokens=int(length),
                depth=float(depth),
                key_id=key_id,
                magic_number=magic,
                reserve_answer_tokens=int(max_new_tokens) + 16,
            )
            trials.append(
                {
                    "trial_key": f"s{int(seed)}_d{depth_index}",
                    "seed": int(seed),
                    "depth": float(depth),
                    "depth_index": int(depth_index),
                    "key_id": key_id,
                    "expected": str(expected),
                    "ids": [int(token) for token in ids],
                }
            )
    return trials


def trials_fingerprint(trials: Sequence[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for trial in trials:
        meta = [trial["seed"], f"{float(trial['depth']):.6f}", trial["expected"], len(trial["ids"])]
        digest.update(json.dumps(meta).encode("utf-8"))
        digest.update(np.asarray(trial["ids"], dtype=np.int64).tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Greedy Passkey decoding
# ---------------------------------------------------------------------------


@torch.no_grad()
def greedy_generate(
    model: nn.Module,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int,
    stop_ids: Sequence[int] = (),
    device: torch.device,
    backend: CountingPhase5Backend | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Deterministic greedy continuation of ``prompt_ids``; returns ``(tokens, runtime)``.

    The first forward is the Prefill (``Tq == Tk``), every later forward is a one-token Decode,
    which is exactly the regime the K-1 hybrid arm must keep sparse.
    """
    stop = {int(token) for token in stop_ids}
    cache = DynamicCache()
    if backend is not None:
        backend.reset_counters()
    prompt = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    # `logits_to_keep=1` avoids materializing `[1, T, V]` logits for long Prefills.
    logits = model(
        input_ids=prompt, cache=cache, use_cache=True, logits_to_keep=1
    ).logits[:, -1, :]
    prefill_stats = backend.snapshot() if backend is not None else None
    generated: list[int] = []
    decode_forwards = 0
    for step in range(int(max_new_tokens)):
        token = int(torch.argmax(logits, dim=-1).item())
        if token in stop:
            break
        generated.append(token)
        if step + 1 >= int(max_new_tokens):
            break
        next_ids = torch.tensor([[token]], dtype=torch.long, device=device)
        logits = model(
            input_ids=next_ids, cache=cache, use_cache=True, logits_to_keep=1
        ).logits[:, -1, :]
        decode_forwards += 1
    runtime: dict[str, Any] = {
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(generated),
        "decode_forwards": decode_forwards,
        "prefill": prefill_stats,
        "decode": (
            _stats_diff(backend.snapshot(), prefill_stats)
            if backend is not None and prefill_stats is not None
            else None
        ),
    }
    return generated, runtime


# ---------------------------------------------------------------------------
# Paired delta blocks
# ---------------------------------------------------------------------------


def _nll_delta_block(
    candidate: dict[str, Any],
    reference: dict[str, Any],
    *,
    reference_name: str,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Paired per-document NLL delta with a percentile bootstrap 95% CI."""
    ref_nll = dict(zip(reference["doc_ids"], reference["nlls"]))
    cand_values: list[float] = []
    ref_values: list[float] = []
    tokens: list[int] = []
    for doc_id, nll, count in zip(candidate["doc_ids"], candidate["nlls"], candidate["tokens"]):
        if doc_id not in ref_nll:
            continue
        cand_values.append(float(nll))
        ref_values.append(float(ref_nll[doc_id]))
        tokens.append(int(count))
    if not cand_values:
        return {
            "reference": reference_name,
            "unit": "document",
            "n_docs": 0,
            "mean": None,
            "ci_95": None,
            "token_weighted": None,
        }
    mean, low, high = paired_bootstrap_ci(
        cand_values, ref_values, n_resamples=int(resamples), seed=int(seed)
    )
    total_tokens = sum(tokens)
    cand_sum = math.fsum(value * count for value, count in zip(cand_values, tokens))
    ref_sum = math.fsum(value * count for value, count in zip(ref_values, tokens))
    token_weighted = (
        (cand_sum - ref_sum) / total_tokens if total_tokens > 0 else float(mean)
    )
    return {
        "reference": reference_name,
        "unit": "document",
        "n_docs": len(cand_values),
        "mean": float(mean),
        "ci_95": [float(low), float(high)],
        "token_weighted": float(token_weighted),
    }


def _em_delta_block(
    candidate: Sequence[dict[str, Any]],
    reference: Sequence[dict[str, Any]],
    *,
    reference_name: str,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Paired per-trial exact-match delta (fraction units) with a bootstrap 95% CI."""
    ref = {trial["trial_key"]: bool(trial["exact_match"]) for trial in reference}
    pairs = [
        (int(bool(trial["exact_match"])) - int(ref[trial["trial_key"]]), int(trial["seed"]))
        for trial in candidate
        if trial["trial_key"] in ref
    ]
    if not pairs:
        return {
            "reference": reference_name,
            "unit": "trial",
            "n_trials": 0,
            "mean": None,
            "ci_95": None,
            "seed_clusters": 0,
        }
    deltas = [float(value) for value, _ in pairs]
    _, low, high = paired_bootstrap_ci(deltas, n_resamples=int(resamples), seed=int(seed))
    return {
        "reference": reference_name,
        "unit": "trial",
        "n_trials": len(deltas),
        "mean": float(math.fsum(deltas) / len(deltas)),
        "ci_95": [float(low), float(high)],
        "seed_clusters": len({seed_value for _, seed_value in pairs}),
    }


def _retrieval_summary(
    trials: Sequence[dict[str, Any]],
    *,
    depths: Sequence[float],
    seeds: Sequence[int],
) -> dict[str, Any]:
    num_trials = len(trials)
    correct = sum(1 for trial in trials if trial["exact_match"])
    by_depth: dict[str, Any] = {}
    for depth in depths:
        subset = [trial for trial in trials if float(trial["depth"]) == float(depth)]
        hits = sum(1 for trial in subset if trial["exact_match"])
        by_depth[f"{float(depth):.1f}"] = {
            "trials": len(subset),
            "correct": hits,
            "em": (hits / len(subset)) if subset else None,
        }
    by_seed: dict[str, Any] = {}
    for seed in seeds:
        subset = [trial for trial in trials if int(trial["seed"]) == int(seed)]
        hits = sum(1 for trial in subset if trial["exact_match"])
        by_seed[str(int(seed))] = {
            "trials": len(subset),
            "correct": hits,
            "em": (hits / len(subset)) if subset else None,
        }
    return {
        "status": "measured" if num_trials else "no_trials",
        "num_trials": num_trials,
        "exact_matches": int(correct),
        "em": (correct / num_trials) if num_trials else None,
        "by_depth": by_depth,
        "by_seed": by_seed,
    }


# ---------------------------------------------------------------------------
# Per-length evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_length(
    *,
    arm: str,
    model: nn.Module,
    tokenizer: Any,
    document_set: DocumentSet,
    trials: Sequence[dict[str, Any]] | None,
    depths: Sequence[float],
    seeds: Sequence[int],
    backend: CountingPhase5Backend | None,
    adapter: Qwen3Adapter | None,
    device: torch.device,
    max_new_tokens: int,
    lm_head_chunk: int,
    bootstrap_resamples: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate one arm at one length; returns ``(report_row, raw_pairs)``."""
    length = int(document_set.length)
    started = time.perf_counter()
    doc_records: list[dict[str, Any]] = []
    doc_ids: list[str] = []
    nlls: list[float] = []
    token_counts: list[int] = []
    if backend is not None:
        backend.reset_counters()
    for doc_id, token_ids in zip(document_set.doc_ids, document_set.token_ids):
        nll, count = compute_document_nll(
            model,
            token_ids.unsqueeze(0).to(device),
            lm_head_chunk_size=int(lm_head_chunk),
        )
        if not math.isfinite(float(nll)):
            raise RuntimeError(
                f"Non-finite NLL for arm {arm!r} at length {length} on document {doc_id!r}"
            )
        doc_ids.append(str(doc_id))
        nlls.append(float(nll))
        token_counts.append(int(count))
        doc_records.append({"doc_id": str(doc_id), "nll": float(nll), "tokens": int(count)})
    nll_runtime = backend.snapshot() if backend is not None else None

    total_tokens = sum(token_counts)
    token_weighted = (
        math.fsum(value * count for value, count in zip(nlls, token_counts)) / total_tokens
        if total_tokens > 0
        else float("nan")
    )
    doc_mean, doc_low, doc_high = paired_bootstrap_ci(
        nlls, n_resamples=int(bootstrap_resamples), seed=int(seed)
    )

    retrieval: dict[str, Any] = {
        "status": "skipped" if trials is None else "measured",
        "num_trials": 0,
        "exact_matches": 0,
        "em": None,
        "by_depth": {},
        "by_seed": {},
        "delta_em_vs_dense": None,
        "delta_em_vs_legacy_p5": None,
        "identifiable": None,
        "trials": [],
        "decode_forwards_total": 0,
        "runtime": {"prefill": None, "decode": None},
    }
    if trials is not None:
        trial_records: list[dict[str, Any]] = []
        prefill_total = _zero_runtime()
        decode_total = _zero_runtime()
        decode_forwards_total = 0
        stop_ids = _eos_ids(tokenizer)
        for trial in trials:
            request_id = f"wave1qc:{arm}:n{length}:{trial['trial_key']}"
            context = (
                adapter.request_context(request_id=request_id)
                if adapter is not None
                else nullcontext()
            )
            with context:
                generated, runtime = greedy_generate(
                    model,
                    trial["ids"],
                    max_new_tokens=int(max_new_tokens),
                    stop_ids=stop_ids,
                    device=device,
                    backend=backend,
                )
            text = tokenizer.decode(generated, skip_special_tokens=True)
            trial_records.append(
                {
                    "trial_key": trial["trial_key"],
                    "seed": int(trial["seed"]),
                    "depth": float(trial["depth"]),
                    "expected": trial["expected"],
                    "predicted_ids": [int(token) for token in generated],
                    "predicted_text": str(text),
                    "exact_match": bool(score_retrieval_exact_match(text, trial["expected"])),
                    "prompt_tokens": int(runtime["prompt_tokens"]),
                    "generated_tokens": int(runtime["generated_tokens"]),
                    "decode_forwards": int(runtime["decode_forwards"]),
                }
            )
            if runtime["prefill"] is not None:
                _stats_sum(prefill_total, runtime["prefill"])
            if runtime["decode"] is not None:
                _stats_sum(decode_total, runtime["decode"])
            decode_forwards_total += int(runtime["decode_forwards"])
        retrieval = {
            **_retrieval_summary(trial_records, depths=depths, seeds=seeds),
            "delta_em_vs_dense": None,
            "delta_em_vs_legacy_p5": None,
            "identifiable": None,
            "trials": trial_records,
            "decode_forwards_total": int(decode_forwards_total),
            "runtime": {
                "prefill": prefill_total if backend is not None else None,
                "decode": decode_total if backend is not None else None,
            },
        }

    row: dict[str, Any] = {
        "arm": arm,
        "length": length,
        "status": "measured",
        "num_docs": len(doc_ids),
        "eval_tokens": total_tokens,
        "token_weighted_nll": float(token_weighted),
        "doc_mean_nll": float(doc_mean),
        "nll_ci_95": [float(doc_low), float(doc_high)],
        "ppl": perplexity(token_weighted),
        "documents": doc_records,
        "delta_nll_vs_dense": None,
        "delta_nll_vs_legacy_p5": None,
        "retrieval": retrieval,
        "runtime": {"nll": nll_runtime},
        "parity_flags": {
            "nll_matches_legacy_p5": None,
            "nll_within_dense_tolerance": None,
            "em_within_dense_tolerance": None,
        },
        "elapsed_s": float(time.perf_counter() - started),
    }
    raw = {
        "length": length,
        "doc_ids": doc_ids,
        "nlls": nlls,
        "tokens": token_counts,
    }
    return row, raw


def _eos_ids(tokenizer: Any) -> list[int]:
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        return []
    if isinstance(eos, int):
        return [int(eos)]
    return [int(value) for value in eos]


# ---------------------------------------------------------------------------
# Per-arm evaluation
# ---------------------------------------------------------------------------


def evaluate_arm(
    *,
    spec: ArmSpec,
    master_bank: IndexerBank | None,
    model: nn.Module,
    tokenizer: Any,
    document_sets: dict[str, DocumentSet],
    passkey_sets: dict[str, list[dict[str, Any]]] | None,
    reuse_layers: Sequence[int],
    depths: Sequence[float],
    retrieval_seeds: Sequence[int],
    query_chunk: int,
    device: torch.device,
    max_new_tokens: int,
    lm_head_chunk: int,
    bootstrap_resamples: int,
    seed: int,
    token_budget: int,
    candidate_budget: int,
    group_size: int,
    warmup_full_layers: int,
    mandatory_sink_blocks: int,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Instantiate the arm's backend once, evaluate every length, then restore the model."""
    bank: IndexerBank | None = None
    backend: CountingPhase5Backend | None = None
    adapter: Qwen3Adapter | None = None
    param_bytes = 0
    param_count = 0
    kv_bytes_per_token: float | None = None
    try:
        if spec.uses_indexer:
            if master_bank is None:
                raise ValueError(f"arm {spec.name!r} requires an Indexer checkpoint")
            # A pristine FP32 master is copied per arm so casting to BF16 can never leak
            # precision loss into a later FP32 arm, whatever the arm order is.
            bank = copy.deepcopy(master_bank).to(
                device=device, dtype=_INDEXER_TORCH_DTYPES[spec.indexer_dtype]
            )
            bank.eval()
            for parameter in bank.parameters():
                parameter.requires_grad_(False)
            config = spec.phase5_config(
                token_budget=token_budget,
                candidate_budget=candidate_budget,
                group_size=group_size,
                warmup_full_layers=warmup_full_layers,
                mandatory_sink_blocks=mandatory_sink_blocks,
                reuse_layers=reuse_layers,
            )
            backend = CountingPhase5Backend(bank, config)
            adapter = Qwen3Adapter(
                query_chunk_size=int(query_chunk),
                attention_backend=backend,
                strict_validation=bool(spec.strict_validation),
            )
            adapter.install(model)
            param_bytes = indexer_param_bytes(bank)
            param_count = indexer_param_count(bank)
            kv_bytes_per_token = float(indexer_kv_bytes_per_token(bank))

        rows: dict[str, dict[str, Any]] = {}
        raw: dict[str, dict[str, Any]] = {}
        for length_key, document_set in document_sets.items():
            trials = None
            if passkey_sets is not None:
                trials = passkey_sets.get(length_key, [])
            row, length_raw = evaluate_length(
                arm=spec.name,
                model=model,
                tokenizer=tokenizer,
                document_set=document_set,
                trials=trials,
                depths=depths,
                seeds=retrieval_seeds,
                backend=backend,
                adapter=adapter,
                device=device,
                max_new_tokens=max_new_tokens,
                lm_head_chunk=lm_head_chunk,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            )
            row["indexer_param_bytes"] = int(param_bytes)
            row["indexer_param_count"] = int(param_count)
            row["indexer_kv_bytes_per_token"] = kv_bytes_per_token
            rows[length_key] = row
            raw[length_key] = length_raw
            print(
                f"[Wave1 QC] {spec.name} N={length_key}: "
                f"NLL={float(row['token_weighted_nll']):.6f} "
                f"EM={row['retrieval'].get('em')} "
                f"nll_dispatch[{_dispatch_repr(row)}]",
                flush=True,
            )
    finally:
        if adapter is not None:
            adapter.uninstall(model)
        empty_cache(device)

    block = {
        "spec": spec.to_dict(),
        "status": "complete",
        "indexer_param_bytes": int(param_bytes),
        "indexer_param_count": int(param_count),
        "indexer_kv_bytes_per_token": kv_bytes_per_token,
        "query_chunk": int(query_chunk),
        "by_length": rows,
    }
    return block, raw


def _dispatch_repr(row: dict[str, Any]) -> str:
    """One-line dispatcher summary for the console log (``n/a`` without a Phase 5 backend)."""
    nll_stats = row.get("runtime", {}).get("nll")
    if not nll_stats:
        return "n/a"
    return (
        f"prefill_dense={nll_stats['dense_prefill_calls']}, "
        f"sparse_fast={nll_stats['sparse_fast_calls']}, "
        f"legacy_general={nll_stats['general_forward_calls']}"
    )


# ---------------------------------------------------------------------------
# Derived deltas, parity flags, and per-arm summaries
# ---------------------------------------------------------------------------


def _parity_flags(
    arm: str,
    row: dict[str, Any],
) -> dict[str, bool | None]:
    """Pre-registered parity flags for one arm/length row (``None`` when unmeasured)."""
    flags: dict[str, bool | None] = {
        "nll_matches_legacy_p5": None,
        "nll_within_dense_tolerance": None,
        "em_within_dense_tolerance": None,
    }
    spec = ARM_SPECS.get(arm)
    if spec is None or not spec.uses_indexer or row.get("status") != "measured":
        return flags
    flags["nll_within_dense_tolerance"] = nll_within_dense_tolerance(
        row.get("delta_nll_vs_dense")
    )
    if arm == "p5_fast_fp32":
        flags["nll_matches_legacy_p5"] = nll_matches_legacy_p5(
            row.get("delta_nll_vs_legacy_p5")
        )
    retrieval = row.get("retrieval") or {}
    if retrieval["identifiable"] is True:
        flags["em_within_dense_tolerance"] = em_within_dense_tolerance(
            retrieval.get("delta_em_vs_dense")
        )
    return flags


def derive_report(
    report: dict[str, Any],
    raw: dict[str, dict[str, dict[str, Any]]],
    *,
    bootstrap_resamples: int,
    seed: int,
) -> None:
    """Recompute every delta, flag, and summary from the raw per-arm pairs (idempotent)."""
    dense_raw = raw.get(DENSE_ARM, {})
    legacy_raw = raw.get(LEGACY_ARM, {})
    for arm, by_length in raw.items():
        block = report["arms"][arm]
        for length_key, length_raw in by_length.items():
            row = block["by_length"][length_key]
            dense_ref = dense_raw.get(length_key)
            legacy_ref = legacy_raw.get(length_key)
            if dense_ref is not None:
                row["delta_nll_vs_dense"] = _nll_delta_block(
                    length_raw,
                    dense_ref,
                    reference_name=DENSE_ARM,
                    resamples=bootstrap_resamples,
                    seed=seed,
                )
            if legacy_ref is not None:
                row["delta_nll_vs_legacy_p5"] = _nll_delta_block(
                    length_raw,
                    legacy_ref,
                    reference_name=LEGACY_ARM,
                    resamples=bootstrap_resamples,
                    seed=seed,
                )
            retrieval = row.get("retrieval") or {}
            if retrieval.get("status") == "measured":
                dense_trials = _trial_records(report, DENSE_ARM, length_key)
                if dense_trials:
                    retrieval["delta_em_vs_dense"] = _em_delta_block(
                        retrieval["trials"],
                        dense_trials,
                        reference_name=DENSE_ARM,
                        resamples=bootstrap_resamples,
                        seed=seed,
                    )
                    # AGENTS.md Section 13: a task the Dense arm cannot solve is
                    # unidentifiable, never a silent parity pass.
                    retrieval["identifiable"] = any(
                        bool(trial["exact_match"]) for trial in dense_trials
                    )
                legacy_trials = _trial_records(report, LEGACY_ARM, length_key)
                if legacy_trials:
                    retrieval["delta_em_vs_legacy_p5"] = _em_delta_block(
                        retrieval["trials"],
                        legacy_trials,
                        reference_name=LEGACY_ARM,
                        resamples=bootstrap_resamples,
                        seed=seed,
                    )
            row["parity_flags"] = _parity_flags(arm, row)
        report["summary"][arm] = arm_summary(arm, block["by_length"])


def _trial_records(report: dict[str, Any], arm: str, length_key: str) -> list[dict[str, Any]]:
    block = report["arms"].get(arm)
    if not block:
        return []
    row = block["by_length"].get(length_key)
    if not row:
        return []
    return list((row.get("retrieval") or {}).get("trials") or [])


def _all_measured(flags: Sequence[bool | None]) -> bool | None:
    if False in flags:
        return False
    if not flags or None in flags:
        return None
    return True


def arm_summary(arm: str, rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one arm's per-length rows into the arm-level parity verdict."""
    measured = {key: row for key, row in rows.items() if row.get("status") == "measured"}
    names = []
    if arm != DENSE_ARM:
        names.extend(("nll_within_dense_tolerance", "em_within_dense_tolerance"))
        if arm == "p5_fast_fp32":
            names.append("nll_matches_legacy_p5")
    aggregate = {
        name: _all_measured([row["parity_flags"][name] for row in measured.values()])
        for name in names
    }
    delta_dense = [
        float(row["delta_nll_vs_dense"]["mean"])
        for row in measured.values()
        if _finite((row.get("delta_nll_vs_dense") or {}).get("mean"))
    ]
    delta_legacy = [
        float(row["delta_nll_vs_legacy_p5"]["mean"])
        for row in measured.values()
        if _finite((row.get("delta_nll_vs_legacy_p5") or {}).get("mean"))
    ]
    delta_em = [
        float(row["retrieval"]["delta_em_vs_dense"]["mean"])
        for row in measured.values()
        if _finite(((row.get("retrieval") or {}).get("delta_em_vs_dense") or {}).get("mean"))
    ]
    return {
        "arm": arm,
        "status": "complete" if measured else "no_lengths_measured",
        "lengths_measured": sorted(measured, key=int),
        "parity_flags": aggregate,
        "quality_parity": _all_measured(list(aggregate.values())),
        "worst_delta_nll_vs_dense": max(delta_dense) if delta_dense else None,
        "max_abs_delta_nll_vs_legacy_p5": (
            max(abs(value) for value in delta_legacy) if delta_legacy else None
        ),
        "min_delta_em_vs_dense": min(delta_em) if delta_em else None,
        "retrieval_identifiable": _all_measured(
            [row["retrieval"]["identifiable"] for row in measured.values()]
        ),
        "non_claim": "quality parity only; no latency, memory, or speedup claim",
    }


# ---------------------------------------------------------------------------
# Artifact writing
# ---------------------------------------------------------------------------


def write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    """Write ``payload`` so a killed run never leaves a truncated JSON artifact behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return path


# ---------------------------------------------------------------------------
# Public runner
# ---------------------------------------------------------------------------


def run_quality_check(
    *,
    out: Path,
    model_root: Path | None = None,
    checkpoint: Path | None = None,
    eval_dir: Path = DEFAULT_EVAL_DIR,
    split: str = "dev",
    lengths: str | Sequence[int] | None = None,
    max_docs: int = DEFAULT_MAX_DOCS,
    reuse_layers: str | Sequence[int] | None = DEFAULT_REUSE_LAYERS,
    query_chunk: int = DEFAULT_QUERY_CHUNK,
    seed: int = DEFAULT_SEED,
    skip_retrieval: bool = False,
    arms: Sequence[str] | None = None,
    depths: Sequence[float] = DEFAULT_DEPTHS,
    retrieval_seeds: Sequence[int] = DEFAULT_RETRIEVAL_SEEDS,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    lm_head_chunk: int = DEFAULT_LM_HEAD_CHUNK,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
    group_size: int = DEFAULT_GROUP_SIZE,
    warmup_full_layers: int = DEFAULT_WARMUP_FULL_LAYERS,
    mandatory_sink_blocks: int = DEFAULT_MANDATORY_SINK_BLOCKS,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    model: nn.Module | None = None,
    tokenizer: Any | None = None,
    indexer_bank: IndexerBank | None = None,
    command: str | None = None,
    on_arm_complete: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    """Run the six-arm Wave 1 quality-parity check and return the written report."""
    run_started = time.perf_counter()
    normalised_lengths = parse_lengths(lengths)
    reuse = parse_reuse_layers(reuse_layers)
    requested_arms = _normalise_arms(arms)
    if int(max_docs) < 1:
        raise ValueError(f"max_docs must be >= 1, got {max_docs}")
    if int(query_chunk) < 1:
        raise ValueError(f"query_chunk must be >= 1, got {query_chunk}")
    if int(max_new_tokens) < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    if int(bootstrap_resamples) < 1:
        raise ValueError(f"bootstrap_resamples must be >= 1, got {bootstrap_resamples}")
    if int(token_budget) < 0 or int(candidate_budget) < int(token_budget):
        raise ValueError("candidate_budget must be >= token_budget >= 0")
    if split not in ("dev", "test"):
        raise ValueError(f"split must be 'dev' or 'test', got {split!r}")
    if model is None and model_root is None:
        raise ValueError("--model-root is required to load the host backbone")
    needs_indexer = any(ARM_SPECS[name].uses_indexer for name in requested_arms)
    if needs_indexer and indexer_bank is None and checkpoint is None:
        raise ValueError("--checkpoint is required to load the Indexer weights")

    set_seed(seed)
    device = torch.device(device) if device is not None else get_device()
    if dtype is None:
        dtype = torch.bfloat16 if device.type in ("cuda", "xpu") else torch.float32

    master_bank: IndexerBank | None = None
    checkpoint_provenance: dict[str, Any] | None = None
    if needs_indexer:
        if indexer_bank is not None:
            # Keep the caller's bank untouched. Each arm casts a copy of this FP32 master.
            master_bank = copy.deepcopy(indexer_bank).to("cpu").float()
            checkpoint_provenance = {"source": "injected_indexer_bank"}
        else:
            assert checkpoint is not None
            checkpoint = Path(checkpoint)
            if not checkpoint.is_file():
                raise ValueError(f"Indexer checkpoint missing at {checkpoint}")
            loaded, metadata = IndexerBank.load_checkpoint(checkpoint, map_location="cpu")
            master_bank = loaded.float()
            checkpoint_provenance = {
                "source": "checkpoint",
                "path": str(checkpoint),
                "sha256": hash_file_sha256(checkpoint),
                "sparse_layers": list(master_bank.layer_indices),
                "block_size": int(master_bank.config.block_size),
                "metadata": _json_safe(metadata),
            }
        master_bank.eval().requires_grad_(False)

    tokenizer_loaded = tokenizer is None
    if tokenizer is None:
        if model_root is None:
            raise ValueError("--model-root is required to load the tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(str(model_root), local_files_only=True)
    if model is None:
        assert model_root is not None
        model = (
            AutoModelForCausalLM.from_pretrained(
                str(model_root),
                local_files_only=True,
                dtype=dtype,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
        )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()

    split_path = Path(eval_dir) / f"{split}.jsonl"
    if not split_path.is_file():
        raise ValueError(f"Corpus split file missing: {split_path}")
    corpus_docs = load_corpus_split(Path(eval_dir), split)
    document_sets, skipped = prepare_document_sets(
        tokenizer, corpus_docs, normalised_lengths, int(max_docs)
    )
    if master_bank is not None:
        _validate_layers(
            model, reuse, group_size, warmup_full_layers, master_bank.layer_indices
        )
    _validate_lengths_against_host(model, [int(key) for key in document_sets])

    passkey_sets: dict[str, list[dict[str, Any]]] | None = None
    passkey_meta: dict[str, Any] = {
        "status": "skipped",
        "depths": [float(value) for value in depths],
        "seeds": [int(value) for value in retrieval_seeds],
        "max_new_tokens": int(max_new_tokens),
        "decode": "deterministic greedy argmax with EOS stop",
    }
    if not skip_retrieval:
        passkey_sets = {}
        fingerprints: dict[str, str] = {}
        for length_key in document_sets:
            trials = build_passkey_trials(
                tokenizer,
                corpus_docs,
                length=int(length_key),
                depths=depths,
                seeds=retrieval_seeds,
                max_new_tokens=int(max_new_tokens),
            )
            passkey_sets[length_key] = trials
            fingerprints[length_key] = trials_fingerprint(trials)
        passkey_meta["status"] = "built"
        passkey_meta["fingerprints_sha256"] = fingerprints
        passkey_meta["trials_per_length"] = {k: len(v) for k, v in passkey_sets.items()}

    report: dict[str, Any] = {
        "schema": "wave1_quality_check/1",
        "harness": "wave1_quality_parity_check",
        "phase": 7,
        "wave": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "failure_reason": None,
        "completed_arms": [],
        "pending_arms": list(requested_arms),
        "purpose": (
            "Controlled quality-parity ablation for the Wave 1 runtime substitutions "
            "(B1 fast_runtime, K-1 dense_sdpa Prefill, J3 bfloat16 Indexer) against the "
            "unmodified dense host and the accepted legacy Phase 5 path."
        ),
        "non_claims": [
            "quality parity only: no latency, VRAM, or speedup claim",
            "a passing parity flag does not license enabling a flag outside the tested regime",
            "Passkey comparisons are unidentifiable when the dense arm solves no trial",
        ],
        "environment": get_environment_info(device),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "seed": int(seed),
        "command": command,
        "model_root": str(model_root) if model_root is not None else None,
        "backbone": {
            "class": type(model).__name__,
            "tokenizer": (
                "injected"
                if not tokenizer_loaded
                else type(tokenizer).__name__
            ),
            "attn_implementation": getattr(
                getattr(model, "config", None), "_attn_implementation", None
            ),
            "parameters": int(sum(p.numel() for p in model.parameters())),
        },
        "checkpoint": checkpoint_provenance,
        "eval_corpus": {
            "dir": str(eval_dir),
            "split": split,
            "documents_in_split": len(corpus_docs),
            "requested_lengths": normalised_lengths,
            "evaluated_lengths": [int(key) for key in document_sets],
            "skipped_lengths": skipped,
            "max_docs": int(max_docs),
            "document_sets": {
                key: document_set.to_dict() for key, document_set in document_sets.items()
            },
        },
        "passkey": passkey_meta,
        "phase5": {
            "reuse_layers": list(reuse),
            "token_budget": int(token_budget),
            "candidate_budget": int(candidate_budget),
            "group_size": int(group_size),
            "warmup_full_layers": int(warmup_full_layers),
            "mandatory_sink_blocks": int(mandatory_sink_blocks),
            "default_follower_mode": "reindex",
            "query_chunk": int(query_chunk),
            "block_size": int(master_bank.config.block_size),
            "indexer_layers": list(master_bank.layer_indices),
        }
        if master_bank is not None
        else None,
        "bootstrap": {
            "resamples": int(bootstrap_resamples),
            "seed": int(seed),
            "nll_unit": "document",
            "em_unit": "trial",
        },
        "parity_thresholds": {
            "nll_matches_legacy_p5": NLL_PARITY_VS_LEGACY_P5,
            "max_delta_nll_vs_dense": MAX_DELTA_NLL_VS_DENSE,
            "min_delta_em_vs_dense": MIN_DELTA_EM_VS_DENSE,
            "aggregation": (
                "a flag passes only when every measured length passes; both the paired "
                "per-document mean and the token-weighted NLL delta must satisfy an NLL bound; "
                "an unavailable comparison (e.g. --skip-retrieval or zero Dense Passkey hits) "
                "leaves parity unconfirmed unless another comparison fails"
            ),
        },
        "arms": {},
        "summary": {},
    }
    if split == "test":
        report["notes"] = [
            "test split requested: select flags on dev and use test only for the final report",
            "Passkey prompts use only this split's documents; no train text is read",
        ]
    write_json_atomic(Path(out), report)

    raw: dict[str, dict[str, dict[str, Any]]] = {}
    try:
        for arm in requested_arms:
            spec = ARM_SPECS[arm]
            print(
                f"[Wave1 QC] running arm {arm} on lengths "
                f"{report['eval_corpus']['evaluated_lengths']}",
                flush=True,
            )
            block, arm_raw = evaluate_arm(
                spec=spec,
                master_bank=master_bank if spec.uses_indexer else None,
                model=model,
                tokenizer=tokenizer,
                document_sets=document_sets,
                passkey_sets=passkey_sets,
                reuse_layers=reuse,
                depths=[float(value) for value in depths],
                retrieval_seeds=[int(value) for value in retrieval_seeds],
                query_chunk=int(query_chunk),
                device=device,
                max_new_tokens=int(max_new_tokens),
                lm_head_chunk=int(lm_head_chunk),
                bootstrap_resamples=int(bootstrap_resamples),
                seed=int(seed),
                token_budget=int(token_budget),
                candidate_budget=int(candidate_budget),
                group_size=int(group_size),
                warmup_full_layers=int(warmup_full_layers),
                mandatory_sink_blocks=int(mandatory_sink_blocks),
            )
            report["arms"][arm] = block
            raw[arm] = arm_raw
            report["completed_arms"].append(arm)
            report["pending_arms"] = [
                name for name in requested_arms if name not in report["completed_arms"]
            ]
            derive_report(
                report, raw, bootstrap_resamples=int(bootstrap_resamples), seed=int(seed)
            )
            report["elapsed_s"] = float(time.perf_counter() - run_started)
            write_json_atomic(Path(out), report)
            if on_arm_complete is not None:
                on_arm_complete(Path(out))
        report["status"] = "complete"
    except BaseException as exc:  # noqa: BLE001 - recorded, then re-raised to the caller
        report["status"] = "failed"
        report["failure_reason"] = f"{type(exc).__name__}: {exc}"
        report["elapsed_s"] = float(time.perf_counter() - run_started)
        write_json_atomic(Path(out), report)
        raise
    report["elapsed_s"] = float(time.perf_counter() - run_started)
    write_json_atomic(Path(out), report)
    return report


def _normalise_arms(arms: Sequence[str] | None) -> list[str]:
    if arms is None:
        return list(ARM_ORDER)
    names: list[str] = []
    for name in arms:
        if name not in ARM_SPECS:
            raise ValueError(f"Unknown arm {name!r}; expected one of {ARM_ORDER}")
        if name not in names:
            names.append(str(name))
    if not names:
        raise ValueError("at least one arm is required")
    return names


def _validate_layers(
    model: nn.Module,
    reuse_layers: Sequence[int],
    group_size: int,
    warmup_full_layers: int,
    sparse_layers: Sequence[int],
) -> None:
    """Reject reuse overrides that are out of range or would override a group leader."""
    num_layers = _num_hidden_layers(model)
    for layer in reuse_layers:
        if int(layer) >= num_layers:
            raise ValueError(
                f"--reuse-layers index {layer} is outside the host's {num_layers} layers"
            )
    schedule = build_layer_search_schedule(
        sparse_layers, int(group_size), warmup_full_layers=int(warmup_full_layers)
    )
    for layer in reuse_layers:
        plan = schedule.get(int(layer))
        if plan is None:
            raise ValueError(
                f"--reuse-layers index {layer} is not an Indexer layer of this checkpoint"
            )
        if plan.mode == "full":
            raise ValueError(
                f"--reuse-layers index {layer} is a Phase 5 leader and must stay 'full'"
            )


def _num_hidden_layers(model: nn.Module) -> int:
    config = getattr(model, "config", None)
    value = getattr(config, "num_hidden_layers", None)
    if value is not None:
        return int(value)
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is not None:
        return len(layers)
    raise ValueError(f"Cannot determine the layer count of {type(model).__name__}")


def _validate_lengths_against_host(model: nn.Module, lengths: Sequence[int]) -> None:
    limit = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if limit is None:
        return
    for length in lengths:
        if int(length) > int(limit):
            raise ValueError(
                f"length {length} exceeds the host max_position_embeddings {int(limit)}"
            )


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m hhsa.eval.wave1_quality_check",
        description=(
            "Controlled six-arm quality-parity check for the Wave 1 runtime substitutions "
            "(B1 fast_runtime, K-1 dense_sdpa Prefill, J3 bfloat16 Indexer)."
        ),
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=None,
        help="Directory with the pinned local backbone weights and tokenizer",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Indexer checkpoint shared by every Phase 5 arm",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=DEFAULT_EVAL_DIR,
        help="Frozen corpus directory containing dev.jsonl / test.jsonl",
    )
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--lengths",
        default=",".join(str(value) for value in DEFAULT_LENGTHS),
        help="Comma-separated context lengths, e.g. 4096,8192,16384",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=DEFAULT_MAX_DOCS,
        help="First N eligible documents per length, identical for every arm",
    )
    parser.add_argument(
        "--reuse-layers",
        default=",".join(str(value) for value in DEFAULT_REUSE_LAYERS),
        help="Comma-separated accepted Phase 5 direct-reuse follower layers",
    )
    parser.add_argument("--query-chunk", type=int, default=DEFAULT_QUERY_CHUNK)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--skip-retrieval",
        action="store_true",
        default=False,
        help="Skip the Passkey comparison (EM flags then stay null, never silently passing)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="JSON artifact path; flushed atomically after every completed arm",
    )
    parser.add_argument(
        "--token-budget",
        type=int,
        default=DEFAULT_TOKEN_BUDGET,
        help="Phase 5 Top-K token budget (accepted default 512)",
    )
    parser.add_argument(
        "--candidate-budget",
        type=int,
        default=DEFAULT_CANDIDATE_BUDGET,
        help="Phase 5 candidate pool size (accepted default 2048)",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=DEFAULT_GROUP_SIZE,
        help="Phase 5 leader/follower group size (accepted default 4)",
    )
    parser.add_argument(
        "--sink-blocks",
        type=int,
        default=DEFAULT_MANDATORY_SINK_BLOCKS,
        help="Mandatory sink blocks (accepted default 1)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--lm-head-chunk", type=int, default=DEFAULT_LM_HEAD_CHUNK)
    parser.add_argument("--dtype", choices=MODEL_DTYPES, default="auto")
    parser.add_argument(
        "--device",
        default=None,
        help="cpu / cuda / xpu (default: auto-detect)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.model_root is None:
        parser.error("--model-root is required")
    if args.checkpoint is None:
        parser.error("--checkpoint is required")
    if not args.model_root.is_dir():
        parser.error(f"--model-root is not a directory: {args.model_root}")
    if not args.checkpoint.is_file():
        parser.error(f"--checkpoint does not exist: {args.checkpoint}")
    if not (args.eval_dir / f"{args.split}.jsonl").is_file():
        parser.error(f"--eval-dir has no {args.split}.jsonl: {args.eval_dir}")
    try:
        lengths = parse_lengths(args.lengths)
        reuse_layers = parse_reuse_layers(args.reuse_layers)
    except ValueError as exc:
        parser.error(str(exc))
    if args.max_docs < 1:
        parser.error("--max-docs must be >= 1")
    if args.query_chunk < 1:
        parser.error("--query-chunk must be >= 1")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be >= 1")
    if args.bootstrap < 1:
        parser.error("--bootstrap must be >= 1")
    if args.lm_head_chunk < 1:
        parser.error("--lm-head-chunk must be >= 1")
    if args.token_budget < 0:
        parser.error("--token-budget must be >= 0")
    if args.candidate_budget < args.token_budget:
        parser.error("--candidate-budget must be >= --token-budget")
    if args.group_size < 1:
        parser.error("--group-size must be >= 1")
    if args.sink_blocks < 0:
        parser.error("--sink-blocks must be >= 0")
    if not reuse_layers:
        parser.error("--reuse-layers must list at least one follower layer")
    try:
        device = get_device(args.device)
    except RuntimeError as exc:
        parser.error(str(exc))
    dtype: torch.dtype | None = None
    if args.dtype == "bfloat16":
        dtype = torch.bfloat16
    elif args.dtype == "float32":
        dtype = torch.float32

    report = run_quality_check(
        out=args.out,
        model_root=args.model_root,
        checkpoint=args.checkpoint,
        eval_dir=args.eval_dir,
        split=args.split,
        lengths=lengths,
        max_docs=args.max_docs,
        reuse_layers=reuse_layers,
        query_chunk=args.query_chunk,
        seed=args.seed,
        skip_retrieval=bool(args.skip_retrieval),
        max_new_tokens=args.max_new_tokens,
        bootstrap_resamples=args.bootstrap,
        lm_head_chunk=args.lm_head_chunk,
        token_budget=args.token_budget,
        candidate_budget=args.candidate_budget,
        group_size=args.group_size,
        mandatory_sink_blocks=args.sink_blocks,
        dtype=dtype,
        device=device,
        command=shlex.join(
            [
                sys.executable,
                "-m",
                "hhsa.eval.wave1_quality_check",
                *(argv if argv is not None else sys.argv[1:]),
            ]
        ),
    )
    for arm in report["completed_arms"]:
        summary = report["summary"].get(arm, {})
        print(
            f"[Wave1 QC] {arm}: quality_parity={summary.get('quality_parity')} "
            f"flags={summary.get('parity_flags')}",
            flush=True,
        )
    print(f"[Wave1 QC] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
