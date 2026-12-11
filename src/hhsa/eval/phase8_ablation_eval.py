"""Phase 8 Subsystem 8C controlled single-mechanism dev A/B ablation evaluator.

This CLI measures the three opt-in Phase 8C mechanisms against the accepted Phase 5
baseline and the unmodified Dense host, **one mechanism per arm**:

``dense``
    The unmodified host model (no HHSA adapter installed).
``p5_baseline``
    ``Phase5ReuseBackend`` with the accepted Phase 5 configuration. Every Phase 8C
    switch stays at its default OFF value.
``cand_F_adaptive_topk``
    Phase 5 baseline + Candidate F (Adaptive Top-K ``K_q``) only.
``cand_G_adaptive_pool``
    Phase 5 baseline + Candidate G (Adaptive leader candidate pool ``C_q``) only.
``cand_I_temporal_decode``
    Phase 5 baseline + Candidate I (Decode temporal candidate reuse) only.

The evaluation protocol is deliberately narrow and paired:

* ``--split dev`` (the default) is used for selection. The frozen ``test`` split is
  accepted only for an explicit final report, never for tuning.
* Every arm sees exactly the same tokenized documents (same ``doc_id`` and ids) and the
  same deterministic Passkey trials, built once before any arm runs.
* NLL is computed on the same document prefixes; Passkey uses the same prompts and
  greedy decoding, so document-level NLL deltas and trial-level exact-match deltas are
  paired. Both carry a percentile bootstrap 95% CI.
* ``runtime_stats`` are snapshotted per stage from ``Phase5ReuseBackend`` (including the
  opt-in ``effective_k_mean``, ``effective_c_mean``, ``temporal_reuse_hits`` and
  ``temporal_refresh_steps`` counters). A candidate arm records whether its mechanism
  was actually exercised, so an evaluator run can never silently report a no-op arm.

Inference never reads Oracle teacher distributions: the mechanisms consume only the
causal Indexer block scores and unit-normalized query hidden states, as in Phase 5.

Typical invocation::

    python -m hhsa.eval.phase8_ablation_eval \
        --host qwen35 --model-root /models --checkpoint runs/.../indexer.pt \
        --split dev --length 4096 --max-docs 20 --out runs/phase8_8c/ablation.json

The report is flushed atomically after every completed arm, so an interrupted run keeps
the measurements that already finished.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from hhsa.adapters.base import BaseModelAdapter
from hhsa.adapters.qwen3 import Qwen3Adapter
from hhsa.core.indexer import IndexerBank
from hhsa.core.phase5_reuse import Phase5Config, Phase5ReuseBackend
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.eval.nll import compute_document_nll, paired_bootstrap_ci
from hhsa.eval.retrieval import build_passkey_prompt_tokens, score_retrieval_exact_match
from hhsa.eval.phase7_portability import HOSTS
from hhsa.utils.device import empty_cache, get_device, set_seed
from hhsa.utils.run_log import hash_file_sha256

#: Phase 8C acceptance bounds copied from ``AGENTS.md`` §13 (research pre-registration).
MAX_DELTA_NLL = 0.03
MAX_EM_DROP = 0.02

#: Pinned legacy Qwen3 host used when ``--host`` is omitted.
QWEN3_REPO = "Qwen/Qwen3-0.6B-Base"
QWEN3_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"

DEFAULT_LENGTH = 4096
DEFAULT_MAX_DOCS = 20
DEFAULT_TRAIN_TAU = 4
DEFAULT_DEPTHS = (0.1, 0.5, 0.9)
DEFAULT_RETRIEVAL_SEEDS = (42,)
DEFAULT_MAX_NEW_TOKENS = 16
DEFAULT_LM_HEAD_CHUNK = 512
DEFAULT_QUERY_CHUNK = 256
DEFAULT_TOKEN_BUDGET = 512
DEFAULT_CANDIDATE_BUDGET = 2048
DEFAULT_GROUP_SIZE = 4
DEFAULT_WARMUP_FULL_LAYERS = 0
DEFAULT_SINK_BLOCKS = 1


@dataclass(frozen=True)
class ArmSpec:
    """One isolated evaluation arm: either the Dense control or one Phase 5 configuration."""

    name: str
    kind: str  # "dense" | "phase5"
    mechanism: str  # "none" | "F" | "G" | "I"
    description: str


ARM_ORDER: tuple[str, ...] = (
    "dense",
    "p5_baseline",
    "cand_F_adaptive_topk",
    "cand_G_adaptive_pool",
    "cand_I_temporal_decode",
)

ARM_SPECS: dict[str, ArmSpec] = {
    "dense": ArmSpec(
        name="dense",
        kind="dense",
        mechanism="none",
        description="Unmodified host model; no HHSA adapter installed.",
    ),
    "p5_baseline": ArmSpec(
        name="p5_baseline",
        kind="phase5",
        mechanism="none",
        description="Accepted Phase 5 configuration with every Phase 8C switch default OFF.",
    ),
    "cand_F_adaptive_topk": ArmSpec(
        name="cand_F_adaptive_topk",
        kind="phase5",
        mechanism="F",
        description="Phase 5 + Candidate F Adaptive Top-K only.",
    ),
    "cand_G_adaptive_pool": ArmSpec(
        name="cand_G_adaptive_pool",
        kind="phase5",
        mechanism="G",
        description="Phase 5 + Candidate G Adaptive leader candidate pool only.",
    ),
    "cand_I_temporal_decode": ArmSpec(
        name="cand_I_temporal_decode",
        kind="phase5",
        mechanism="I",
        description="Phase 5 + Candidate I Decode temporal candidate reuse only.",
    ),
}


# ---------------------------------------------------------------------------
# Arm construction and the single-mechanism isolation guard
# ---------------------------------------------------------------------------


def enabled_mechanisms(config: Phase5Config) -> tuple[str, ...]:
    """Return the Phase 8C mechanisms enabled by ``config`` in deterministic order.

    Candidate I is considered enabled when ``temporal_decode_reuse_interval > 1``; the
    default ``1`` is the documented OFF value (refresh every Decode step, i.e. no reuse).
    """
    enabled: list[str] = []
    if bool(getattr(config, "adaptive_topk_enabled", False)):
        enabled.append("F")
    if bool(getattr(config, "adaptive_pool_enabled", False)):
        enabled.append("G")
    if int(getattr(config, "temporal_decode_reuse_interval", 1)) > 1:
        enabled.append("I")
    return tuple(enabled)


def resolve_arm_config(
    base_config: Phase5Config, arm: str, *, tau: int = DEFAULT_TRAIN_TAU
) -> Phase5Config | None:
    """Resolve one arm into an isolated ``Phase5Config`` (``None`` for the Dense arm).

    The isolation contract is enforced twice: this function requires the requested arm to
    enable exactly its own mechanism (or none for ``p5_baseline``), and
    ``Phase5Config.validate()`` independently rejects >1 mechanism unless
    ``allow_combined_phase8=True``.
    """
    if arm not in ARM_SPECS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARM_ORDER}")
    spec = ARM_SPECS[arm]
    if spec.kind == "dense":
        return None

    if spec.mechanism == "none":
        resolved = base_config
    elif spec.mechanism == "F":
        resolved = replace(base_config, adaptive_topk_enabled=True)
    elif spec.mechanism == "G":
        resolved = replace(base_config, adaptive_pool_enabled=True)
    elif spec.mechanism == "I":
        if int(tau) <= 1:
            raise ValueError(
                f"Candidate I requires tau > 1; got temporal_decode_reuse_interval={tau}"
            )
        resolved = replace(
            base_config, temporal_decode_reuse_interval=int(tau)
        )
    else:  # pragma: no cover - guarded by the fixed ARM_SPECS table
        raise ValueError(f"Unsupported mechanism {spec.mechanism!r}")

    resolved.validate()
    actual = enabled_mechanisms(resolved)
    expected = () if spec.mechanism == "none" else (spec.mechanism,)
    if actual != expected:
        raise ValueError(
            f"Arm {arm!r} requires exactly mechanisms {expected}, "
            f"but the resolved config enables {actual}"
        )
    return resolved


def build_base_phase5_config(args: argparse.Namespace) -> Phase5Config:
    """Build the accepted Phase 5 control configuration shared by every Phase 5 arm."""
    return Phase5Config(
        group_size=int(args.group_size),
        candidate_budget=int(args.candidate_budget),
        token_budget=int(args.token_budget),
        release_after_group=True,
        warmup_full_layers=int(args.warmup_full_layers),
        mandatory_sink_blocks=int(args.sink_blocks),
        default_follower_mode=str(args.default_follower_mode),
        adaptive_mode="fixed",
        # The Phase 8C mechanisms are wired into the general selection path that every Phase 5
        # configuration already uses. The Wave 1 fast runtime is deliberately not combined
        # here: it has its own selection code path and would silently skip F/G/I.
        fast_runtime=False,
        strict_validation=bool(args.strict_validation),
        temporal_drift_threshold=float(args.temporal_drift_threshold),
    )


# ---------------------------------------------------------------------------
# Dataset / Passkey construction (paired across every arm)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalDocument:
    doc_id: str
    domain: str
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class PasskeyTrial:
    trial_key: str
    seed: int
    depth: float
    expected: str
    prompt_ids: tuple[int, ...]


def select_documents(
    tokenizer: Any,
    docs: Sequence[dict[str, Any]],
    *,
    length: int,
    max_docs: int,
) -> list[EvalDocument]:
    """First ``max_docs`` documents whose tokenization reaches ``length``, deterministically."""
    if int(length) < 2:
        raise ValueError(f"length must be >= 2, got {length}")
    if int(max_docs) < 1:
        raise ValueError(f"max_docs must be >= 1, got {max_docs}")
    selected: list[EvalDocument] = []
    for index, doc in enumerate(docs):
        ids = tokenizer.encode(str(doc["text"]), add_special_tokens=False)[: int(length)]
        if len(ids) < int(length):
            continue
        doc_id = str(doc.get("doc_id", f"doc_{index:04d}"))
        selected.append(
            EvalDocument(
                doc_id=doc_id,
                domain=str(doc.get("domain", "unknown")),
                token_ids=tuple(int(token) for token in ids),
            )
        )
        if len(selected) >= int(max_docs):
            break
    if not selected:
        raise ValueError(
            f"No document in the requested split reaches length {length}; "
            "nothing would be measured"
        )
    return selected


def build_passkey_trials(
    tokenizer: Any,
    docs: Sequence[dict[str, Any]],
    *,
    length: int,
    depths: Sequence[float],
    seeds: Sequence[int],
    max_new_tokens: int,
) -> list[PasskeyTrial]:
    """Build the deterministic S-NIAH trials every arm must answer, once per run."""
    haystack = [str(doc["text"]) for doc in docs if doc.get("domain") == "en"] or [
        str(doc["text"]) for doc in docs
    ]
    if not haystack:
        raise ValueError("Passkey trials require at least one non-empty haystack document")
    trials: list[PasskeyTrial] = []
    for seed in seeds:
        rng = random.Random(int(seed) + int(length))
        shuffled = list(haystack)
        rng.shuffle(shuffled)
        for depth_index, depth in enumerate(depths):
            key_id = f"K{int(seed)}_{depth_index}"
            magic = f"{rng.randint(100000, 999999)}"
            rotated = shuffled[depth_index:] + shuffled[:depth_index]
            prompt_ids, expected = build_passkey_prompt_tokens(
                tokenizer,
                rotated,
                target_tokens=int(length),
                depth=float(depth),
                key_id=key_id,
                magic_number=magic,
                reserve_answer_tokens=int(max_new_tokens) + 16,
            )
            trials.append(
                PasskeyTrial(
                    trial_key=f"s{int(seed)}_d{depth_index}",
                    seed=int(seed),
                    depth=float(depth),
                    expected=str(expected),
                    prompt_ids=tuple(int(token) for token in prompt_ids),
                )
            )
    return trials


# ---------------------------------------------------------------------------
# Runtime snapshot helpers
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return str(value)


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def snapshot_runtime_stats(backend: Phase5ReuseBackend | None) -> dict[str, Any]:
    if backend is None:
        return {}
    return _json_safe(dict(backend.runtime_stats))


def delta_runtime_stats(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Stage-local counter values; non-numeric entries keep their latest value."""
    out: dict[str, Any] = {}
    for key, value in after.items():
        old = before.get(key)
        new_num = _numeric(value)
        old_num = _numeric(old)
        if new_num is not None and old_num is not None:
            out[key] = new_num - old_num
        else:
            out[key] = value
    return out


def _mechanism_stats_present(stats: dict[str, Any]) -> dict[str, bool]:
    return {
        "effective_k_mean": "effective_k_mean" in stats,
        "effective_c_mean": "effective_c_mean" in stats,
        "temporal_reuse_hits": "temporal_reuse_hits" in stats,
        "temporal_refresh_steps": "temporal_refresh_steps" in stats,
    }


# ---------------------------------------------------------------------------
# Dense / Phase 5 evaluation primitives
# ---------------------------------------------------------------------------


def _last_logits(model: torch.nn.Module, input_ids: torch.Tensor, cache: Any) -> torch.Tensor:
    """Forward one call and return only the final position's logits.

    ``logits_to_keep`` avoids materializing ``[1, T, vocab]`` on long Prefills. Older
    transformers versions expose the same keyword as ``num_logits_to_keep``.
    """
    try:
        out = model(
            input_ids=input_ids, cache=cache, use_cache=True, logits_to_keep=1
        )
    except TypeError:
        try:
            out = model(
                input_ids=input_ids, cache=cache, use_cache=True, num_logits_to_keep=1
            )
        except TypeError:
            out = model(input_ids=input_ids, cache=cache, use_cache=True)
    logits = out.logits
    return logits[:, -1, :] if logits.shape[1] != 1 else logits


@torch.no_grad()
def greedy_decode(
    model: torch.nn.Module,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int,
    stop_ids: Sequence[int],
    device: torch.device,
) -> tuple[list[int], int]:
    """Deterministic greedy continuation; returns ``(generated_ids, decode_forwards)``."""
    from transformers import DynamicCache

    stop = {int(token) for token in stop_ids}
    cache = DynamicCache()
    prompt = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    logits = _last_logits(model, prompt, cache)
    generated: list[int] = []
    decode_forwards = 0
    for _ in range(int(max_new_tokens)):
        token = int(torch.argmax(logits, dim=-1).item())
        if token in stop:
            break
        generated.append(token)
        if len(generated) >= int(max_new_tokens):
            break
        next_ids = torch.tensor([[token]], dtype=torch.long, device=device)
        logits = _last_logits(model, next_ids, cache)
        decode_forwards += 1
    return generated, decode_forwards


def _eos_ids(tokenizer: Any) -> list[int]:
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        return []
    if isinstance(eos, int):
        return [int(eos)]
    return [int(value) for value in eos]


@torch.no_grad()
def evaluate_nll(
    model: torch.nn.Module,
    documents: Sequence[EvalDocument],
    *,
    adapter: BaseModelAdapter | None,
    request_prefix: str,
    lm_head_chunk: int,
    bootstrap_resamples: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Per-document next-token NLL over the paired tokenized documents."""
    from contextlib import nullcontext

    per_doc: dict[str, float] = {}
    token_counts: dict[str, int] = {}
    for doc in documents:
        ids = torch.tensor([list(doc.token_ids)], dtype=torch.long, device=device)
        context = (
            adapter.request_context(request_id=f"{request_prefix}:nll:{doc.doc_id}")
            if adapter is not None
            else nullcontext()
        )
        with context:
            nll, count = compute_document_nll(
                model, ids, lm_head_chunk_size=int(lm_head_chunk)
            )
        if not math.isfinite(float(nll)):
            raise RuntimeError(f"Non-finite NLL for document {doc.doc_id!r}")
        per_doc[doc.doc_id] = float(nll)
        token_counts[doc.doc_id] = int(count)

    total_tokens = sum(token_counts.values())
    weighted = (
        math.fsum(per_doc[key] * token_counts[key] for key in per_doc) / total_tokens
        if total_tokens > 0
        else float("nan")
    )
    values = [per_doc[doc.doc_id] for doc in documents]
    mean, low, high = paired_bootstrap_ci(
        values, n_resamples=int(bootstrap_resamples), seed=int(seed)
    )
    return {
        "per_doc_nll": per_doc,
        "token_counts": token_counts,
        "num_docs": len(documents),
        "eval_tokens": int(total_tokens),
        "token_weighted_nll": float(weighted),
        "doc_mean_nll": float(mean),
        "doc_mean_nll_ci_95": [float(low), float(high)],
        "ppl": float(math.exp(weighted)) if weighted < 20.0 else float("inf"),
    }


@torch.no_grad()
def evaluate_passkey(
    model: torch.nn.Module,
    tokenizer: Any,
    trials: Sequence[PasskeyTrial],
    *,
    adapter: BaseModelAdapter | None,
    request_prefix: str,
    max_new_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    """Deterministic greedy Passkey evaluation with one isolated request per trial."""
    from contextlib import nullcontext

    stop_ids = _eos_ids(tokenizer)
    records: list[dict[str, Any]] = []
    decode_forwards_total = 0
    for trial in trials:
        context = (
            adapter.request_context(request_id=f"{request_prefix}:pk:{trial.trial_key}")
            if adapter is not None
            else nullcontext()
        )
        with context:
            generated, decode_forwards = greedy_decode(
                model,
                trial.prompt_ids,
                max_new_tokens=int(max_new_tokens),
                stop_ids=stop_ids,
                device=device,
            )
        text = tokenizer.decode(generated, skip_special_tokens=True)
        exact = bool(score_retrieval_exact_match(text, trial.expected))
        decode_forwards_total += int(decode_forwards)
        records.append(
            {
                "trial_key": trial.trial_key,
                "seed": int(trial.seed),
                "depth": float(trial.depth),
                "expected": trial.expected,
                "predicted_ids": [int(token) for token in generated],
                "predicted_text": str(text),
                "exact_match": exact,
                "decode_forwards": int(decode_forwards),
            }
        )

    by_depth: dict[str, Any] = {}
    for depth in sorted({record["depth"] for record in records}):
        subset = [record for record in records if record["depth"] == depth]
        hits = sum(1 for record in subset if record["exact_match"])
        by_depth[f"{depth:.1f}"] = {
            "trials": len(subset),
            "correct": int(hits),
            "em": (hits / len(subset)) if subset else None,
        }
    correct = sum(1 for record in records if record["exact_match"])
    return {
        "num_trials": len(records),
        "exact_matches": int(correct),
        "em": (correct / len(records)) if records else None,
        "by_depth": by_depth,
        "decode_forwards_total": int(decode_forwards_total),
        "trials": records,
    }


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def _resolve_host_facts(args: argparse.Namespace) -> tuple[str | None, str, str]:
    """Return ``(host_key, repo, revision)``; ``host_key=None`` means the legacy Qwen3 host."""
    host_key = None if args.host in (None, "qwen3") else str(args.host)
    if host_key is not None:
        if host_key not in HOSTS:
            raise ValueError(
                f"Unknown --host {host_key!r}; registered hosts: {sorted(HOSTS)}"
            )
        host = HOSTS[host_key]
        return host_key, host.repo, host.revision
    return None, QWEN3_REPO, QWEN3_REVISION


def _resolve_model_dir(model_root: Path, repo: str, revision: str) -> Path:
    """Accept either a direct model directory or ``<root>/<repo>/<revision>``."""
    direct = Path(model_root)
    if (direct / "config.json").is_file():
        return direct
    nested = direct / repo / revision
    if (nested / "config.json").is_file():
        return nested
    raise FileNotFoundError(
        f"No local model weights found at {direct} or {nested}; "
        "pass --model-root pointing at pinned local weights (no implicit download)"
    )


def load_model_and_adapter(
    args: argparse.Namespace, device: torch.device, dtype: torch.dtype
) -> tuple[torch.nn.Module, Any, BaseModelAdapter, dict[str, Any]]:
    """Load the pinned host weights and its native HHSA adapter (no backend attached)."""
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    host_key, repo, revision = _resolve_host_facts(args)
    if args.model_root is None:
        raise ValueError(
            "--model-root is required: this evaluator never downloads weights implicitly"
        )
    model_dir = _resolve_model_dir(Path(args.model_root), repo, revision)
    provenance = {
        "host": host_key or "qwen3",
        "repo": repo,
        "revision": revision,
        "model_dir": str(model_dir),
        "allow_hub_download": False,
    }

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    host = HOSTS.get(host_key) if host_key is not None else None
    if host is not None:
        factory = AutoModelForCausalLM if host.remote_code else AutoModelForImageTextToText
    else:
        factory = AutoModelForCausalLM
    try:
        model = factory.from_pretrained(
            model_dir,
            local_files_only=True,
            trust_remote_code=bool(host.remote_code) if host is not None else False,
            dtype=dtype,
            attn_implementation="eager",
        )
    except TypeError:
        model = factory.from_pretrained(
            model_dir,
            local_files_only=True,
            trust_remote_code=bool(host.remote_code) if host is not None else False,
            torch_dtype=dtype,
            attn_implementation="eager",
        )
    model = model.to(device)
    model.eval()
    adapter: BaseModelAdapter = host.adapter() if host is not None else Qwen3Adapter()
    adapter.set_query_chunk_size(int(args.query_chunk))
    return model, tokenizer, adapter, provenance


# ---------------------------------------------------------------------------
# Per-arm evaluation
# ---------------------------------------------------------------------------


def _new_phase5_backend(
    master_bank: IndexerBank, config: Phase5Config, device: torch.device
) -> tuple[Phase5ReuseBackend, IndexerBank]:
    """Copy the checkpoint per arm so no arm can mutate another arm's Indexer state."""
    bank = copy.deepcopy(master_bank).to(device=device)
    bank.eval()
    for parameter in bank.parameters():
        parameter.requires_grad_(False)
    backend = Phase5ReuseBackend(indexer_bank=bank, config=config, diagnostics=None)
    return backend, bank


@torch.no_grad()
def evaluate_arm(
    *,
    spec: ArmSpec,
    model: torch.nn.Module,
    tokenizer: Any,
    adapter_for_dense: BaseModelAdapter,
    master_bank: IndexerBank | None,
    config: Phase5Config | None,
    documents: Sequence[EvalDocument],
    trials: Sequence[PasskeyTrial],
    max_new_tokens: int,
    lm_head_chunk: int,
    query_chunk: int,
    bootstrap_resamples: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Evaluate one arm on the shared documents/trials and collect paired runtime stats."""
    set_seed(seed)
    started = time.perf_counter()
    adapter: BaseModelAdapter | None = None
    backend: Phase5ReuseBackend | None = None
    nll_stats: dict[str, Any] = {}
    passkey_stats: dict[str, Any] = {}
    cache_end_bytes: int | None = None
    nll_before: dict[str, Any] = {}
    pk_before: dict[str, Any] = {}

    try:
        if spec.kind == "phase5":
            if master_bank is None or config is None:
                raise ValueError(f"arm {spec.name!r} requires an Indexer checkpoint")
            backend, _bank = _new_phase5_backend(master_bank, config, device)
            adapter = adapter_for_dense
            adapter.set_attention_backend(backend)
            adapter.install(model)
        else:
            adapter = None  # Dense control: the unmodified host, no adapter installed

        if backend is not None:
            backend.reset_runtime_stats()
            nll_before = snapshot_runtime_stats(backend)
        nll = evaluate_nll(
            model,
            documents,
            adapter=adapter,
            request_prefix=f"p8c:{spec.name}",
            lm_head_chunk=int(lm_head_chunk),
            bootstrap_resamples=int(bootstrap_resamples),
            seed=int(seed),
            device=device,
        )
        nll_stats = delta_runtime_stats(nll_before, snapshot_runtime_stats(backend))

        if adapter is not None:
            adapter.reset_state()
        if backend is not None:
            backend.reset_runtime_stats()
            pk_before = snapshot_runtime_stats(backend)
        passkey = evaluate_passkey(
            model,
            tokenizer,
            trials,
            adapter=adapter,
            request_prefix=f"p8c:{spec.name}",
            max_new_tokens=int(max_new_tokens),
            device=device,
        )
        passkey_stats = delta_runtime_stats(pk_before, snapshot_runtime_stats(backend))

        if adapter is not None:
            cache = adapter.get_candidate_cache()
            cache_end_bytes = int(cache.memory_bytes()) if cache is not None else None
    finally:
        if adapter is not None:
            adapter.reset_state()
            adapter.uninstall(model)
        empty_cache(device)

    combined = dict(passkey_stats)
    for key, value in nll_stats.items():
        combined.setdefault(f"nll_{key}", value)
    present = _mechanism_stats_present(combined)
    # F and G act during the NLL Prefill stage; I only during the Passkey Decode stage.
    # Check both stage snapshots so an arm can never report a silent no-op.
    exercised = False
    if spec.mechanism == "F":
        exercised = (
            float(nll_stats.get("effective_k_mean") or 0.0) > 0.0
            or float(passkey_stats.get("effective_k_mean") or 0.0) > 0.0
        )
    elif spec.mechanism == "G":
        exercised = (
            float(nll_stats.get("effective_c_mean") or 0.0) > 0.0
            or float(passkey_stats.get("effective_c_mean") or 0.0) > 0.0
        )
    elif spec.mechanism == "I":
        exercised = bool(
            float(passkey_stats.get("temporal_reuse_hits") or 0.0) > 0.0
            and float(passkey_stats.get("temporal_refresh_steps") or 0.0) > 0.0
        )

    return {
        "arm": spec.name,
        "mechanism": spec.mechanism,
        "description": spec.description,
        "status": "measured",
        "config": asdict(config) if config is not None else None,
        "query_chunk": int(query_chunk),
        "nll": nll,
        "passkey": passkey,
        "runtime": {
            "nll_stage": nll_stats,
            "passkey_stage": passkey_stats,
            "combined": _json_safe(combined),
            "mechanism_stats_present": present,
            "mechanism_exercised": bool(exercised),
            "candidate_cache_end_bytes": cache_end_bytes,
        },
        "elapsed_s": float(time.perf_counter() - started),
    }


# ---------------------------------------------------------------------------
# Paired comparisons
# ---------------------------------------------------------------------------


def _nll_delta(
    candidate: dict[str, Any],
    reference: dict[str, Any],
    *,
    reference_name: str,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    cand_nll = candidate["nll"]["per_doc_nll"]
    ref_nll = reference["nll"]["per_doc_nll"]
    cand_tokens = candidate["nll"]["token_counts"]
    shared = [key for key in cand_nll if key in ref_nll]
    if not shared:
        return {
            "reference": reference_name,
            "unit": "document",
            "n_docs": 0,
            "mean": None,
            "ci_95": None,
            "token_weighted": None,
        }
    cand_values = [float(cand_nll[key]) for key in shared]
    ref_values = [float(ref_nll[key]) for key in shared]
    mean, low, high = paired_bootstrap_ci(
        cand_values, ref_values, n_resamples=int(resamples), seed=int(seed)
    )
    total_tokens = sum(int(cand_tokens.get(key, 0)) for key in shared)
    token_weighted = (
        math.fsum((cand_nll[key] - ref_nll[key]) * int(cand_tokens.get(key, 0)) for key in shared)
        / total_tokens
        if total_tokens > 0
        else float(mean)
    )
    return {
        "reference": reference_name,
        "unit": "document",
        "n_docs": len(shared),
        "mean": float(mean),
        "ci_95": [float(low), float(high)],
        "token_weighted": float(token_weighted),
    }


def _em_delta(
    candidate: dict[str, Any],
    reference: dict[str, Any],
    *,
    reference_name: str,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    ref_trials = {
        trial["trial_key"]: bool(trial["exact_match"])
        for trial in reference["passkey"]["trials"]
    }
    pairs = [
        (int(bool(trial["exact_match"])) - int(ref_trials[trial["trial_key"]]), trial["seed"])
        for trial in candidate["passkey"]["trials"]
        if trial["trial_key"] in ref_trials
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
    _, low, high = paired_bootstrap_ci(
        deltas, n_resamples=int(resamples), seed=int(seed)
    )
    return {
        "reference": reference_name,
        "unit": "trial",
        "n_trials": len(deltas),
        "mean": float(math.fsum(deltas) / len(deltas)),
        "ci_95": [float(low), float(high)],
        "seed_clusters": len({seed_value for _, seed_value in pairs}),
    }


def _quality_flags(delta_nll: dict[str, Any], delta_em: dict[str, Any]) -> dict[str, bool | None]:
    nll = delta_nll.get("token_weighted")
    em = delta_em.get("mean")
    return {
        "nll_within_0.03": None if nll is None else bool(abs(float(nll)) <= MAX_DELTA_NLL),
        "em_drop_within_0.02": None if em is None else bool(float(em) >= -MAX_EM_DROP),
    }


def derive_comparisons(
    arms: dict[str, dict[str, Any]],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """All paired deltas vs ``p5_baseline`` and ``dense`` plus the pre-registered flags."""
    comparisons: dict[str, Any] = {}
    for name, block in arms.items():
        if block.get("status") != "measured" or name == "dense":
            continue
        comparisons[name] = {}
        references = ("dense",) if name == "p5_baseline" else ("p5_baseline", "dense")
        for reference_name in references:
            if reference_name not in arms:
                continue
            reference = arms[reference_name]
            if reference.get("status") != "measured":
                continue
            delta_nll = _nll_delta(
                block,
                reference,
                reference_name=reference_name,
                resamples=resamples,
                seed=seed,
            )
            delta_em = _em_delta(
                block,
                reference,
                reference_name=reference_name,
                resamples=resamples,
                seed=seed,
            )
            comparisons[name][reference_name] = {
                "delta_nll": delta_nll,
                "delta_em": delta_em,
                "quality_flags": _quality_flags(delta_nll, delta_em),
            }
    return comparisons


# ---------------------------------------------------------------------------
# Top-level run
# ---------------------------------------------------------------------------


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_json_safe(data), indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _normalise_arms(names: Sequence[str] | None) -> list[str]:
    if not names:
        return list(ARM_ORDER)
    resolved: list[str] = []
    for name in names:
        if name not in ARM_SPECS:
            raise ValueError(f"Unknown arm {name!r}; expected one of {ARM_ORDER}")
        if name not in resolved:
            resolved.append(name)
    return resolved


def _dtype_from_args(args: argparse.Namespace, device: torch.device) -> torch.dtype:
    if args.dtype == "float32":
        return torch.float32
    if args.dtype == "bfloat16":
        return torch.bfloat16
    if args.dtype == "float16":
        return torch.float16
    return torch.float32 if device.type == "cpu" else torch.bfloat16


def run_ablation(args: argparse.Namespace) -> dict[str, Any]:
    """Run the requested arms on one shared dev split and return the full report."""
    requested = _normalise_arms(args.arms)
    split = str(args.split)
    if split == "test" and not bool(getattr(args, "allow_test", False)):
        raise ValueError(
            "The frozen test split is final-report only; pass --allow-test to confirm "
            "that no selection will be made from this run"
        )
    device = get_device(args.device)
    dtype = _dtype_from_args(args, device)
    set_seed(int(args.seed))

    corpus_dir = Path(args.eval_dir)
    corpus_docs = load_corpus_split(corpus_dir, split)
    model, tokenizer, adapter, provenance = load_model_and_adapter(args, device, dtype)
    documents = select_documents(
        tokenizer, corpus_docs, length=int(args.length), max_docs=int(args.max_docs)
    )
    trials = (
        []
        if bool(args.skip_passkey)
        else build_passkey_trials(
            tokenizer,
            corpus_docs,
            length=int(args.length),
            depths=[float(value) for value in args.depths],
            seeds=[int(value) for value in args.retrieval_seeds],
            max_new_tokens=int(args.max_new_tokens),
        )
    )

    master_bank: IndexerBank | None = None
    checkpoint_provenance: dict[str, Any] | None = None
    if any(ARM_SPECS[name].kind == "phase5" for name in requested):
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required for every Phase 5 arm")
        checkpoint = Path(args.checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Indexer checkpoint missing at {checkpoint}")
        master_bank, metadata = IndexerBank.load_checkpoint(checkpoint, map_location="cpu")
        master_bank.eval()
        checkpoint_provenance = {
            "path": str(checkpoint),
            "sha256": hash_file_sha256(checkpoint),
            "metadata": _json_safe(metadata),
        }
        num_layers = getattr(getattr(model, "config", None), "num_hidden_layers", None)
        if num_layers is not None and int(master_bank.num_layers) != int(num_layers):
            raise ValueError(
                f"Indexer checkpoint has {master_bank.num_layers} layers but the host has "
                f"{num_layers}; refusing a mismatched ablation"
            )

    base_config = build_base_phase5_config(args)
    base_config.validate()
    report: dict[str, Any] = {
        "phase": "8C",
        "status": "running",
        "protocol": {
            "one_mechanism_per_arm": True,
            "paired_documents": True,
            "paired_passkey_trials": not bool(args.skip_passkey),
            "selection_split": "dev",
            "split_used": split,
            "teacher_free_inference": True,
            "block_size": int(getattr(master_bank.config, "block_size", 4))
            if master_bank is not None
            else 4,
            "nll_unit": "document",
            "retrieval_unit": "trial",
            "acceptance": {
                "max_abs_delta_nll": MAX_DELTA_NLL,
                "max_em_drop": MAX_EM_DROP,
            },
        },
        "host": provenance,
        "checkpoint": checkpoint_provenance,
        "eval_corpus": {
            "dir": str(corpus_dir),
            "split": split,
            "length": int(args.length),
            "max_docs": int(args.max_docs),
            "documents": [
                {"doc_id": doc.doc_id, "domain": doc.domain, "tokens": len(doc.token_ids)}
                for doc in documents
            ],
        },
        "passkey": {
            "num_trials": len(trials),
            "depths": [float(value) for value in args.depths],
            "seeds": [int(value) for value in args.retrieval_seeds],
            "max_new_tokens": int(args.max_new_tokens),
            "trials": [
                {
                    "trial_key": trial.trial_key,
                    "seed": trial.seed,
                    "depth": trial.depth,
                    "expected": trial.expected,
                    "prompt_tokens": len(trial.prompt_ids),
                }
                for trial in trials
            ],
        },
        "phase5_control": _json_safe(asdict(base_config)),
        "requested_arms": requested,
        "completed_arms": [],
        "pending_arms": list(requested),
        "arms": {},
        "comparisons": {},
        "elapsed_s": 0.0,
    }
    started = time.perf_counter()
    _write_json_atomic(Path(args.out), report)
    try:
        for arm in requested:
            spec = ARM_SPECS[arm]
            config = resolve_arm_config(base_config, arm, tau=int(args.tau))
            print(
                f"[Phase 8C] running arm {arm} (mechanism={spec.mechanism}) "
                f"on {len(documents)} docs @ {args.length} tokens",
                flush=True,
            )
            report["arms"][arm] = evaluate_arm(
                spec=spec,
                model=model,
                tokenizer=tokenizer,
                adapter_for_dense=adapter,
                master_bank=master_bank,
                config=config,
                documents=documents,
                trials=trials,
                max_new_tokens=int(args.max_new_tokens),
                lm_head_chunk=int(args.lm_head_chunk),
                query_chunk=int(args.query_chunk),
                bootstrap_resamples=int(args.bootstrap),
                device=device,
                seed=int(args.seed),
            )
            report["completed_arms"].append(arm)
            report["pending_arms"] = [name for name in requested if name not in report["completed_arms"]]
            report["comparisons"] = derive_comparisons(
                report["arms"], resamples=int(args.bootstrap), seed=int(args.seed)
            )
            report["elapsed_s"] = float(time.perf_counter() - started)
            _write_json_atomic(Path(args.out), report)
            block = report["arms"][arm]
            print(
                f"[Phase 8C] {arm}: NLL={block['nll']['token_weighted_nll']:.6f} "
                f"EM={block['passkey']['em']} "
                f"mechanism_exercised={block['runtime']['mechanism_exercised']}",
                flush=True,
            )
        report["status"] = "complete"
    except BaseException as exc:  # noqa: BLE001 - recorded, then re-raised
        report["status"] = "failed"
        report["failure_reason"] = f"{type(exc).__name__}: {exc}"
        report["elapsed_s"] = float(time.perf_counter() - started)
        _write_json_atomic(Path(args.out), report)
        raise
    finally:
        if adapter is not None:
            adapter.reset_state()
        empty_cache(device)

    report["elapsed_s"] = float(time.perf_counter() - started)
    _write_json_atomic(Path(args.out), report)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m hhsa.eval.phase8_ablation_eval",
        description=(
            "Phase 8C controlled single-mechanism dev A/B evaluator for Candidates F, G and I. "
            "Every arm changes exactly one mechanism relative to p5_baseline."
        ),
    )
    parser.add_argument(
        "--host",
        default=None,
        help=(
            "Registered pinned host key (e.g. qwen35, lfm3, gemma4-e2b) or 'qwen3' for the "
            "legacy Qwen3 host. Unknown keys are rejected."
        ),
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        required=True,
        help="Pinned local weights: a model directory or a root with <repo>/<revision>.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Indexer checkpoint shared by every Phase 5 arm.",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("data/eval_corpus_v1"),
        help="Frozen corpus directory containing dev.jsonl / test.jsonl.",
    )
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--length",
        type=int,
        default=DEFAULT_LENGTH,
        help="Evaluation context length in tokens (default 4096).",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=DEFAULT_MAX_DOCS,
        help="First N eligible documents, identical for every arm.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="JSON report path, written atomically after every completed arm.",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=None,
        choices=ARM_ORDER,
        help="Subset of arms to run (default: all, including both controls).",
    )
    parser.add_argument(
        "--tau",
        type=int,
        default=DEFAULT_TRAIN_TAU,
        help="Candidate I temporal reuse interval in Decode steps (must be > 1).",
    )
    parser.add_argument(
        "--temporal-drift-threshold",
        type=float,
        default=0.05,
        help=(
            "Candidate I early-refresh cosine-drift threshold; the Phase 8C "
            "default is 0.05."
        ),
    )
    parser.add_argument(
        "--token-budget",
        type=int,
        default=DEFAULT_TOKEN_BUDGET,
        help="Phase 5 final Top-K token budget (accepted default 512).",
    )
    parser.add_argument(
        "--candidate-budget",
        type=int,
        default=DEFAULT_CANDIDATE_BUDGET,
        help="Phase 5 leader candidate pool size (accepted default 2048).",
    )
    parser.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE)
    parser.add_argument(
        "--warmup-full-layers",
        type=int,
        default=DEFAULT_WARMUP_FULL_LAYERS,
        help="Leading layers forced to full search (accepted default 0).",
    )
    parser.add_argument(
        "--sink-blocks",
        type=int,
        default=DEFAULT_SINK_BLOCKS,
        help="Mandatory sink blocks (accepted default 1).",
    )
    parser.add_argument(
        "--default-follower-mode",
        choices=("reindex", "reuse"),
        default="reindex",
        help="Phase 5 follower mode for every arm (accepted default reindex).",
    )
    parser.add_argument(
        "--non-strict-validation",
        dest="strict_validation",
        action="store_false",
        default=True,
        help="Disable CandidateCache strict validation (default: strict ON).",
    )
    parser.add_argument("--query-chunk", type=int, default=DEFAULT_QUERY_CHUNK)
    parser.add_argument("--lm-head-chunk", type=int, default=DEFAULT_LM_HEAD_CHUNK)
    parser.add_argument(
        "--depths",
        nargs="+",
        type=float,
        default=list(DEFAULT_DEPTHS),
        help="Passkey needle depths (fractions of the haystack).",
    )
    parser.add_argument(
        "--retrieval-seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_RETRIEVAL_SEEDS),
    )
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument(
        "--skip-passkey",
        action="store_true",
        default=False,
        help="Skip Passkey generation (EM flags stay null, never silently passing).",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default=None, help="cpu / cuda / xpu (default: auto-detect)."
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "bfloat16", "float16"),
        default="auto",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        default=False,
        help="Allow --split test for a final report (selection must use dev).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_ablation(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
