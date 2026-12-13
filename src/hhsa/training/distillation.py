"""Stage A Dense KL distillation trainer for Phase 2 (r=1) & Phase 3 (r>1) Indexers."""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import random
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from hhsa.adapters.base import BaseModelAdapter
from hhsa.eval.phase7_portability import HOSTS
from hhsa.training.host_loading import load_host_backbone
from hhsa.core.compressor import aggregate_teacher_to_blocks, compress_keys_to_blocks
from hhsa.core.contracts import AttentionInputs, AttentionOutput, validate_attention_inputs
from hhsa.core.indexer import IndexerBank, IndexerConfig, compute_indexer_kl_loss
from hhsa.core.observer import AttentionObserver
from hhsa.core.sparse_attention import IndexedSparseAttentionBackend, SparseEvalDiagnostics
from hhsa.eval.dataset_builder import load_corpus_split
from hhsa.eval.nll import compute_batch_nll, prepare_nll_batch
from hhsa.kernels.torch_reference import dense_attention_reference, repeat_kv
from hhsa.utils.batch_tuner import probe_optimal_batch_size
from hhsa.utils.device import (
    empty_cache,
    get_device,
    get_environment_info,
    is_wddm_display_gpu,
    max_memory_allocated,
    max_memory_reserved,
    parse_batch_size_arg,
    reset_peak_memory_stats,
    set_seed,
    synchronize,
)
from hhsa.utils.run_log import (
    checkpoint_artifacts,
    hash_file_sha256,
    make_run_record,
    save_json,
    save_run_manifest,
)


# ---------------------------------------------------------------------------
# Strict training resume (Wave 2 Step 2a / Candidate D1)
#
# `trainer_state.pt` is paired with `indexer.pt` and captures everything needed
# to continue a run bit-exactly: optimizer state, LR/step/token counters, the
# consumed data cursor, Python/NumPy/PyTorch RNG states, and the SHA-256 of the
# paired weights. Weights-only warm starts (`--resume-checkpoint`) deliberately
# keep the legacy behaviour and do NOT consume this state.
# ---------------------------------------------------------------------------
TRAINER_STATE_FILENAME = "trainer_state.pt"
TRAINER_STATE_FORMAT = "hhsa.training.trainer_state"
TRAINER_STATE_VERSION = 1
CHECKPOINT_ARTIFACT_NAMES: tuple[str, ...] = ("indexer.pt", "indexer_best.pt", TRAINER_STATE_FILENAME)
_TRAINER_STATE_REQUIRED_KEYS = (
    "optimizer",
    "opt_step",
    "tokens_seen",
    "data_cursor",
    "rng",
    "indexer_sha256",
    "seed",
    "config",
)


def _cpu_tree(value: Any) -> Any:
    """Recursively move tensors inside a checkpoint payload to CPU."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu")
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    return value


def _capture_numpy_rng_state() -> dict[str, Any] | None:
    try:
        import numpy as np
    except Exception:  # pragma: no cover - numpy is a declared project dependency
        return None
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "name": str(name),
        "keys": [int(key) for key in np.asarray(keys).tolist()],
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached),
    }


def _restore_numpy_rng_state(payload: dict[str, Any]) -> None:
    try:
        import numpy as np
    except Exception:  # pragma: no cover
        return
    keys = np.asarray(payload["keys"], dtype=np.uint32)
    np.random.set_state(
        (
            str(payload.get("name", "MT19937")),
            keys,
            int(payload["pos"]),
            int(payload["has_gauss"]),
            float(payload["cached_gaussian"]),
        )
    )


def _capture_torch_device_rng_states() -> dict[str, list[torch.Tensor]]:
    states: dict[str, list[torch.Tensor]] = {}
    if torch.cuda.is_available():
        states["cuda"] = [state.detach().to("cpu") for state in torch.cuda.get_rng_state_all()]
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and getattr(xpu, "is_available", lambda: False)():
        states["xpu"] = [state.detach().to("cpu") for state in xpu.get_rng_state_all()]
    return states


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA/XPU RNG states for exact resume."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state().detach().to("cpu"),
    }
    numpy_state = _capture_numpy_rng_state()
    if numpy_state is not None:
        state["numpy"] = numpy_state
    state.update(_capture_torch_device_rng_states())
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore RNG state captured by :func:`capture_rng_state`."""
    if "python" not in state or "torch_cpu" not in state:
        raise ValueError("trainer_state.pt 'rng' payload is missing python/torch_cpu entries")
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"].detach().to("cpu"))
    if state.get("numpy") is not None:
        _restore_numpy_rng_state(state["numpy"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.detach().to("cpu") for item in state["cuda"]])
    xpu = getattr(torch, "xpu", None)
    if "xpu" in state and xpu is not None and getattr(xpu, "is_available", lambda: False)():
        xpu.set_rng_state_all([item.detach().to("cpu") for item in state["xpu"]])


def fingerprint_token_windows(windows: Sequence[Sequence[int]]) -> str:
    """Deterministic SHA-256 over token windows used to reject corpus drift on strict resume."""
    digest = hashlib.sha256()
    for window in windows:
        digest.update(len(window).to_bytes(8, "little", signed=False))
        digest.update(array.array("q", (int(token) for token in window)).tobytes())
    return digest.hexdigest()


def capture_pending_gradients(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
) -> dict[str, torch.Tensor]:
    """Capture not-yet-stepped gradients so a mid-accumulation checkpoint resumes exactly."""
    return {
        name: param.grad.detach().to("cpu").clone()
        for name, param in named_parameters
        if param.grad is not None
    }


def restore_pending_gradients(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    pending: dict[str, torch.Tensor] | None,
    *,
    device: torch.device,
) -> None:
    if not pending:
        return
    params = {name: param for name, param in named_parameters}
    unknown = sorted(set(pending) - set(params))
    if unknown:
        raise ValueError(f"trainer_state.pt pending_gradients references unknown parameters: {unknown[:3]}")
    for name, grad in pending.items():
        param = params[name]
        param.grad = grad.to(device=device, dtype=param.dtype).clone()


def build_trainer_state(
    *,
    trainer: str,
    run_id: str,
    seed: int,
    config: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    lr: float,
    opt_step: int,
    tokens_seen: int,
    stage_tokens_seen: int,
    data_cursor: dict[str, Any],
    indexer_checkpoint: Path,
    scheduler: dict[str, Any] | None = None,
    best_metric: float | None = None,
    best_metric_name: str | None = None,
    extra: dict[str, Any] | None = None,
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]] | None = None,
) -> dict[str, Any]:
    """Build a portable strict-resume state payload paired with `indexer_checkpoint`."""
    checkpoint = Path(indexer_checkpoint)
    if not checkpoint.is_file():
        raise ValueError(f"Cannot capture trainer_state: paired checkpoint not found: {checkpoint}")
    state: dict[str, Any] = {
        "format": TRAINER_STATE_FORMAT,
        "state_version": TRAINER_STATE_VERSION,
        "trainer": str(trainer),
        "run_id": str(run_id),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": int(seed),
        "config": _cpu_tree(config),
        "optimizer_name": type(optimizer).__name__,
        "optimizer": _cpu_tree(optimizer.state_dict()),
        "lr": float(lr),
        "opt_step": int(opt_step),
        "tokens_seen": int(tokens_seen),
        "stage_tokens_seen": int(stage_tokens_seen),
        "data_cursor": _cpu_tree(data_cursor),
        "rng": capture_rng_state(),
        "indexer_checkpoint": checkpoint.name,
        "indexer_sha256": hash_file_sha256(checkpoint),
        "indexer_bytes": int(checkpoint.stat().st_size),
        "scheduler": scheduler or {},
        "best_metric": best_metric,
        "best_metric_name": best_metric_name,
        "extra": _cpu_tree(extra or {}),
        "pending_gradients": {},
    }
    if named_parameters is not None:
        state["pending_gradients"] = capture_pending_gradients(named_parameters)
    return state


def save_trainer_state(path: Path, state: dict[str, Any]) -> Path:
    """Atomically write `trainer_state.pt`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(state, tmp_path)
    tmp_path.replace(path)
    return path


def load_trainer_state(path: Path) -> dict[str, Any]:
    """Load and validate a `trainer_state.pt` payload (weights-only, no arbitrary pickle)."""
    state_path = Path(path)
    if not state_path.is_file():
        raise ValueError(f"trainer_state.pt not found: {state_path}")
    payload = torch.load(state_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"trainer_state.pt at {state_path} did not contain a mapping")
    if payload.get("format") != TRAINER_STATE_FORMAT:
        raise ValueError(
            f"{state_path} is not an HHSA trainer_state.pt (format={payload.get('format')!r})"
        )
    version = int(payload.get("state_version", -1))
    if version != TRAINER_STATE_VERSION:
        raise ValueError(
            f"Unsupported trainer_state.pt version {version} at {state_path}; expected {TRAINER_STATE_VERSION}"
        )
    missing = [key for key in _TRAINER_STATE_REQUIRED_KEYS if key not in payload]
    if missing:
        raise ValueError(f"trainer_state.pt at {state_path} is missing required keys: {missing}")
    return payload


def normalize_sha256(value: str) -> str:
    """Validate and normalize a SHA-256 hex digest."""
    text = str(value).strip().lower()
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        raise ValueError(f"Invalid SHA-256 digest {value!r}; expected 64 hexadecimal characters")
    return text


def verify_checkpoint_sha256(path: Path, expected: str | None, *, context: str) -> str:
    """Return the checkpoint SHA-256 and raise `ValueError` on a mismatch."""
    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise ValueError(f"{context}: checkpoint not found: {checkpoint}")
    actual = hash_file_sha256(checkpoint)
    if expected is not None:
        expected_norm = normalize_sha256(expected)
        if actual != expected_norm:
            raise ValueError(
                f"SHA-256 mismatch for {context} {checkpoint}: expected {expected_norm}, actual {actual}"
            )
    return actual


def _indexer_path_from_state(state: dict[str, Any], state_path: Path) -> Path:
    name = str(state.get("indexer_checkpoint") or "indexer.pt")
    recorded = Path(name)
    if recorded.is_absolute() and recorded.is_file():
        return recorded
    sibling = state_path.parent / recorded.name
    if sibling.is_file():
        return sibling
    raise ValueError(
        f"Paired indexer checkpoint {name!r} recorded in {state_path} was not found next to it"
    )


def resolve_resume_inputs(
    *,
    resume_checkpoint: Path | None = None,
    resume_state: Path | None = None,
    resume_dir: Path | None = None,
    resume_indexer_override: Path | None = None,
    expect_checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    """Resolve weights-only warm start vs. strict `trainer_state.pt` resume sources.

    Exactly one of `resume_checkpoint`, `resume_state`, or `resume_dir` may be
    supplied. A `resume_dir` without `trainer_state.pt` falls back to a legacy
    weights-only warm start from its `indexer.pt`. When `resume_indexer_override`
    is supplied alongside `resume_state` (e.g. archived `stage0_L8192_indexer.pt`
    with matching `stage0_L8192_trainer_state.pt`), `expect_checkpoint_sha256` is
    required and verified against the override file.
    """
    provided = [
        name
        for name, value in (
            ("resume_checkpoint", resume_checkpoint),
            ("resume_state", resume_state),
            ("resume_dir", resume_dir),
        )
        if value is not None
    ]
    if len(provided) > 1:
        raise ValueError(f"Resume sources are mutually exclusive; got {', '.join(provided)}")
    expected = normalize_sha256(expect_checkpoint_sha256) if expect_checkpoint_sha256 is not None else None

    state_path: Path | None = None
    state: dict[str, Any] | None = None
    indexer_path: Path | None = None
    using_indexer_override = False
    if resume_dir is not None:
        directory = Path(resume_dir)
        if not directory.is_dir():
            raise ValueError(f"resume_dir is not a directory: {directory}")
        candidate_state = directory / TRAINER_STATE_FILENAME
        candidate_indexer = directory / "indexer.pt"
        if candidate_state.is_file():
            state_path = candidate_state
            state = load_trainer_state(candidate_state)
        if candidate_indexer.is_file():
            indexer_path = candidate_indexer
        elif state is not None:
            assert state_path is not None
            indexer_path = _indexer_path_from_state(state, state_path)
        else:
            raise ValueError(
                f"No {TRAINER_STATE_FILENAME} or indexer.pt found in resume_dir {directory}"
            )
    elif resume_state is not None:
        state_path = Path(resume_state)
        state = load_trainer_state(state_path)
        if resume_indexer_override is not None:
            indexer_path = Path(resume_indexer_override)
            using_indexer_override = True
        else:
            indexer_path = _indexer_path_from_state(state, state_path)
    elif resume_checkpoint is not None:
        indexer_path = Path(resume_checkpoint)

    if resume_indexer_override is not None and not using_indexer_override:
        raise ValueError("--resume-indexer-checkpoint requires --resume / resume_state")

    if indexer_path is not None and not indexer_path.is_file():
        raise ValueError(f"Resume checkpoint not found: {indexer_path}")

    resumed_sha: str | None = None
    strict = False
    if state is not None:
        assert state_path is not None and indexer_path is not None
        if using_indexer_override:
            if expected is None:
                raise ValueError(
                    "--resume-indexer-checkpoint requires --expect-checkpoint-sha256 "
                    "to verify the overridden indexer checkpoint"
                )
            resumed_sha = verify_checkpoint_sha256(
                indexer_path, expected, context="strict-resume override indexer checkpoint"
            )
        else:
            stored_sha = state.get("indexer_sha256")
            if not stored_sha:
                raise ValueError(
                    f"{state_path} is missing 'indexer_sha256'; strict resume cannot verify {indexer_path}"
                )
            resumed_sha = verify_checkpoint_sha256(
                indexer_path, str(stored_sha), context="strict-resume indexer checkpoint"
            )
            if expected is not None and expected != resumed_sha:
                raise ValueError(
                    f"--expect-checkpoint-sha256 mismatch for strict resume: expected {expected}, actual {resumed_sha}"
                )
        strict = True
    elif indexer_path is not None:
        resumed_sha = verify_checkpoint_sha256(
            indexer_path, expected, context="resume checkpoint"
        )
    elif expected is not None:
        raise ValueError(
            "--expect-checkpoint-sha256 requires --resume-checkpoint, --resume-state, or --resume-dir"
        )

    return {
        "strict": strict,
        "state": state,
        "state_path": state_path,
        "indexer_path": indexer_path,
        "resumed_from_sha256": resumed_sha,
    }


def validate_strict_resume_state(
    state: dict[str, Any],
    *,
    trainer: str,
    seed: int,
    run_config: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    """Reject strict resume when the run identity would silently diverge."""
    if state.get("trainer") != trainer:
        raise ValueError(
            f"trainer_state.pt belongs to trainer {state.get('trainer')!r}, not {trainer!r}"
        )
    if int(state.get("seed", -1)) != int(seed):
        raise ValueError(
            f"Strict resume seed mismatch: trainer_state.pt seed={state.get('seed')} != requested {seed}"
        )
    stored_config = dict(state.get("config") or {})
    for key, value in run_config.items():
        if key not in stored_config:
            continue
        if stored_config[key] != value:
            raise ValueError(
                f"Strict resume config mismatch for {key!r}: trainer_state.pt has "
                f"{stored_config[key]!r}, current run has {value!r}"
            )
    stored_extra = dict(state.get("extra") or {})
    for key, value in (extra or {}).items():
        if key in stored_extra and stored_extra[key] != value:
            raise ValueError(
                f"Strict resume integrity mismatch for {key!r}: trainer_state.pt has "
                f"{stored_extra[key]!r}, current run has {value!r}"
            )


def strict_resume_batch_index(
    state: dict[str, Any], batch_sizes: Sequence[int]
) -> tuple[int, int]:
    """Validate `data_cursor` against the current batch plan and return `(batch, sample)`."""
    cursor = dict(state.get("data_cursor") or {})
    if cursor.get("kind", "batch") != "batch":
        raise ValueError(f"Unsupported trainer_state data_cursor kind: {cursor.get('kind')!r}")
    next_batch = int(cursor.get("next_batch_index", 0))
    if next_batch < 0 or next_batch > len(batch_sizes):
        raise ValueError(
            f"trainer_state data_cursor next_batch_index={next_batch} is outside the current "
            f"batch plan [0, {len(batch_sizes)}]"
        )
    next_sample = int(sum(int(size) for size in batch_sizes[:next_batch]))
    stored_sample = cursor.get("next_sample_index")
    if stored_sample is not None and int(stored_sample) != next_sample:
        raise ValueError(
            f"trainer_state data_cursor next_sample_index={int(stored_sample)} is inconsistent "
            f"with batch plan position {next_batch} (expected {next_sample})"
        )
    return next_batch, next_sample


class DenseDistillationBackend:
    """Computes dense teacher output under no_grad while backpropping Indexer KL chunk-by-chunk."""

    def __init__(
        self,
        indexer_bank: IndexerBank,
        *,
        grad_accum_steps: int = 1,
        backward_enabled: bool = True,
        teacher_pool: str | None = None,
    ) -> None:
        self.indexer_bank = indexer_bank
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.backward_enabled = backward_enabled
        self.teacher_pool = str(teacher_pool or indexer_bank.config.teacher_pool)
        self.last_layer_kl: dict[int, float] = {}
        self.last_layer_active_counts: dict[int, int] = {}

    def reset_step_stats(self) -> None:
        self.last_layer_kl.clear()
        self.last_layer_active_counts.clear()

    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        validate_attention_inputs(inputs)
        if not self.indexer_bank.has_layer(inputs.layer_idx):
            return dense_attention_reference(
                inputs, query_chunk_size=query_chunk_size, observer=observer
            )
        if inputs.hidden_states is None:
            raise ValueError("DenseDistillationBackend requires inputs.hidden_states.")
        if inputs.hidden_states.shape[1] != inputs.key.shape[2]:
            raise ValueError(
                f"Stage A distillation requires Tq==Tk (hidden {inputs.hidden_states.shape[1]} != Tk {inputs.key.shape[2]})"
            )

        layer_idx = int(inputs.layer_idx)
        layer_indexer = self.indexer_bank.get_layer(layer_idx)
        r = int(self.indexer_bank.config.block_size)
        b, hq, tq, _d = inputs.query.shape
        _bk, hkv, _tk, _dk = inputs.key.shape
        dv = inputs.value.shape[-1]
        n_rep = hq // hkv

        logical_causal = (
            (inputs.query_positions[:, :, None] >= 0)
            & (inputs.key_positions[:, None, :] >= 0)
            & (inputs.key_positions[:, None, :] <= inputs.query_positions[:, :, None])
        )
        effective_mask = inputs.valid_mask & logical_causal

        with torch.no_grad():
            k_rep = repeat_kv(inputs.key, n_rep)
            v_rep = repeat_kv(inputs.value, n_rep)
            k_rep_t = k_rep.transpose(2, 3)

        if query_chunk_size is None or query_chunk_size <= 0 or tq <= query_chunk_size:
            chunk_bounds = [(0, tq)]
        else:
            chunk_bounds = [
                (start, min(start + query_chunk_size, tq))
                for start in range(0, tq, query_chunk_size)
            ]

        out_full = torch.empty((b, hq, tq, dv), dtype=inputs.query.dtype, device=inputs.query.device)
        attn_chunks: list[torch.Tensor] | None = [] if inputs.return_attn_probs else None

        with torch.enable_grad():
            hidden = inputs.hidden_states.detach()
            if r == 1:
                k_full = layer_indexer.project_k(hidden, inputs.key_positions)
                total_active = int((effective_mask.sum(dim=-1) >= 2).sum().item())
                loss_scale = 1.0 / (max(1, total_active) * self.grad_accum_steps)
                if self.backward_enabled and k_full.requires_grad:
                    k_leaf = k_full.detach().requires_grad_(True)
                else:
                    k_leaf = k_full
                comp = None
            else:
                raw_k = layer_indexer.project_k_raw(hidden)
                comp = compress_keys_to_blocks(
                    raw_k,
                    inputs.query_positions,
                    inputs.key_positions,
                    effective_mask,
                    r,
                    k_norm=layer_indexer.k_norm,
                    rope_theta=layer_indexer.config.rope_theta,
                    rotary_dim=layer_indexer.config.rotary_dim,
                    pre_pool_k_norm=layer_indexer.config.pre_pool_k_norm,
                    rms_norm_eps=layer_indexer.config.rms_norm_eps,
                )
                total_active = int((comp.block_eligible_mask.sum(dim=-1) >= 2).sum().item())
                loss_scale = 1.0 / (max(1, total_active) * self.grad_accum_steps)
                k_full = comp.block_keys
                if comp.num_blocks > 0 and self.backward_enabled and k_full.requires_grad:
                    k_leaf = k_full.detach().requires_grad_(True)
                else:
                    k_leaf = k_full
                k_blk_all = torch.div(inputs.key_positions, r, rounding_mode="floor")

            layer_kl_sum = 0.0
            layer_active_cnt = 0

            for start, end in chunk_bounds:
                with torch.no_grad():
                    q_chunk = inputs.query[:, :, start:end, :]
                    q_pos_chunk = inputs.query_positions[:, start:end]
                    mask_chunk = effective_mask[:, start:end, :]

                    scores = torch.matmul(q_chunk, k_rep_t) * inputs.scaling
                    dense_scores_fp32 = scores.to(torch.float32).masked_fill(
                        ~mask_chunk[:, None, :, :], float("-inf")
                    )
                    has_valid = mask_chunk[:, None, :, :].any(dim=-1, keepdim=True)
                    dense_probs_fp32 = torch.softmax(dense_scores_fp32, dim=-1)
                    dense_probs_fp32 = torch.where(
                        has_valid, dense_probs_fp32, torch.zeros_like(dense_probs_fp32)
                    )
                    teacher_a = dense_probs_fp32.mean(dim=1)  # [B, Tq_c, Tk]

                    if observer is not None:
                        observer.on_attention_chunk(
                            layer_idx, q_pos_chunk, inputs.key_positions, dense_probs_fp32, mask_chunk
                        )
                    probs = dense_probs_fp32.to(inputs.query.dtype)
                    out_full[:, :, start:end, :] = torch.matmul(probs, v_rep)
                    if attn_chunks is not None:
                        attn_chunks.append(probs)

                if r == 1:
                    idx_scores = layer_indexer.score_chunk(hidden[:, start:end, :], q_pos_chunk, k_leaf)
                    kl_sum, active_cnt = compute_indexer_kl_loss(idx_scores, teacher_a, mask_chunk)
                else:
                    assert comp is not None
                    if comp.num_blocks == 0:
                        continue
                    q_blk_c = torch.div(q_pos_chunk, r, rounding_mode="floor")
                    comp_valid_c = mask_chunk & (k_blk_all[:, None, :] < q_blk_c[:, :, None])
                    blk_elig_c = comp.block_eligible_mask[:, start:end, :]
                    teacher_blk = aggregate_teacher_to_blocks(
                        teacher_a,
                        comp_valid_c,
                        comp.token_to_block,
                        comp.num_blocks,
                        blk_elig_c,
                        block_size=r,
                        is_contiguous=comp.is_contiguous_blocks,
                        mode=self.teacher_pool,
                    )
                    idx_scores = layer_indexer.score_chunk(hidden[:, start:end, :], q_pos_chunk, k_leaf)
                    kl_sum, active_cnt = compute_indexer_kl_loss(idx_scores, teacher_blk, blk_elig_c)

                layer_kl_sum += float(kl_sum.detach().item())
                layer_active_cnt += active_cnt
                if self.backward_enabled and active_cnt > 0:
                    (kl_sum * loss_scale).backward()

            if self.backward_enabled and k_full.requires_grad and k_leaf.grad is not None and (r == 1 or (comp is not None and comp.num_blocks > 0)):
                k_full.backward(k_leaf.grad)

        self.last_layer_kl[layer_idx] = (
            layer_kl_sum / layer_active_cnt if layer_active_cnt > 0 else 0.0
        )
        self.last_layer_active_counts[layer_idx] = layer_active_cnt

        return AttentionOutput(
            output=out_full,
            selected_positions=None,
            diagnostics={"attn_weights": torch.cat(attn_chunks, dim=2) if attn_chunks is not None else None},
        )


def compute_backbone_fingerprint(model: torch.nn.Module) -> str:
    """Compute a deterministic SHA-256 checksum over all Backbone parameter bytes."""
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda x: x[0]):
        h.update(name.encode("utf-8"))
        # Read contiguous CPU bytes cleanly without altering weights
        t_cpu = param.detach().to("cpu").contiguous().view(torch.uint8)
        h.update(t_cpu.numpy().tobytes())
    return h.hexdigest()


def _select_screen_docs(docs: list[dict[str, Any]], per_domain: int, seq_len: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for dom in ("en", "ja", "code"):
        cands = [d for d in docs if d["domain"] == dom and int(d["token_count"]) >= seq_len]
        out.extend(cands[:per_domain])
    return out


def tokenize_train_corpus_docs(
    train_jsonl: Path,
    tokenizer: Any,
) -> list[tuple[str, list[int]]]:
    """Tokenize every document in `train_jsonl` once into `(domain, token_ids)` pairs."""
    docs: list[tuple[str, list[int]]] = []
    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            ids = tokenizer.encode(rec["text"], add_special_tokens=False)
            docs.append((str(rec["domain"]), [int(x) for x in ids]))
    return docs


def build_train_token_windows_from_docs(
    tokenized_docs: Sequence[tuple[str, Sequence[int]]],
    *,
    seq_len: int,
    seed: int,
) -> list[list[int]]:
    """Slice pre-tokenized `(domain, token_ids)` docs into non-overlapping `seq_len` windows."""
    by_dom: dict[str, list[list[int]]] = {"en": [], "ja": [], "code": []}
    for dom, ids in tokenized_docs:
        n_win = len(ids) // seq_len
        if n_win <= 0:
            continue
        bucket = by_dom.setdefault(str(dom), [])
        for wi in range(n_win):
            bucket.append(list(ids[wi * seq_len : (wi + 1) * seq_len]))

    rng = random.Random(seed)
    ordered_domains = ["en", "ja", "code"] + sorted(
        d for d in by_dom if d not in ("en", "ja", "code")
    )
    buckets = [by_dom[d] for d in ordered_domains if by_dom[d]]
    for b in buckets:
        rng.shuffle(b)

    interleaved: list[list[int]] = []
    idx = 0
    while True:
        added = False
        for b in buckets:
            if idx < len(b):
                interleaved.append(b[idx])
                added = True
        if not added:
            break
        idx += 1
    return interleaved


def build_train_token_windows(
    train_jsonl: Path,
    tokenizer: Any,
    *,
    seq_len: int,
    seed: int,
) -> list[list[int]]:
    """Slice train docs into non-overlapping `seq_len` token windows, domain-balanced and shuffled."""
    tokenized_docs = tokenize_train_corpus_docs(train_jsonl, tokenizer)
    return build_train_token_windows_from_docs(tokenized_docs, seq_len=seq_len, seed=seed)


def _cosine_warmup_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


@torch.no_grad()
def _evaluate_validation_screen(
    *,
    model: torch.nn.Module,
    adapter: BaseModelAdapter,
    tokenizer: Any,
    indexer_bank: IndexerBank,
    val_docs: list[dict[str, Any]],
    seq_len: int,
    token_budget: int,
    block_size: int = 1,
    teacher_pool: str = "sum",
    lm_head_chunk_size: int,
    query_chunk_size: int,
    cooldown_s: float,
    device: torch.device,
    batch_size: int | str = "auto",
) -> dict[str, Any]:
    prev_backend = adapter.attention_backend
    was_training = indexer_bank.training
    indexer_bank.eval()
    diag = SparseEvalDiagnostics(
        token_budget=token_budget,
        block_size=block_size,
        teacher_pool=teacher_pool,
        collect_quantiles=True,
    )
    eval_backend = IndexedSparseAttentionBackend(
        indexer_bank=indexer_bank, token_budget=token_budget, diagnostics=diag
    )
    adapter.set_attention_backend(eval_backend)
    adapter.set_query_chunk_size(query_chunk_size)

    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    if val_docs:
        sample_ids = tokenizer.encode(val_docs[0]["text"], add_special_tokens=False)[:seq_len]

        def _probe_val(cand_b: int, qc_probe: int) -> None:
            adapter.set_query_chunk_size(qc_probe)
            ids_t, mask_t = prepare_nll_batch([sample_ids] * cand_b, device, pad_token_id=pad_id)
            _ = compute_batch_nll(
                model, ids_t, attention_mask=mask_t, lm_head_chunk_size=lm_head_chunk_size
            )

        probe = probe_optimal_batch_size(
            device=device,
            mode=f"idx_val_r{block_size}",
            seq_len=seq_len,
            probe_fn=_probe_val,
            requested_batch_size=batch_size,
            configured_query_chunk_size=query_chunk_size,
            configured_cooldown_s=cooldown_s,
            max_items=len(val_docs),
            profile_key=f"ival_r{block_size}_{type(model).__name__}",
            cleanup_fn=lambda: (adapter.reset_state(), diag.reset()),
        )
        eff_b = max(1, probe.batch_size)
        eff_cooldown = probe.cooldown_s
        adapter.set_query_chunk_size(probe.query_chunk_size)
        diag.reset()
    else:
        eff_b = 1
        eff_cooldown = cooldown_s

    total_loss_sum = 0.0
    total_tokens = 0
    try:
        for b_start in range(0, len(val_docs), eff_b):
            b_docs = val_docs[b_start : b_start + eff_b]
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
            synchronize(device)
            for nll, n_tok in batch_res:
                total_loss_sum += nll * n_tok
                total_tokens += n_tok
            if eff_cooldown > 0.0:
                time.sleep(eff_cooldown)
    finally:
        adapter.set_attention_backend(prev_backend)
        adapter.set_query_chunk_size(query_chunk_size)
        if was_training:
            indexer_bank.train()

    g = diag.summary().get("global") or {}
    val_nll = total_loss_sum / max(1, total_tokens)
    return {
        "val_nll": val_nll,
        "val_ppl": math.exp(val_nll),
        "val_kl": g.get("kl_mean"),
        "val_mass_recall_eligible": g.get("mass_recall_eligible_mean"),
        "val_mass_recall_p05": g.get("mass_recall_eligible_p05"),
        "val_candidate_recall_eligible": g.get("candidate_recall_eligible_mean"),
        "val_candidate_recall_p05": g.get("candidate_recall_eligible_p05"),
        "val_token_oracle_recall_eligible": g.get("token_oracle_recall_eligible_mean"),
        "val_scored_candidates_eligible": g.get("scored_candidates_eligible_mean"),
        "val_score_target_reduction_ratio": g.get("score_target_reduction_ratio"),
    }


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_distillation(
    *,
    config_path: Path,
    run_id: str,
    max_tokens: int,
    seed: int,
    seq_len: int | None = None,
    lr: float | None = None,
    grad_accum_steps: int | None = None,
    eval_every_tokens: int | None = None,
    max_step_seconds: float | None = None,
    block_size: int | None = None,
    head_dim: int | None = None,
    teacher_pool: str | None = None,
    out_dir: Path | None = None,
    resume_checkpoint: Path | None = None,
    resume_state: Path | None = None,
    resume_dir: Path | None = None,
    expect_checkpoint_sha256: str | None = None,
    max_opt_steps: int | None = None,
    no_val_during_train: bool = False,
    batch_size: int | str = "auto",
    lr_scale: bool = True,
    cooldown_ms: float | None = None,
    prefer_device: str | None = None,
    host: str | None = None,
    model_root: Path | None = None,
) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if max_opt_steps is not None and int(max_opt_steps) < 1:
        raise ValueError(f"max_opt_steps must be >= 1 when provided, got {max_opt_steps}")
    resume = resolve_resume_inputs(
        resume_checkpoint=resume_checkpoint,
        resume_state=resume_state,
        resume_dir=resume_dir,
        expect_checkpoint_sha256=expect_checkpoint_sha256,
    )
    strict_state = resume["state"]
    resume_source_path = resume["indexer_path"]

    phase = int(cfg.get("phase", 2))
    set_seed(seed)
    device = get_device(prefer_device)
    env_info = get_environment_info(device)
    default_root = "runs/phase3_qsa" if phase == 3 else "runs/phase2_indexer"
    run_dir = out_dir if out_dir is not None else Path(default_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    curve_path = run_dir / "train_curve.jsonl"
    if curve_path.exists() and not resume["strict"]:
        curve_path.unlink()

    model_repo = cfg["model"]["repo_id"]
    model_rev = cfg["model"]["revision"]
    t_cfg = cfg["training"]
    i_cfg = cfg["indexer"]
    safety = cfg.get("gpu_safety", {})
    eff_seq_len = int(seq_len) if seq_len is not None else int(t_cfg["seq_len"])
    grad_accum = int(grad_accum_steps) if grad_accum_steps is not None else int(t_cfg["grad_accum_steps"])
    eff_lr = float(lr) if lr is not None else float(t_cfg["lr"])
    eff_block_size = int(block_size) if block_size is not None else int(i_cfg.get("block_size", 1))
    eff_head_dim = int(head_dim) if head_dim is not None else int(i_cfg["head_dim"])
    eff_teacher_pool = str(teacher_pool) if teacher_pool is not None else str(i_cfg.get("teacher_pool", "sum"))
    block_rope_position = str(i_cfg.get("block_rope_position", "start"))
    eff_partial_rotary = float(i_cfg.get("partial_rotary_factor", 1.0))
    eff_pre_pool_k_norm = bool(i_cfg.get("pre_pool_k_norm", False))

    seq_len = eff_seq_len
    lr = eff_lr
    min_lr_ratio = float(t_cfg["min_lr_ratio"])
    warmup_ratio = float(t_cfg["warmup_ratio"])
    weight_decay = float(t_cfg["weight_decay"])
    betas = tuple(float(b) for b in t_cfg["betas"])
    grad_clip = float(t_cfg["grad_clip_norm"])
    eval_every_tokens = (
        int(eval_every_tokens) if eval_every_tokens is not None else int(t_cfg["eval_every_tokens"])
    )
    log_every_steps = int(t_cfg["log_every_steps"])

    step_cooldown_s = (
        float(cooldown_ms) / 1000.0
        if cooldown_ms is not None
        else float(safety.get("inter_step_cooldown_ms", 50)) / 1000.0
    )
    doc_cooldown_s = (
        float(cooldown_ms) / 1000.0
        if cooldown_ms is not None
        else float(safety.get("inter_doc_cooldown_ms", 100)) / 1000.0
    )
    max_vram_frac = (
        float(safety.get("max_vram_fraction", 0.75))
        if is_wddm_display_gpu(device)
        else 0.90
    )
    max_step_s = (
        float(max_step_seconds)
        if max_step_seconds is not None
        else (
            float(safety.get("max_safe_step_seconds", 15.0))
            if is_wddm_display_gpu(device)
            else 120.0
        )
    )
    qc = int(safety.get("chunk_sizes", {}).get(str(seq_len), 256))
    vram_total = env_info.get("vram_total_bytes")

    dtype = torch.bfloat16 if device.type in ("xpu", "cuda") else torch.float32
    host_bb = load_host_backbone(
        host_key=host,
        model_repo=model_repo,
        model_rev=model_rev,
        model_root=model_root,
        device=device,
        dtype=dtype,
        query_chunk_size=qc,
    )
    tokenizer = host_bb.tokenizer
    model = host_bb.model
    model_sha = host_bb.model_sha
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    backbone_sha_before = compute_backbone_fingerprint(model)

    adapter = host_bb.adapter
    spec = adapter.get_model_spec(model)

    prev_tokens_seen = 0
    if resume_source_path is not None:
        indexer_bank, _meta = IndexerBank.load_checkpoint(resume_source_path, map_location=device)
        indexer_bank = indexer_bank.to(device=device, dtype=torch.float32)
        if indexer_bank.config.block_size != eff_block_size:
            raise ValueError(
                f"Checkpoint block_size={indexer_bank.config.block_size} != requested {eff_block_size}"
            )
        if head_dim is not None and indexer_bank.config.head_dim != eff_head_dim:
            raise ValueError(
                f"Checkpoint head_dim={indexer_bank.config.head_dim} != requested {eff_head_dim}"
            )
        if teacher_pool is not None and indexer_bank.config.teacher_pool != eff_teacher_pool:
            raise ValueError(
                f"Checkpoint teacher_pool={indexer_bank.config.teacher_pool} != requested {eff_teacher_pool}"
            )
        eff_head_dim = indexer_bank.config.head_dim
        eff_teacher_pool = indexer_bank.config.teacher_pool
        eff_partial_rotary = indexer_bank.config.partial_rotary_factor
        eff_pre_pool_k_norm = indexer_bank.config.pre_pool_k_norm
        prev_tokens_seen = int(_meta.get("tokens_seen", 0))
        if strict_state is not None:
            validate_strict_resume_state(
                strict_state,
                trainer="distillation",
                seed=seed,
                run_config={
                    "seq_len": int(seq_len),
                    "block_size": int(eff_block_size),
                    "head_dim": int(eff_head_dim),
                    "teacher_pool": str(eff_teacher_pool),
                    "grad_accum_steps": int(grad_accum),
                    "model_sha": str(model_sha),
                },
            )
            prev_tokens_seen = int(strict_state["tokens_seen"]) - int(
                strict_state.get("stage_tokens_seen", 0)
            )
            if prev_tokens_seen < 0:
                raise ValueError(
                    "trainer_state.pt tokens_seen is smaller than stage_tokens_seen; cannot resume"
                )
    else:
        idx_cfg = IndexerConfig(
            num_q_heads=int(i_cfg["num_q_heads"]),
            num_k_heads=int(i_cfg["num_k_heads"]),
            head_dim=eff_head_dim,
            use_head_weights=bool(i_cfg["use_head_weights"]),
            positive_head_weights=bool(i_cfg.get("positive_head_weights", True)),
            use_qk_norm=bool(i_cfg["use_qk_norm"]),
            rms_norm_eps=float(i_cfg.get("rms_norm_eps", 1e-6)),
            block_size=eff_block_size,
            teacher_pool=eff_teacher_pool,
            block_rope_position=block_rope_position,
            partial_rotary_factor=eff_partial_rotary,
            pre_pool_k_norm=eff_pre_pool_k_norm,
        )
        indexer_bank = IndexerBank.from_model_spec(
            spec, idx_cfg, sparse_layers=adapter.full_attention_layers(model)
        ).to(device=device, dtype=torch.float32)

    indexer_bank.train()
    distill_backend = DenseDistillationBackend(
        indexer_bank,
        grad_accum_steps=grad_accum,
        backward_enabled=True,
        teacher_pool=eff_teacher_pool,
    )
    adapter.set_attention_backend(distill_backend)
    adapter.install(model)

    train_jsonl = Path(cfg["train_corpus"]["output_dir"]) / "train.jsonl"
    windows = build_train_token_windows(train_jsonl, tokenizer, seq_len=seq_len, seed=seed)
    need_seqs = max(1, math.ceil(max_tokens / seq_len))
    if len(windows) < need_seqs:
        mult = math.ceil(need_seqs / len(windows))
        expanded: list[list[int]] = []
        for ep in range(mult):
            ep_wins = list(windows)
            random.Random(seed + 1000 + ep).shuffle(ep_wins)
            expanded.extend(ep_wins)
        train_seqs = expanded[:need_seqs]
    else:
        train_seqs = windows[:need_seqs]

    val_docs: list[dict[str, Any]] = []
    if not no_val_during_train:
        eval_cfg = cfg["eval_corpus"]
        dev_docs = load_corpus_split(Path(eval_cfg["dir"]), eval_cfg["split"])
        val_docs = _select_screen_docs(dev_docs, int(eval_cfg["screen_docs_per_domain"]), seq_len)

    optimizer = torch.optim.AdamW(
        indexer_bank.parameters(), lr=lr, betas=betas, weight_decay=weight_decay
    )
    optimizer.zero_grad(set_to_none=True)

    backbone_mod = model.model if hasattr(model, "model") else model
    token_budget = int(i_cfg["token_budget"])
    lm_chunk = int(cfg["eval"]["lm_head_chunk_size"])

    max_train_batch = max(1, min(8, len(train_seqs) // max(1, 120 * grad_accum)))
    sample_train_seq = train_seqs[0]

    def _probe_train(cand_b: int, qc_probe: int) -> None:
        adapter.set_query_chunk_size(qc_probe)
        distill_backend.reset_step_stats()
        p_ids = torch.tensor([sample_train_seq], dtype=torch.long, device=device).expand(
            cand_b, -1
        ).contiguous()
        with torch.no_grad():
            _ = backbone_mod(input_ids=p_ids, use_cache=False)
        optimizer.zero_grad(set_to_none=True)
        distill_backend.reset_step_stats()

    probe = probe_optimal_batch_size(
        device=device,
        mode=f"dense_train_r{eff_block_size}",
        seq_len=seq_len,
        probe_fn=_probe_train,
        requested_batch_size=batch_size,
        configured_query_chunk_size=qc,
        requested_cooldown_ms=cooldown_ms,
        configured_cooldown_s=step_cooldown_s,
        max_items=max_train_batch,
        max_batch_cap=max_train_batch,
        target_vram_fraction=min(0.80, max(0.55, max_vram_frac - 0.08)),
        max_step_seconds=max_step_s,
        profile_key=f"dtrain_r{eff_block_size}_{type(model).__name__}",
        cleanup_fn=lambda: (optimizer.zero_grad(set_to_none=True), distill_backend.reset_step_stats()),
    )
    eff_b = max(1, probe.batch_size)
    qc = probe.query_chunk_size
    step_cooldown_s = probe.cooldown_s
    if cooldown_ms is None and not is_wddm_display_gpu(device):
        doc_cooldown_s = 0.0
    adapter.set_query_chunk_size(qc)

    eff_lr = lr * min(2.0, math.sqrt(float(eff_b))) if (lr_scale and eff_b > 1) else lr
    train_batches = [
        train_seqs[i : i + eff_b] for i in range(0, len(train_seqs), eff_b)
    ]
    total_opt_steps = math.ceil(len(train_batches) / grad_accum)
    warmup_steps = max(1, int(round(total_opt_steps * warmup_ratio)))
    data_fingerprint = fingerprint_token_windows(train_seqs)

    scheduler_state = {
        "total_opt_steps": int(total_opt_steps),
        "warmup_steps": int(warmup_steps),
        "min_lr_ratio": float(min_lr_ratio),
        "base_lr": float(eff_lr),
    }
    if strict_state is not None:
        validate_strict_resume_state(
            strict_state,
            trainer="distillation",
            seed=seed,
            run_config={"batch_size": int(eff_b)},
        )
        stored_scheduler = dict(strict_state.get("scheduler") or {})
        if stored_scheduler:
            scheduler_state = {
                "total_opt_steps": int(stored_scheduler.get("total_opt_steps", total_opt_steps)),
                "warmup_steps": int(stored_scheduler.get("warmup_steps", warmup_steps)),
                "min_lr_ratio": float(stored_scheduler.get("min_lr_ratio", min_lr_ratio)),
                "base_lr": float(stored_scheduler.get("base_lr", eff_lr)),
            }
        sched_total = scheduler_state["total_opt_steps"]
        sched_warmup = scheduler_state["warmup_steps"]
        sched_min_ratio = scheduler_state["min_lr_ratio"]
        sched_base_lr = scheduler_state["base_lr"]
    else:
        sched_total = total_opt_steps
        sched_warmup = warmup_steps
        sched_min_ratio = min_lr_ratio
        sched_base_lr = eff_lr

    batch_sizes = [len(batch) for batch in train_batches]
    if strict_state is not None:
        start_batch_index, start_sample_index = strict_resume_batch_index(strict_state, batch_sizes)
        validate_strict_resume_state(
            strict_state,
            trainer="distillation",
            seed=seed,
            run_config={},
            extra={"data_fingerprint": data_fingerprint},
        )
        stage_tokens_seen = int(strict_state.get("stage_tokens_seen", 0))
        opt_step = int(strict_state["opt_step"])
        tokens_seen = int(strict_state["tokens_seen"])
        if tokens_seen != prev_tokens_seen + stage_tokens_seen:
            raise ValueError(
                f"trainer_state.pt token accounting is inconsistent: tokens_seen={tokens_seen}, "
                f"parent={prev_tokens_seen}, stage={stage_tokens_seen}"
            )
        stored_extra = dict(strict_state.get("extra") or {})
        next_val_tokens = int(stored_extra.get("next_val_tokens", eval_every_tokens))
        accum_kl_vals = [float(value) for value in stored_extra.get("accum_kl_vals", [])]
        stored_best = strict_state.get("best_metric")
        best_cand_rec = float(stored_best) if stored_best is not None else -1.0
        try:
            optimizer.load_state_dict(strict_state["optimizer"])
        except (KeyError, ValueError) as exc:
            raise ValueError(
                "trainer_state.pt optimizer state is incompatible with the current IndexerBank"
            ) from exc
        optimizer.zero_grad(set_to_none=True)
        if strict_state.get("pending_gradients"):
            restore_pending_gradients(
                indexer_bank.named_parameters(),
                strict_state.get("pending_gradients"),
                device=device,
            )
    else:
        start_batch_index, start_sample_index = 0, 0
        stage_tokens_seen = 0
        tokens_seen = prev_tokens_seen
        opt_step = 0
        next_val_tokens = eval_every_tokens
        accum_kl_vals = []
        best_cand_rec = -1.0

    if max_opt_steps is not None and opt_step >= int(max_opt_steps):
        raise ValueError(
            f"max_opt_steps={max_opt_steps} is not greater than the resumed opt_step={opt_step}"
        )

    reset_peak_memory_stats(device)
    step_times: list[float] = []
    status = "ok"
    abort_reason: str | None = None
    last_val_metrics: dict[str, Any] | None = None

    train_manifest_path = Path(cfg["train_corpus"]["output_dir"]) / "manifest.yaml"
    train_dataset_sha: str | None = None
    if train_manifest_path.exists():
        with train_manifest_path.open("r", encoding="utf-8") as f:
            train_dataset_sha = yaml.safe_load(f).get("train_dataset_sha")

    run_config = {
        "model_repo": model_repo,
        "model_revision": model_rev,
        "model_sha": str(model_sha),
        "phase": phase,
        "seq_len": int(seq_len),
        "grad_accum_steps": int(grad_accum),
        "batch_size": int(eff_b),
        "block_size": int(eff_block_size),
        "head_dim": int(eff_head_dim),
        "teacher_pool": str(eff_teacher_pool),
        "partial_rotary_factor": float(eff_partial_rotary),
        "pre_pool_k_norm": bool(eff_pre_pool_k_norm),
        "max_tokens": int(max_tokens),
        "parent_tokens_seen": int(prev_tokens_seen),
    }

    def _cursor(batch_index: int) -> dict[str, Any]:
        clamped = max(0, min(int(batch_index), len(train_batches)))
        return {
            "kind": "batch",
            "next_batch_index": clamped,
            "next_sample_index": int(sum(batch_sizes[:clamped])),
        }

    def _save_state(next_batch_index: int, *, best_metric: float | None = None) -> Path:
        state = build_trainer_state(
            trainer="distillation",
            run_id=run_id,
            seed=seed,
            config=run_config,
            optimizer=optimizer,
            lr=float(current_lr[0]),
            opt_step=opt_step,
            tokens_seen=tokens_seen,
            stage_tokens_seen=stage_tokens_seen,
            data_cursor=_cursor(next_batch_index),
            indexer_checkpoint=run_dir / "indexer.pt",
            scheduler=scheduler_state,
            best_metric=best_metric if best_metric is not None else best_cand_rec,
            best_metric_name="val_candidate_recall_eligible",
            extra={
                "data_fingerprint": data_fingerprint,
                "next_val_tokens": int(next_val_tokens),
                "accum_kl_vals": list(accum_kl_vals),
            },
            named_parameters=indexer_bank.named_parameters(),
        )
        return save_trainer_state(run_dir / TRAINER_STATE_FILENAME, state)

    current_lr: list[float] = [float(sched_base_lr)]
    next_batch_index = start_batch_index
    if strict_state is not None:
        restore_rng_state(strict_state["rng"])
        current_lr[0] = float(strict_state.get("lr", sched_base_lr))

    try:
        t_run_start = time.perf_counter()
        for batch_idx, batch_seqs in enumerate(train_batches):
            if batch_idx < start_batch_index:
                continue
            t_seq0 = time.perf_counter()
            input_ids = torch.tensor(batch_seqs, dtype=torch.long, device=device)
            distill_backend.reset_step_stats()

            with torch.no_grad():
                _ = backbone_mod(input_ids=input_ids, use_cache=False)

            synchronize(device)
            dt_seq = time.perf_counter() - t_seq0
            step_times.append(dt_seq)
            stage_tokens_seen += sum(len(s) for s in batch_seqs)
            tokens_seen = prev_tokens_seen + stage_tokens_seen
            next_batch_index = batch_idx + 1

            layer_kls = list(distill_backend.last_layer_kl.values())
            mean_seq_kl = float(sum(layer_kls) / max(1, len(layer_kls)))
            accum_kl_vals.append(mean_seq_kl)

            # Display-GPU / VRAM guard check after each batch
            cur_alloc = max_memory_allocated(device)
            cur_resv = max_memory_reserved(device)
            if vram_total is not None and cur_alloc is not None and (cur_alloc / vram_total) > max_vram_frac:
                status = "blocked"
                abort_reason = (
                    f"VRAM guard triggered at batch {batch_idx}: {cur_alloc}/{vram_total} "
                    f"({cur_alloc / vram_total:.3f} > {max_vram_frac:.2f})"
                )
                break
            if dt_seq > max_step_s:
                status = "blocked"
                abort_reason = f"Step time guard triggered at batch {batch_idx}: {dt_seq:.2f}s > {max_step_s:.2f}s"
                break

            is_step_boundary = ((batch_idx + 1) % grad_accum == 0) or (batch_idx + 1 == len(train_batches))
            if is_step_boundary:
                grad_norms: list[float] = []
                for l_idx in indexer_bank.layer_indices:
                    gn = torch.nn.utils.clip_grad_norm_(
                        indexer_bank.get_layer(l_idx).parameters(), grad_clip
                    )
                    grad_norms.append(float(gn.detach().item()))

                lr_mult = _cosine_warmup_lr_multiplier(
                    opt_step, sched_total, sched_warmup, sched_min_ratio
                )
                cur_lr = sched_base_lr * lr_mult
                current_lr[0] = float(cur_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % log_every_steps == 0 or opt_step == 1 or batch_idx + 1 == len(train_batches):
                    log_row = {
                        "type": "train",
                        "step": opt_step,
                        "seqs_seen": min(len(train_seqs), (batch_idx + 1) * eff_b),
                        "batch_size": eff_b,
                        "stage_tokens_seen": stage_tokens_seen,
                        "tokens_seen": tokens_seen,
                        "train_kl_mean": float(sum(accum_kl_vals) / max(1, len(accum_kl_vals))),
                        "train_kl_min_layer": min(layer_kls) if layer_kls else None,
                        "train_kl_max_layer": max(layer_kls) if layer_kls else None,
                        "grad_norm_mean": float(sum(grad_norms) / max(1, len(grad_norms))),
                        "lr": cur_lr,
                        "seq_seconds": dt_seq,
                        "elapsed_seconds": time.perf_counter() - t_run_start,
                        "peak_vram_allocated_bytes": cur_alloc,
                        "peak_vram_reserved_bytes": cur_resv,
                    }
                    _append_jsonl(curve_path, log_row)
                    print(
                        f"[{run_id} B={eff_b}] step={opt_step}/{sched_total} tok={tokens_seen:,} "
                        f"(stage={stage_tokens_seen:,}) kl={log_row['train_kl_mean']:.4f} "
                        f"gn={log_row['grad_norm_mean']:.3f} lr={cur_lr:.2e} ({dt_seq:.2f}s/batch)",
                        flush=True,
                    )
                accum_kl_vals.clear()

                if max_opt_steps is not None and opt_step >= int(max_opt_steps):
                    break

            if step_cooldown_s > 0.0:
                time.sleep(step_cooldown_s)

            if val_docs and (stage_tokens_seen >= next_val_tokens or batch_idx + 1 == len(train_batches)):
                val_res = _evaluate_validation_screen(
                    model=model,
                    adapter=adapter,
                    tokenizer=tokenizer,
                    indexer_bank=indexer_bank,
                    val_docs=val_docs,
                    seq_len=seq_len,
                    token_budget=token_budget,
                    block_size=eff_block_size,
                    teacher_pool=eff_teacher_pool,
                    lm_head_chunk_size=lm_chunk,
                    query_chunk_size=qc,
                    cooldown_s=doc_cooldown_s,
                    device=device,
                    batch_size=batch_size,
                )
                last_val_metrics = val_res
                _append_jsonl(
                    curve_path,
                    {
                        "type": "val",
                        "step": opt_step,
                        "stage_tokens_seen": stage_tokens_seen,
                        "tokens_seen": tokens_seen,
                        **val_res,
                    },
                )
                tok_rec_str = (
                    f" tok_rec={val_res['val_token_oracle_recall_eligible']:.4f}"
                    if eff_block_size > 1 and val_res.get("val_token_oracle_recall_eligible") is not None
                    else ""
                )
                print(
                    f"[{run_id} VAL @ {tokens_seen:,}] nll={val_res['val_nll']:.4f} "
                    f"kl={val_res['val_kl']:.4f} cand_rec={val_res['val_candidate_recall_eligible']:.4f}"
                    f"{tok_rec_str} mass_rec={val_res['val_mass_recall_eligible']:.4f}",
                    flush=True,
                )
                val_ckpt_meta = {
                    "run_id": run_id,
                    "seed": seed,
                    "block_size": eff_block_size,
                    "head_dim": eff_head_dim,
                    "partial_rotary_factor": eff_partial_rotary,
                    "rotary_dim": indexer_bank.config.rotary_dim,
                    "pre_pool_k_norm": eff_pre_pool_k_norm,
                    "teacher_pool": eff_teacher_pool,
                    "tokens_seen": tokens_seen,
                    "stage_tokens_seen": stage_tokens_seen,
                    "opt_steps": opt_step,
                    "status": "ok",
                    "model_sha": model_sha,
                    "backbone_sha": backbone_sha_before,
                    **val_res,
                }
                indexer_bank.save_checkpoint(run_dir / "indexer.pt", metadata=val_ckpt_meta)
                cand_rec = float(val_res.get("val_candidate_recall_eligible") or -1.0)
                if cand_rec > best_cand_rec:
                    best_cand_rec = cand_rec
                    indexer_bank.save_checkpoint(
                        run_dir / "indexer_best.pt",
                        metadata=val_ckpt_meta,
                    )
                _save_state(next_batch_index)
                while next_val_tokens <= stage_tokens_seen:
                    next_val_tokens += eval_every_tokens
    finally:
        adapter.uninstall(model)

    backbone_sha_after = compute_backbone_fingerprint(model)
    backbone_preserved = backbone_sha_before == backbone_sha_after
    if not backbone_preserved:
        status = "failed"
        abort_reason = "Backbone parameters changed during frozen distillation!"

    peak_alloc = max_memory_allocated(device)
    peak_resv = max_memory_reserved(device)
    ckpt_meta = {
        "run_id": run_id,
        "seed": seed,
        "block_size": eff_block_size,
        "head_dim": eff_head_dim,
        "partial_rotary_factor": eff_partial_rotary,
        "rotary_dim": indexer_bank.config.rotary_dim,
        "pre_pool_k_norm": eff_pre_pool_k_norm,
        "teacher_pool": eff_teacher_pool,
        "tokens_seen": tokens_seen,
        "stage_tokens_seen": stage_tokens_seen,
        "prev_tokens_seen": prev_tokens_seen,
        "opt_steps": opt_step,
        "status": status,
        "model_sha": model_sha,
        "backbone_sha": backbone_sha_after,
    }
    indexer_bank.save_checkpoint(run_dir / "indexer.pt", metadata=ckpt_meta)
    trainer_state_path = _save_state(next_batch_index)
    ckpt_artifacts = checkpoint_artifacts(run_dir, CHECKPOINT_ARTIFACT_NAMES)
    artifact_paths = [
        str(curve_path.as_posix()),
        str((run_dir / "train_summary.json").as_posix()),
        *[entry["path"] for entry in ckpt_artifacts],
    ]

    summary = {
        "run_id": run_id,
        "checkpoint_artifacts": ckpt_artifacts,
        "checkpoint_files": ckpt_artifacts,
        "artifact_paths": artifact_paths,
        "trainer_state_path": str(trainer_state_path.as_posix()),
        "resumed_from": str(resume_source_path.as_posix()) if resume_source_path else None,
        "resumed_from_sha256": resume["resumed_from_sha256"],
        "strict_resume": bool(resume["strict"]),
        "phase": phase,
        "status": status,
        "failure_reason": abort_reason,
        "seed": seed,
        "seq_len": seq_len,
        "block_size": eff_block_size,
        "head_dim": eff_head_dim,
        "partial_rotary_factor": eff_partial_rotary,
        "rotary_dim": indexer_bank.config.rotary_dim,
        "pre_pool_k_norm": eff_pre_pool_k_norm,
        "teacher_pool": eff_teacher_pool,
        "target_tokens": max_tokens,
        "prev_tokens_seen": prev_tokens_seen,
        "stage_tokens_seen": stage_tokens_seen,
        "tokens_seen": tokens_seen,
        "seqs_seen": len(step_times),
        "opt_steps": opt_step,
        "indexer_params": indexer_bank.parameter_count(),
        "indexer_kv_bytes_per_token_bf16": indexer_bank.kv_bytes_per_token(torch.bfloat16),
        "backbone_sha_before": backbone_sha_before,
        "backbone_sha_after": backbone_sha_after,
        "backbone_preserved": backbone_preserved,
        "avg_seq_seconds": float(sum(step_times) / max(1, len(step_times))),
        "total_train_seconds": float(sum(step_times)),
        "peak_vram_allocated_bytes": peak_alloc,
        "peak_vram_reserved_bytes": peak_resv,
        "last_val_metrics": last_val_metrics,
    }
    save_json(run_dir / "train_summary.json", summary)

    parent_run = (
        "p2_r1_5m_v2_s42"
        if phase == 3
        else "phase1_oracle_all_block_oracle_sum_r4_K512_n4096"
    )
    manifest = make_run_record(
        run_id=run_id,
        phase=phase,
        parent_run=parent_run,
        status="passed" if status == "ok" and backbone_preserved else status,
        seed=seed,
        environment=env_info,
        model_sha=model_sha,
        tokenizer_sha=model_sha,
        dataset_sha=train_dataset_sha,
        config={
            "dtype": "bf16_backbone_fp32_indexer" if device.type in ("xpu", "cuda") else "fp32",
            "sequence_length": seq_len,
            "block_size": eff_block_size,
            "token_budget": token_budget,
            "candidate_budget": None,
            "group_size": None,
            "sparse_layers": indexer_bank.layer_indices,
            "kv_mode": "independent",
            "train_tokens": tokens_seen,
        },
        metrics={
            "nll": last_val_metrics.get("val_nll") if last_val_metrics else None,
            "ppl": last_val_metrics.get("val_ppl") if last_val_metrics else None,
            "retrieval_em": None,
            "mass_recall": last_val_metrics.get("val_mass_recall_eligible") if last_val_metrics else None,
            "candidate_recall": last_val_metrics.get("val_candidate_recall_eligible") if last_val_metrics else None,
            "prefill_ms": None,
            "decode_ms_per_token": None,
            "peak_vram_bytes": peak_alloc,
            "kv_bytes_per_token": None,
        },
        failure_reason=abort_reason,
        artifact_paths=artifact_paths,
        checkpoint_files=ckpt_artifacts,
        command=(
            f"uv run python -m hhsa.training.distillation --config {config_path.as_posix()} "
            f"--block-size {eff_block_size} --head-dim {eff_head_dim} --teacher-pool {eff_teacher_pool} "
            f"--max-tokens {max_tokens} --seq-len {seq_len} --seed {seed} --run-id {run_id}"
        ),
    )
    manifest["resumed_from_sha256"] = resume["resumed_from_sha256"]
    manifest["strict_resume"] = bool(resume["strict"])
    save_run_manifest(run_dir, manifest, "train_manifest.yaml")

    del model
    empty_cache(device)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2/3 Indexer via Dense KL distillation.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase2.yaml"))
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--eval-every-tokens", type=int, default=None)
    parser.add_argument("--max-step-seconds", type=float, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--head-dim", type=int, default=None)
    parser.add_argument("--teacher-pool", choices=["sum", "max"], default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume-checkpoint", type=Path, default=None,
        help="Weights-only warm start (legacy behaviour; optimizer/RNG/cursor are NOT restored)",
    )
    resume_group.add_argument(
        "--resume-state", type=Path, default=None,
        help="Strict training resume from a trainer_state.pt (optimizer/RNG/cursor restored)",
    )
    resume_group.add_argument(
        "--resume-dir", type=Path, default=None,
        help="Strict resume from DIR/trainer_state.pt, or weights-only warm start if only indexer.pt exists",
    )
    parser.add_argument(
        "--expect-checkpoint-sha256", type=str, default=None,
        help="Fail with ValueError unless the loaded indexer checkpoint matches this SHA-256",
    )
    parser.add_argument(
        "--max-opt-steps", type=int, default=None,
        help="Stop after this many total optimizer steps (bounded smoke runs / resume tests)",
    )
    parser.add_argument("--no-val-during-train", action="store_true")
    parser.add_argument("--batch-size", type=str, default="auto")
    parser.add_argument("--no-lr-scale", action="store_true")
    parser.add_argument("--cooldown-ms", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--host", type=str, default=None, choices=[None, *HOSTS],
                        help="Registered pinned host; requires --model-root. Omit for legacy Qwen3 hub loading")
    parser.add_argument("--model-root", type=Path, default=None,
                        help="Root of local org/model/revision folders (required with --host)")
    args = parser.parse_args()

    res = run_distillation(
        config_path=args.config,
        run_id=args.run_id,
        max_tokens=args.max_tokens,
        seed=args.seed,
        seq_len=args.seq_len,
        lr=args.lr,
        grad_accum_steps=args.grad_accum_steps,
        eval_every_tokens=args.eval_every_tokens,
        max_step_seconds=args.max_step_seconds,
        block_size=args.block_size,
        head_dim=args.head_dim,
        teacher_pool=args.teacher_pool,
        out_dir=args.out_dir,
        resume_checkpoint=args.resume_checkpoint,
        resume_state=args.resume_state,
        resume_dir=args.resume_dir,
        expect_checkpoint_sha256=args.expect_checkpoint_sha256,
        max_opt_steps=args.max_opt_steps,
        no_val_during_train=args.no_val_during_train,
        batch_size=parse_batch_size_arg(args.batch_size),
        lr_scale=not args.no_lr_scale,
        cooldown_ms=args.cooldown_ms,
        prefer_device=args.device,
        host=args.host,
        model_root=args.model_root,
    )
    if res["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
