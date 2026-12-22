"""P0 2.2 — Fail-Closed Indexer Training, Checkpoint Verification & Strict JSON Non-Finite Sanitization.

Prevents invalid / NaN / Inf Indexer checkpoints (such as Phase 14 G2's `0.0 * -inf = NaN` KL divergence
failure) from EVER being silently saved, passed into evaluation pipelines, or serialized as raw NaN JSON.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn


class NonFiniteTrainingError(FloatingPointError):
    """Raised immediately (fail-closed) when loss, gradients, or parameters contain NaN/Inf."""


class InvalidIndexerCheckpointError(ValueError):
    """Raised fail-closed when loading or evaluating an unverified, mismatched, or non-finite Indexer."""


def validate_finite_tensor(tensor: torch.Tensor, label: str) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        bad = int((~torch.isfinite(tensor)).sum().item())
        raise NonFiniteTrainingError(f"Non-finite values ({bad}/{tensor.numel()}) detected in {label}")


def validate_finite_loss_and_grads(loss: torch.Tensor, module: nn.Module, *, step: int | None = None) -> float:
    """Fail-closed check on scalar loss, every gradient, and every parameter of `module`."""
    where = f" at step={step}" if step is not None else ""
    if not bool(torch.isfinite(loss).all().item()):
        raise NonFiniteTrainingError(f"Non-finite loss ({loss.item()!r}){where}")
    for name, p in module.named_parameters():
        if not bool(torch.isfinite(p).all().item()):
            raise NonFiniteTrainingError(f"Non-finite parameter {name!r}{where}")
        if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
            raise NonFiniteTrainingError(f"Non-finite gradient on {name!r}{where}")
    return float(loss.item())


def compute_state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(state_dict.keys()):
        t = state_dict[name]
        if not isinstance(t, torch.Tensor):
            continue
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.detach().reshape(-1).contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def verify_indexer_module_finite(module: nn.Module, *, expected_backbone_fingerprint: str | None = None) -> dict[str, Any]:
    """Verify an in-memory Indexer module before permitting evaluation."""
    n_params = 0
    for name, p in module.named_parameters():
        if not bool(torch.isfinite(p).all().item()):
            raise InvalidIndexerCheckpointError(
                f"Refusing to evaluate Indexer with non-finite weights in parameter {name!r}"
            )
        n_params += int(p.numel())
    for name, b in module.named_buffers():
        if b.is_floating_point() and not bool(torch.isfinite(b).all().item()):
            raise InvalidIndexerCheckpointError(
                f"Refusing to evaluate Indexer with non-finite buffer {name!r}"
            )
    fp = getattr(module, "backbone_fingerprint", None)
    if expected_backbone_fingerprint is not None and fp is not None and fp != expected_backbone_fingerprint:
        raise InvalidIndexerCheckpointError(
            f"Refusing cross-model Indexer reuse: checkpoint backbone_fingerprint={fp!r} != target={expected_backbone_fingerprint!r}"
        )
    return {"valid": True, "num_params": n_params, "backbone_fingerprint": fp}


def save_verified_indexer_checkpoint(
    path: Path,
    module: nn.Module,
    *,
    backbone_fingerprint: str,
    full_attention_layers: tuple[int, ...],
    hidden_size: int,
    d_idx: int,
    block_size: int,
    train_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Verify finiteness of weights AND training metrics before atomically saving an Indexer checkpoint."""
    verify_indexer_module_finite(module)
    for key in ("kl_loss_start", "kl_loss_end", "final_loss"):
        if key in train_metrics:
            val = train_metrics[key]
            if val is None or (isinstance(val, float) and not math.isfinite(val)):
                raise NonFiniteTrainingError(
                    f"Refusing to save Indexer checkpoint with non-finite metric {key}={val!r}"
                )
    sd = {k: v.detach().cpu() for k, v in module.state_dict().items()}
    sd_sha = compute_state_dict_sha256(sd)
    payload = {
        "schema": "hhsa_verified_indexer_checkpoint_v1",
        "arch_version": str(getattr(module, "arch_version", "universal_block_indexer_v2")),
        "status": "valid",
        "finite_verified": True,
        "state_dict_sha256": sd_sha,
        "backbone_fingerprint": str(backbone_fingerprint),
        "full_attention_layers": [int(x) for x in full_attention_layers],
        "hidden_size": int(hidden_size),
        "d_idx": int(d_idx),
        "block_size": int(block_size),
        "use_input_norm": bool(getattr(module, "use_input_norm", getattr(module, "use_qk_norm", False))),
        "use_qk_norm": bool(getattr(module, "use_qk_norm", False)),
        "temperature_mode": str(getattr(module, "temperature_mode", "learned" if getattr(module, "use_qk_norm", False) else "none")),
        "fixed_temperature": float(getattr(module, "fixed_temperature", 4.0)),
        "train_metrics": sanitize_json_nonfinite(train_metrics)[0],
        "state_dict": sd,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return {
        "path": str(path),
        "state_dict_sha256": sd_sha,
        "backbone_fingerprint": str(backbone_fingerprint),
        "status": "valid",
    }


def load_verified_indexer_checkpoint(
    path: Path,
    *,
    expected_backbone_fingerprint: str | None = None,
    expected_full_layers: tuple[int, ...] | None = None,
    expected_hidden_size: int | None = None,
) -> dict[str, Any]:
    """Fail-closed checkpoint loader rejecting corrupt, unverified, cross-model, or NaN Indexers."""
    if not path.is_file():
        raise InvalidIndexerCheckpointError(f"Indexer checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise InvalidIndexerCheckpointError(f"Malformed Indexer checkpoint (missing state_dict): {path}")
    if payload.get("status") != "valid" or payload.get("finite_verified") is not True:
        raise InvalidIndexerCheckpointError(
            f"Refusing unverified Indexer checkpoint status={payload.get('status')!r}, finite_verified={payload.get('finite_verified')!r}"
        )
    sd = payload["state_dict"]
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
            raise InvalidIndexerCheckpointError(f"Corrupted Indexer checkpoint: non-finite tensor {k!r} in {path}")
    expected_sha = payload.get("state_dict_sha256")
    actual_sha = compute_state_dict_sha256(sd)
    if expected_sha is not None and actual_sha != expected_sha:
        raise InvalidIndexerCheckpointError(
            f"Indexer checkpoint SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )
    if expected_backbone_fingerprint is not None and payload.get("backbone_fingerprint") != expected_backbone_fingerprint:
        raise InvalidIndexerCheckpointError(
            f"Cross-model Indexer rejected: ckpt backbone={payload.get('backbone_fingerprint')!r} != target={expected_backbone_fingerprint!r}"
        )
    if expected_full_layers is not None and tuple(payload.get("full_attention_layers", ())) != tuple(expected_full_layers):
        raise InvalidIndexerCheckpointError(
            f"Full-layer mismatch: ckpt={payload.get('full_attention_layers')} != target={list(expected_full_layers)}"
        )
    if expected_hidden_size is not None and int(payload.get("hidden_size", -1)) != int(expected_hidden_size):
        raise InvalidIndexerCheckpointError(
            f"Hidden-size mismatch: ckpt={payload.get('hidden_size')} != target={expected_hidden_size}"
        )
    return payload


def sanitize_json_nonfinite(obj: Any, *, _path: str = "$") -> tuple[Any, list[dict[str, str]]]:
    """Recursively replace any float NaN/Inf/-Inf with None and collect explicit failure reasons.

    Guarantees `json.dumps(..., allow_nan=False)` ALWAYS succeeds with strict RFC-8259 JSON!
    """
    reasons: list[dict[str, str]] = []

    def _walk(val: Any, p: str) -> Any:
        if isinstance(val, float):
            if math.isnan(val):
                reasons.append({"path": p, "reason": "non_finite_nan_replaced_with_null"})
                return None
            if math.isinf(val):
                reasons.append({"path": p, "reason": f"non_finite_{'pos' if val > 0 else 'neg'}_inf_replaced_with_null"})
                return None
            return val
        if isinstance(val, dict):
            return {str(k): _walk(v, f"{p}.{k}") for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return [_walk(v, f"{p}[{i}]") for i, v in enumerate(val)]
        if isinstance(val, set):
            return [_walk(v, f"{p}[{i}]") for i, v in enumerate(sorted(val, key=str))]
        return val

    cleaned = _walk(obj, _path)
    return cleaned, reasons


def dump_strict_json(path: Path, data: dict[str, Any]) -> list[dict[str, str]]:
    """Atomically write strict RFC-8259 JSON (`allow_nan=False`) recording any sanitized non-finite fields."""
    cleaned, reasons = sanitize_json_nonfinite(data)
    if reasons and isinstance(cleaned, dict):
        cleaned = dict(cleaned)
        cleaned["non_finite_sanitization_reasons"] = reasons
    text = json.dumps(cleaned, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        import os

        os.fsync(f.fileno())
    tmp.replace(path)
    return reasons
