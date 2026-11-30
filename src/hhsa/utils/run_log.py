"""Structured experiment logging conforming to AGENTS.md Section 15."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import yaml


def hash_file_sha256(path: Path) -> str:
    """Streamed SHA256 for large checkpoint files."""
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_artifacts(run_dir: Path, names: tuple[str, ...] = ("indexer.pt", "indexer_best.pt")) -> list[dict[str, Any]]:
    """Existing checkpoint files in a run dir with SHA256 and byte size.

    Training manifests must record checkpoint identity: the 2026-11 instance loss
    proved untracked weights do not survive, and SHA256 is the only way to verify
    a recovered or transferred checkpoint against its run record.
    """
    entries: list[dict[str, Any]] = []
    for name in names:
        path = run_dir / name
        if not path.is_file():
            continue
        entries.append(
            {
                "path": path.as_posix(),
                "sha256": hash_file_sha256(path),
                "bytes": int(path.stat().st_size),
            }
        )
    return entries


def get_git_sha(cwd: Path | None = None) -> str | None:
    """Return current git HEAD commit SHA, or None if repo has no commits."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def is_git_dirty(cwd: Path | None = None) -> bool | None:
    """Return True if working tree has untracked or modified files."""
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return bool(out.strip())
    except Exception:
        return None


def make_run_record(
    *,
    run_id: str,
    phase: int,
    status: str,
    seed: int | None,
    environment: dict[str, Any],
    model_sha: str | None = None,
    tokenizer_sha: str | None = None,
    dataset_sha: str | None = None,
    parent_run: str | None = None,
    config: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    failure_reason: str | None = None,
    artifact_paths: list[str] | None = None,
    checkpoint_files: list[dict[str, Any]] | None = None,
    command: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Construct a run manifest strictly matching AGENTS.md Section 15 schema.

    Unmeasured metrics remain None (serialized as null), never 0 or estimates.
    """
    default_config: dict[str, Any] = {
        "dtype": None,
        "sequence_length": None,
        "block_size": None,
        "token_budget": None,
        "candidate_budget": None,
        "group_size": None,
        "sparse_layers": [],
        "kv_mode": "independent",
        "train_tokens": 0,
    }
    if config:
        default_config.update(config)

    default_metrics: dict[str, Any] = {
        "nll": None,
        "ppl": None,
        "retrieval_em": None,
        "mass_recall": None,
        "candidate_recall": None,
        "prefill_ms": None,
        "decode_ms_per_token": None,
        "peak_vram_bytes": None,
        "kv_bytes_per_token": None,
    }
    if metrics:
        default_metrics.update(metrics)

    record: dict[str, Any] = {
        "run_id": run_id,
        "phase": phase,
        "parent_run": parent_run,
        "status": status,
        "git_sha": get_git_sha(),
        "git_dirty": is_git_dirty(),
        "model_sha": model_sha,
        "tokenizer_sha": tokenizer_sha,
        "dataset_sha": dataset_sha,
        "seed": seed,
        "environment": environment,
        "config": default_config,
        "metrics": default_metrics,
        "failure_reason": failure_reason,
        "artifact_paths": artifact_paths or [],
        "checkpoint_files": checkpoint_files or [],
    }
    if command is not None:
        record["command"] = command
    if notes is not None:
        record["notes"] = notes
    return record


def _to_plain_yaml(obj: Any) -> Any:
    """Convert subclasses (e.g., TorchVersion) and scalars into plain YAML-safe primitives."""
    if obj is None or type(obj) in (bool, int, float, str):
        return obj
    if isinstance(obj, dict):
        return {str(k): _to_plain_yaml(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain_yaml(v) for v in obj]
    if isinstance(obj, str):
        return str(obj)
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj)
    return str(obj)


def save_run_manifest(run_dir: Path, record: dict[str, Any], filename: str = "manifest.yaml") -> Path:
    """Write YAML run manifest under run_dir and return its path."""
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / filename
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(_to_plain_yaml(record), f, allow_unicode=True, sort_keys=False)
    return out_path


def save_json(path: Path, data: Any) -> Path:
    """Write formatted JSON artifact and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path
