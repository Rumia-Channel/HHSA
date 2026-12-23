"""Fail-Closed Checkpoint Provenance & Resume Integrity (Request Y P0-2).

Enforces strict fail-closed checkpoint handling across all real experiments:
- NEVER creates a randomly initialized Indexer when a required production checkpoint is missing.
- Verifies exact file SHA-256, deterministic state-dict SHA-256, backbone fingerprint,
  architecture version, full-attention layer IDs, hidden size, d_idx, block_size,
  QK-RMSNorm setting, teacher config, corpus manifest digest, sequence-length distribution,
  seed, optimizer-step history, parent checkpoint digest, and stage tag.
- Enforces fresh-process disk loading on resume: if a prior stage (e.g. P4) is marked
  completed in an atomic ledger, downstream stages (e.g. P5) MUST reload the verified
  checkpoint directly from disk and cross-check its SHA-256 and training-config digest
  against the ledger (detecting stale completion records, wrong/Stage-0 substitutions,
  corrupted files, and changed training configurations).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from hhsa.core.indexer_curriculum import (
    UniversalBlockIndexer,
    build_indexer_from_verified_checkpoint,
)

CHECKPOINT_PROVENANCE_VERSION = "hhsa_indexer_provenance_v2"

# Authoritative immutable digests preserved from prior phases
VERIFIED_STAGE4_GEMMA4_SHA256 = "3648b13bd0b7bc58e4a3747503cc8b003acea67d836e85cce94cda122f172a07"
VERIFIED_STAGE0_GEMMA4_SHA256 = "3ddcef1527a43a01468511c13d8af4e5660a00a3f7735ff2009ca45a42ed4b40"
VERIFIED_QWEN35_9B_SHA256 = "f01be978bf77ab10e302d9fa15398716b5ee72bd0f69fbce09be56bba3f56d14"


class CheckpointProvenanceError(RuntimeError):
    """Fail-closed exception raised on any missing, corrupted, stale, or incompatible checkpoint."""


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_state_dict_fingerprint(state_dict: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 over sorted tensor names, shapes, dtypes, and raw bytes."""
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        val = state_dict[key]
        h.update(str(key).encode("utf-8"))
        if isinstance(val, torch.Tensor):
            t_cpu = val.detach().cpu().contiguous()
            h.update(str(tuple(t_cpu.shape)).encode("utf-8"))
            h.update(str(t_cpu.dtype).encode("utf-8"))
            h.update(t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
        else:
            h.update(repr(val).encode("utf-8"))
    return h.hexdigest()


@dataclass(frozen=True)
class CheckpointProvenanceMetadata:
    """Full provenance record attached to every newly saved Phase F production checkpoint."""

    architecture_version: str = CHECKPOINT_PROVENANCE_VERSION
    stage_tag: str = "unspecified"
    backbone_fingerprint: str = ""
    full_attention_layers: tuple[int, ...] = ()
    hidden_size: int = 0
    d_idx: int = 128
    block_size: int = 4
    use_qk_norm: bool = True
    teacher_config: dict[str, Any] = field(default_factory=dict)
    normalization_settings: dict[str, Any] = field(default_factory=lambda: {"qk_rmsnorm": True, "indexer_cache_precision": "int8"})
    training_corpus_manifest_digest: str = ""
    seq_len_distribution: dict[str, int] = field(default_factory=dict)
    training_seed: int = 42
    optimizer_step_history: list[dict[str, Any]] = field(default_factory=list)
    parent_checkpoint_sha256: str | None = None
    state_dict_fingerprint: str = ""
    training_config_digest: str = ""
    synthetic_test_only: bool = False

    def compute_training_config_digest(self) -> str:
        payload = {
            "architecture_version": self.architecture_version,
            "stage_tag": self.stage_tag,
            "backbone_fingerprint": self.backbone_fingerprint,
            "full_attention_layers": list(self.full_attention_layers),
            "hidden_size": self.hidden_size,
            "d_idx": self.d_idx,
            "block_size": self.block_size,
            "use_qk_norm": self.use_qk_norm,
            "teacher_config": self.teacher_config,
            "normalization_settings": self.normalization_settings,
            "training_corpus_manifest_digest": self.training_corpus_manifest_digest,
            "seq_len_distribution": self.seq_len_distribution,
            "training_seed": self.training_seed,
            "optimizer_step_history": self.optimizer_step_history,
            "parent_checkpoint_sha256": self.parent_checkpoint_sha256,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def save_provenance_verified_checkpoint(
    path: Path,
    indexer: UniversalBlockIndexer,
    metadata: CheckpointProvenanceMetadata,
    *,
    train_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Save an Indexer checkpoint with full P0-2 provenance metadata and file + state-dict SHA-256."""
    if not metadata.synthetic_test_only and not train_metrics:
        raise CheckpointProvenanceError("Refusing to save a production checkpoint without real train_metrics.")
    sd = {k: v.detach().cpu() for k, v in indexer.state_dict().items()}
    sd_fp = compute_state_dict_fingerprint(sd)
    cfg_digest = metadata.compute_training_config_digest()
    meta_dict = asdict(metadata)
    meta_dict["full_attention_layers"] = list(metadata.full_attention_layers)
    meta_dict["state_dict_fingerprint"] = sd_fp
    meta_dict["training_config_digest"] = cfg_digest

    from hhsa.core.indexer_guards import compute_state_dict_sha256 as _legacy_sd_sha

    payload = {
        "schema": CHECKPOINT_PROVENANCE_VERSION,
        "format_version": 2,
        "arch_version": str(getattr(indexer, "arch_version", "universal_block_indexer_v2")),
        "status": "valid",
        "finite_verified": True,
        "state_dict_sha256": _legacy_sd_sha(sd),
        "backbone_fingerprint": metadata.backbone_fingerprint,
        "full_attention_layers": list(metadata.full_attention_layers),
        "hidden_size": int(metadata.hidden_size),
        "d_idx": int(metadata.d_idx),
        "block_size": int(metadata.block_size),
        "use_input_norm": bool(getattr(indexer, "use_input_norm", False)),
        "use_qk_norm": bool(metadata.use_qk_norm),
        "temperature_mode": str(getattr(indexer, "temperature_mode", "none")),
        "state_dict": sd,
        "train_metrics": dict(train_metrics or {}),
        "provenance": meta_dict,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    file_sha = compute_file_sha256(path)
    return {
        "path": str(path),
        "file_sha256": file_sha,
        "state_dict_fingerprint": sd_fp,
        "training_config_digest": cfg_digest,
        "stage_tag": metadata.stage_tag,
        "parent_checkpoint_sha256": metadata.parent_checkpoint_sha256,
    }


def load_fail_closed_indexer_checkpoint(
    path: Path,
    *,
    expected_file_sha256: str | None = None,
    expected_backbone_fingerprint: str | None = None,
    expected_full_layers: Sequence[int] | None = None,
    expected_hidden_size: int | None = None,
    expected_d_idx: int | None = None,
    expected_block_size: int | None = None,
    expected_use_qk_norm: bool | None = None,
    expected_stage_tag: str | None = None,
    expected_parent_sha256: str | None = None,
    expected_training_config_digest: str | None = None,
    allow_synthetic_test_checkpoint: bool = False,
    device: torch.device | str = "cpu",
) -> tuple[UniversalBlockIndexer, dict[str, Any]]:
    """Load an Indexer checkpoint strictly fail-closed with full cryptographic & schema verification."""
    ckpt_path = Path(path)
    if not ckpt_path.exists() or not ckpt_path.is_file():
        raise CheckpointProvenanceError(f"Required Indexer checkpoint is missing: {ckpt_path}")

    actual_file_sha = compute_file_sha256(ckpt_path)
    if expected_file_sha256 is not None and actual_file_sha != expected_file_sha256:
        raise CheckpointProvenanceError(
            f"Checkpoint SHA-256 mismatch for {ckpt_path}: actual={actual_file_sha} != expected={expected_file_sha256}"
        )

    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointProvenanceError(f"Corrupted/unreadable checkpoint {ckpt_path}: {exc}") from exc

    if not isinstance(raw, dict) or "state_dict" not in raw:
        raise CheckpointProvenanceError(f"Invalid checkpoint structure in {ckpt_path}: missing state_dict.")

    sd = raw["state_dict"]
    if not isinstance(sd, dict) or not sd:
        raise CheckpointProvenanceError(f"Empty or invalid state_dict in {ckpt_path}.")

    # Verify all weights are finite (detect corrupted tensors)
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and not bool(torch.isfinite(v).all().item()):
            raise CheckpointProvenanceError(f"Non-finite weights detected in {ckpt_path} tensor '{k}'.")

    actual_sd_fp = compute_state_dict_fingerprint(sd)
    prov = raw.get("provenance") if isinstance(raw.get("provenance"), dict) else {}

    if prov.get("synthetic_test_only", False) and not allow_synthetic_test_checkpoint:
        raise CheckpointProvenanceError(f"Refusing to load synthetic-test-only checkpoint in production: {ckpt_path}")

    if prov.get("state_dict_fingerprint") and prov["state_dict_fingerprint"] != actual_sd_fp:
        raise CheckpointProvenanceError(
            f"Tampered state_dict fingerprint in {ckpt_path}: actual={actual_sd_fp} != recorded={prov['state_dict_fingerprint']}"
        )

    if expected_stage_tag is not None:
        rec_stage = prov.get("stage_tag")
        if rec_stage != expected_stage_tag:
            raise CheckpointProvenanceError(
                f"Checkpoint stage mismatch for {ckpt_path}: actual stage_tag={rec_stage!r} != expected={expected_stage_tag!r} "
                "(e.g., Stage-0 substituted for Stage-4)."
            )

    if expected_parent_sha256 is not None:
        rec_parent = prov.get("parent_checkpoint_sha256")
        if rec_parent != expected_parent_sha256:
            raise CheckpointProvenanceError(
                f"Parent checkpoint digest mismatch for {ckpt_path}: actual={rec_parent!r} != expected={expected_parent_sha256!r}"
            )

    if expected_training_config_digest is not None:
        rec_cfg = prov.get("training_config_digest")
        if rec_cfg != expected_training_config_digest:
            raise CheckpointProvenanceError(
                f"Training config digest mismatch for {ckpt_path}: actual={rec_cfg!r} != expected={expected_training_config_digest!r}"
            )

    if expected_d_idx is not None and int(raw.get("d_idx", -1)) != int(expected_d_idx):
        raise CheckpointProvenanceError(f"d_idx mismatch: {raw.get('d_idx')} != {expected_d_idx}")

    if expected_use_qk_norm is not None and bool(raw.get("use_qk_norm", True)) != bool(expected_use_qk_norm):
        raise CheckpointProvenanceError(f"use_qk_norm mismatch: {raw.get('use_qk_norm')} != {expected_use_qk_norm}")

    try:
        idx, base_meta = build_indexer_from_verified_checkpoint(
            ckpt_path,
            expected_backbone_fingerprint=expected_backbone_fingerprint,
            expected_full_layers=expected_full_layers,
            expected_hidden_size=expected_hidden_size,
            expected_block_size=expected_block_size,
            device=device,
        )
    except Exception as exc:
        raise CheckpointProvenanceError(f"Incompatible architecture/schema in {ckpt_path}: {exc}") from exc

    verified_info = {
        "path": str(ckpt_path),
        "file_sha256": actual_file_sha,
        "state_dict_fingerprint": actual_sd_fp,
        "backbone_fingerprint": raw.get("backbone_fingerprint"),
        "full_attention_layers": raw.get("full_attention_layers"),
        "hidden_size": raw.get("hidden_size"),
        "d_idx": raw.get("d_idx"),
        "block_size": raw.get("block_size"),
        "use_qk_norm": raw.get("use_qk_norm", True),
        "provenance": prov,
        "train_metrics": raw.get("train_metrics", {}),
        "base_meta": base_meta,
    }
    return idx, verified_info


def load_verified_stage_on_resume(
    *,
    ledger_unit_path: Path,
    expected_checkpoint_path: Path,
    expected_stage_tag: str | None = None,
    expected_training_config_digest: str | None = None,
    expected_backbone_fingerprint: str | None = None,
    expected_full_layers: Sequence[int] | None = None,
    expected_hidden_size: int | None = None,
    expected_block_size: int | None = None,
    allow_synthetic_test_checkpoint: bool = False,
    device: torch.device | str = "cpu",
) -> tuple[UniversalBlockIndexer, dict[str, Any]]:
    """Fresh-process resume guard (Request Y P0-2 CRITICAL RESUME TEST).

    If an upstream training unit (e.g. P4) is marked completed on disk, NEVER rely on
    in-memory state (`idx_box`). Cross-verify the completion ledger against the live
    checkpoint file SHA-256 and training config digest, then load freshly from disk.
    """
    if not ledger_unit_path.exists():
        raise CheckpointProvenanceError(f"Upstream stage ledger missing: {ledger_unit_path}")
    try:
        rec = json.loads(ledger_unit_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CheckpointProvenanceError(f"Corrupted stage ledger {ledger_unit_path}: {exc}") from exc

    if rec.get("status") != "ok":
        raise CheckpointProvenanceError(
            f"Upstream stage {ledger_unit_path.name} did not complete cleanly (status={rec.get('status')!r})."
        )

    metrics = rec.get("metrics", {})
    recorded_sha = metrics.get("checkpoint_file_sha256")
    recorded_cfg = metrics.get("training_config_digest")
    recorded_path = metrics.get("checkpoint_path")

    if not isinstance(recorded_sha, str) or len(recorded_sha) != 64:
        raise CheckpointProvenanceError(
            f"Stale/incomplete completion record in {ledger_unit_path}: missing valid checkpoint_file_sha256."
        )
    if recorded_path and Path(recorded_path).resolve() != expected_checkpoint_path.resolve():
        raise CheckpointProvenanceError(
            f"Stale completion record points to {recorded_path}, expected {expected_checkpoint_path}."
        )
    if expected_training_config_digest is not None and recorded_cfg != expected_training_config_digest:
        raise CheckpointProvenanceError(
            f"Changed training configuration detected on resume: ledger={recorded_cfg!r} != current={expected_training_config_digest!r}."
        )

    return load_fail_closed_indexer_checkpoint(
        expected_checkpoint_path,
        expected_file_sha256=recorded_sha,
        expected_backbone_fingerprint=expected_backbone_fingerprint,
        expected_full_layers=expected_full_layers,
        expected_hidden_size=expected_hidden_size,
        expected_block_size=expected_block_size,
        expected_stage_tag=expected_stage_tag,
        expected_training_config_digest=expected_training_config_digest,
        allow_synthetic_test_checkpoint=allow_synthetic_test_checkpoint,
        device=device,
    )
