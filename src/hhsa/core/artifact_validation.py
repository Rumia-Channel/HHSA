"""Request AL P0.4 — Fail-Closed Reusable Validation Gate and Crash-Safe Artifact Resumption.

Strict engineering contract:
  - Never uses Python `assert` as the sole production safety mechanism (`raise ValidationGateError`).
  - Validates fresh and previously saved JSON artifacts through the EXACT same validator function.
  - Never treats the mere existence of a JSON file as equivalent to a passed validation gate.
  - Preserves failed artifacts separately under `<out_dir>/failed_artifacts/` with explicit `retry_id`.
  - Rejects missing/malformed fields, config SHA mismatches, parity failures, and silent Triton fallbacks.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from hhsa.core.artifact_store import write_immutable_unit_json


class ValidationGateError(RuntimeError):
    """Raised when a fresh or resumed experiment artifact violates fail-closed correctness gates."""


def validate_kernel_parity_payload(
    payload: dict[str, Any],
    *,
    required_kernels: tuple[str, ...],
    max_allowed_abs_diff: float = 5e-3,
    require_triton: bool = True,
) -> dict[str, Any]:
    """Fail-closed validator for CUDA/Triton numerical parity artifacts (runs identically on fresh & cached data!)."""
    if not isinstance(payload, dict):
        raise ValidationGateError("Parity payload must be a JSON object.")
    for field in ("triton_used", "max_abs_diff", "schema_version", "config_sha256"):
        if field not in payload:
            raise ValidationGateError(f"Missing mandatory parity provenance field: {field!r}")
    tu = payload["triton_used"]
    md = payload["max_abs_diff"]
    if not isinstance(tu, dict) or not isinstance(md, dict):
        raise ValidationGateError("Malformed 'triton_used' or 'max_abs_diff' types.")
    for k in required_kernels:
        if k not in tu or k not in md:
            raise ValidationGateError(f"Missing required kernel entry {k!r} in parity payload.")
        if require_triton and not bool(tu[k]):
            raise ValidationGateError(f"Silent fallback rejected: kernel {k!r} had triton_used=False.")
        val = md[k]
        if not isinstance(val, (int, float)) or val != val or float(val) > float(max_allowed_abs_diff):
            raise ValidationGateError(
                f"Numerical parity gate FAILED for kernel {k!r}: max_abs_diff={val} > {max_allowed_abs_diff}"
            )
    return payload


def run_or_resume_validated_unit(
    out_dir: Path,
    *,
    exp_id: str,
    context_len: str,
    arm_id: str,
    expected_config_sha256: str,
    compute_fn: Callable[[], dict[str, Any]],
    validator_fn: Callable[[dict[str, Any]], dict[str, Any]],
    retry_id: str = "r0",
) -> tuple[dict[str, Any], bool]:
    """Execute or resume one unit with IDENTICAL fail-closed validation on both fresh and cached artifacts.

    Returns `(validated_payload, was_resumed)`. Never writes unvalidated payloads to the passing artifact path;
    failed fresh payloads are preserved separately in `out_dir/failed_artifacts/` with `retry_id`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    # Match write_immutable_unit_json canonical filename
    ctx_norm = f"S{context_len}" if not str(context_len).startswith("S") else str(context_len)
    # write_immutable_unit_json prepends 'S' to context_len if numeric or keeps exact string — check both cleanly
    cand_paths = [
        out_dir / f"{exp_id}__{context_len}__{arm_id}.json",
        out_dir / f"{exp_id}__S{context_len}__{arm_id}.json",
    ]
    existing_path = next((p for p in cand_paths if p.is_file()), None)
    if existing_path is not None:
        try:
            cached = json.loads(existing_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValidationGateError(f"Corrupt cached JSON at {existing_path}: {exc}") from exc
        if cached.get("config_sha256") != expected_config_sha256:
            raise ValidationGateError(
                f"Cached artifact {existing_path} config_sha256={cached.get('config_sha256')!r} "
                f"!= expected {expected_config_sha256!r}; refusing stale resume!"
            )
        if cached.get("gate_status") != "PASSED":
            raise ValidationGateError(
                f"Cached artifact {existing_path} has gate_status={cached.get('gate_status')!r} != 'PASSED'."
            )
        # Re-run full validator on cached artifact — existing file is NEVER assumed valid!
        validator_fn(cached)
        return cached, True

    # Fresh execution: validate BEFORE committing to the passing artifact path!
    raw = compute_fn()
    raw.setdefault("schema_version", "hhsa_al_v1")
    raw["config_sha256"] = expected_config_sha256
    raw["retry_id"] = retry_id
    raw["recorded_utc_epoch"] = round(time.time(), 3)
    try:
        validator_fn(raw)
    except Exception as exc:
        fail_dir = out_dir / "failed_artifacts"
        fail_dir.mkdir(parents=True, exist_ok=True)
        raw["gate_status"] = "FAILED"
        raw["gate_error"] = f"{type(exc).__name__}: {exc}"
        fail_path = fail_dir / f"{exp_id}__{ctx_norm}__{arm_id}__{retry_id}__FAILED.json"
        fail_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        raise ValidationGateError(f"Validation gate FAILED for {exp_id}/{arm_id} (saved to {fail_path}): {exc}") from exc

    raw["gate_status"] = "PASSED"
    write_immutable_unit_json(out_dir, exp_id=exp_id, context_len=context_len, arm_id=arm_id, payload=raw)
    return raw, False
