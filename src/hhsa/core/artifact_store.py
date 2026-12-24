"""Request AD P0-2.3 — Append-Safe Immutable Per-Unit Artifact Persistence.

Guarantees NO completed experimental unit is ever overwritten by a later rerun or fast-mode pass:
  - Every unit writes to its own unique path: `<exp_id>__S<seq_len>__<arm_id>.json`
    (or appends `__r<N>` if re-executed intentionally, NEVER clobbering prior completed outputs!).
  - Every write is atomic (`.tmp` -> `.replace()`) and appends an immutable SHA-256 entry
    to `manifest_ledger.jsonl`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from hhsa.eval.verdict_engine import utc_now_iso


def write_immutable_unit_json(
    base_dir: Path,
    *,
    exp_id: str,
    context_len: int | str,
    arm_id: str,
    payload: Any,
) -> Path:
    """Atomically write an immutable per-unit JSON file (never overwrites existing completed units!)."""
    base_dir.mkdir(parents=True, exist_ok=True)
    safe_arm = str(arm_id).replace("/", "_").replace(" ", "_")
    stem = f"{exp_id}__S{context_len}__{safe_arm}"
    target = base_dir / f"{stem}.json"
    if target.exists():
        rev = 2
        while (base_dir / f"{stem}__r{rev}.json").exists():
            rev += 1
        target = base_dir / f"{stem}__r{rev}.json"

    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    tmp = target.with_suffix(".json.tmp")
    tmp.write_bytes(raw)
    tmp.replace(target)

    sha = hashlib.sha256(raw).hexdigest()
    ledger = base_dir / "manifest_ledger.jsonl"
    rec = {
        "written_at_utc": utc_now_iso(),
        "exp_id": exp_id,
        "context_len": context_len,
        "arm_id": arm_id,
        "filename": target.name,
        "bytes": len(raw),
        "sha256": sha,
    }
    with open(ledger, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    return target
