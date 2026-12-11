"""Selectively stage only required checkpoints to Modal Volume with SHA-256 verification.

Never uploads the entire runs/ tree; checks local SHA-256 against
runs/phase8_modal/checkpoint_ledger.json before invoking `modal volume put`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
LEDGER_PATH = REPO_ROOT / "runs" / "phase8_modal" / "checkpoint_ledger.json"
EXPERIMENTS_PATH = REPO_ROOT / "configs" / "modal" / "experiments.yaml"
GPU_PROFILES_PATH = REPO_ROOT / "configs" / "modal" / "gpu_profiles.yaml"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ledger_index() -> dict[str, dict]:
    data = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    idx: dict[str, dict] = {}
    for entry in data.get("entries", []):
        idx[entry["checkpoint_path"]] = {
            "sha256": entry["checkpoint_sha256"],
            "bytes": entry["file_size_bytes"],
        }
        if entry.get("trainer_state_path") and entry.get("trainer_state_sha256"):
            idx[entry["trainer_state_path"]] = {
                "sha256": entry["trainer_state_sha256"],
                "bytes": entry["trainer_state_size_bytes"],
            }
    return idx


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=str, default=None, help="Stage checkpoints required by an experiment preset.")
    parser.add_argument("--checkpoint", action="append", default=[], help="Explicit repo-relative checkpoint path to stage.")
    parser.add_argument("--dry-run", action="store_true", help="Verify SHA-256 and print plan without uploading.")
    args = parser.parse_args()

    targets: list[str] = list(args.checkpoint)
    if args.experiment:
        exps = yaml.safe_load(EXPERIMENTS_PATH.read_text(encoding="utf-8"))["experiments"]
        if args.experiment not in exps:
            raise SystemExit(f"Unknown experiment {args.experiment!r}")
        for rel in exps[args.experiment].get("required_checkpoints", []):
            if rel not in targets:
                targets.append(rel)

    if not targets:
        print("No checkpoints requested.")
        return 0

    vol_name = yaml.safe_load(GPU_PROFILES_PATH.read_text(encoding="utf-8"))["volume"]["name"]
    ledger = load_ledger_index()
    total_bytes = 0
    plan: list[tuple[Path, str, str, int]] = []

    for rel in targets:
        rel_posix = Path(rel).as_posix()
        local_path = REPO_ROOT / rel_posix
        if not local_path.is_file():
            raise SystemExit(f"Missing local checkpoint: {local_path}")
        actual_sha = sha256_file(local_path)
        size_b = local_path.stat().st_size
        if rel_posix in ledger and ledger[rel_posix]["sha256"] != actual_sha:
            raise SystemExit(
                f"SHA-256 mismatch for {rel_posix}: expected {ledger[rel_posix]['sha256']}, got {actual_sha}"
            )
        remote_path = f"/checkpoints/{rel_posix}"
        plan.append((local_path, remote_path, actual_sha, size_b))
        total_bytes += size_b

    print(f"Staging {len(plan)} file(s), total {total_bytes / (1024**2):.2f} MiB -> volume={vol_name}")
    for local_path, remote_path, digest, size_b in plan:
        print(f"  {local_path.relative_to(REPO_ROOT).as_posix()} ({size_b / (1024**2):.2f} MiB) sha256={digest[:16]}... -> {remote_path}")
        if not args.dry_run:
            subprocess.run(
                [sys.executable, "-m", "modal", "volume", "put", vol_name, str(local_path), remote_path],
                check=True,
            )
    if args.dry_run:
        print("Dry-run complete (nothing uploaded).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
