"""Recover Modal Volume experiment outputs & cost ledger into local runs/phase8_modal/."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_OUT = REPO_ROOT / "runs" / "phase8_modal"
GPU_PROFILES_PATH = REPO_ROOT / "configs" / "modal" / "gpu_profiles.yaml"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=str, required=True, help="Experiment ID under /runs/phase8_modal/")
    parser.add_argument("--run-id", type=str, required=True, help="Run ID to fetch.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args = parser.parse_args()

    vol_name = yaml.safe_load(GPU_PROFILES_PATH.read_text(encoding="utf-8"))["volume"]["name"]
    local_run_dir = LOCAL_OUT / args.experiment / args.run_id
    local_run_dir.mkdir(parents=True, exist_ok=True)

    cmds = [
        [sys.executable, "-m", "modal", "volume", "get", vol_name, f"/runs/phase8_modal/{args.experiment}/{args.run_id}", str(local_run_dir.parent), "--force"],
        [sys.executable, "-m", "modal", "volume", "get", vol_name, "/runs/phase8_modal/cost_ledger.jsonl", str(LOCAL_OUT / "cost_ledger_volume.jsonl"), "--force"],
    ]
    for cmd in cmds:
        print("RUN:", " ".join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, check=True)

    if not args.dry_run:
        recovered = []
        for p in sorted(local_run_dir.rglob("*")):
            if p.is_file():
                recovered.append({"file": p.relative_to(local_run_dir).as_posix(), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
        (local_run_dir / "local_recovery_sha256.json").write_text(
            json.dumps({"experiment": args.experiment, "run_id": args.run_id, "files": recovered}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Recovered {len(recovered)} files to {local_run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
