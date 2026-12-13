"""Run multiple loss-branch continuations sequentially in one container to share Triton/FLA JIT cache."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run loss-branch continuations sequentially in a single container."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--host", type=str, required=True)
    parser.add_argument("--model-root", type=str, required=True)
    parser.add_argument("--prep-cache-dir", type=str, required=True)
    parser.add_argument("--recall-train-file", action="append", required=True)
    parser.add_argument("--resume", type=str, required=True)
    parser.add_argument("--resume-indexer-checkpoint", type=str, required=True)
    parser.add_argument("--expect-checkpoint-sha256", type=str, required=True)
    parser.add_argument("--max-tokens", type=str, required=True)
    parser.add_argument("--max-opt-steps", type=str, required=True)
    parser.add_argument("--save-every-steps", type=str, default="8")
    parser.add_argument("--seed", type=str, default="42")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pin a shared Triton cache inside the container so arm 2+ reuses arm 1's JIT kernels.
    env = dict(os.environ)
    triton_cache = env.get("TRITON_CACHE_DIR") or "/tmp/hhsa_triton_cache"
    Path(triton_cache).mkdir(parents=True, exist_ok=True)
    env["TRITON_CACHE_DIR"] = triton_cache

    results: list[dict[str, object]] = []
    for arm in args.arms:
        arm_dir = out_dir / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "hhsa.training.gad_recall_distillation",
            "--config",
            args.config,
            "--arm",
            arm,
            "--host",
            args.host,
            "--model-root",
            args.model_root,
            "--prep-cache-dir",
            args.prep_cache_dir,
        ]
        for rf in args.recall_train_file:
            cmd.extend(["--recall-train-file", rf])
        cmd.extend(
            [
                "--resume",
                args.resume,
                "--resume-indexer-checkpoint",
                args.resume_indexer_checkpoint,
                "--expect-checkpoint-sha256",
                args.expect_checkpoint_sha256,
                "--allow-loss-branch",
                "--run-dir",
                str(arm_dir),
                "--max-tokens",
                args.max_tokens,
                "--max-opt-steps",
                args.max_opt_steps,
                "--save-every-steps",
                args.save_every_steps,
                "--seed",
                args.seed,
            ]
        )
        print(f"=== [PAIR RUNNER] Starting arm={arm} -> {arm_dir} ===", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env)
        elapsed = time.perf_counter() - t0
        results.append(
            {
                "arm": arm,
                "run_dir": str(arm_dir),
                "returncode": int(proc.returncode),
                "elapsed_s": round(elapsed, 3),
            }
        )
        (out_dir / "pair_summary.json").write_text(
            json.dumps({"arms": results}, indent=2), encoding="utf-8"
        )
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
    print(f"=== [PAIR RUNNER] Completed all {len(results)} arms ===", flush=True)


if __name__ == "__main__":
    main()
