"""Stage B (S-1 Formal) Runner Prep: Dense BF16 vs Optimized Independent QSA vs Trained HHSA.

Prepared ahead of formal Stage B execution (run ONLY after Stage C analysis is approved).
Applies strictly symmetric runtime optimizations to both Independent QSA (`mode="qsa"`) and
Trained HHSA (`mode="phase5"`, `selective_g4`):
  - `fast_runtime=True`
  - `prefill_mode="dense_sdpa"`
  - `indexer_dtype="bfloat16"`
  - `kv_cache_mode` across `bf16`, `kivi_k8v4`, and `kivi_k4v4` (`G=64, W=128, S=4`)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from hhsa.eval.e2e_benchmark import DENSE_ARM, TRITON_ARM, run_e2e_benchmark

DEFAULT_F2L: dict[int, int] = {11: 7, 19: 15, 23: 15, 31: 27}


def build_stage_b_arm_configs(
    *,
    follower_to_leader: dict[int, int],
    kv_cache_modes: tuple[str, ...] = ("bf16", "kivi_k8v4", "kivi_k4v4"),
) -> list[dict[str, Any]]:
    """Build symmetric arm configs comparing Independent QSA (group_size=1) and Phase-5 HHSA (selective_g4)."""
    arms: list[dict[str, Any]] = []
    for kv_mode in kv_cache_modes:
        arms.append(
            {
                "label": f"independent_qsa_{kv_mode}",
                "mode": "phase5",
                "group_size": 1,
                "kv_cache_mode": kv_mode,
                "follower_mode": "reuse",
                "follower_to_leader": None,
                "fast_runtime": True,
                "prefill_mode": "dense_sdpa",
                "indexer_dtype": "bfloat16",
            }
        )
        arms.append(
            {
                "label": f"hhsa_phase5_{kv_mode}",
                "mode": "phase5",
                "group_size": 4,
                "kv_cache_mode": kv_mode,
                "follower_mode": "reuse",
                "follower_to_leader": dict(follower_to_leader),
                "fast_runtime": True,
                "prefill_mode": "dense_sdpa",
                "indexer_dtype": "bfloat16",
            }
        )
    return arms


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/vol/models"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/vol/checkpoints/runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt"),
    )
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192, 16384, 32768])
    parser.add_argument("--gen-tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--follower-to-leader", type=str, default="11:7,19:15,23:15,31:27")
    parser.add_argument("--kv-modes", type=str, nargs="+", default=["bf16", "kivi_k8v4", "kivi_k4v4"])
    args = parser.parse_args()

    f2l_map: dict[int, int] = {}
    for pair in args.follower_to_leader.split(","):
        pair = pair.strip()
        if not pair:
            continue
        f_s, l_s = pair.split(":", 1)
        f2l_map[int(f_s)] = int(l_s)
    if not f2l_map:
        f2l_map = dict(DEFAULT_F2L)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    arm_configs = build_stage_b_arm_configs(
        follower_to_leader=f2l_map,
        kv_cache_modes=tuple(args.kv_modes),
    )

    t0 = time.perf_counter()
    reports: dict[str, Any] = {}
    for idx, cfg in enumerate(arm_configs):
        out_file = args.out_dir / f"stage_b_{cfg['label']}.json"
        print(
            f"[Stage B +{time.perf_counter() - t0:6.1f}s] ({idx + 1}/{len(arm_configs)}) "
            f"Running {cfg['label']} (mode={cfg['mode']}, group_size={cfg['group_size']}, "
            f"kv={cfg['kv_cache_mode']}, skip_dense={idx > 0})",
            flush=True,
        )
        reports[cfg["label"]] = run_e2e_benchmark(
            out=out_file,
            lengths=args.lengths,
            gen_tokens=args.gen_tokens,
            warmup=args.warmup,
            repeats=args.repeats,
            mode=cfg["mode"],
            group_size=cfg["group_size"],
            checkpoint=args.checkpoint,
            host="qwen35-9b",
            model_root=args.model_root,
            device=device,
            dtype=torch.bfloat16,
            seed=42,
            follower_mode=cfg["follower_mode"],
            follower_to_leader=cfg["follower_to_leader"],
            fast_runtime=cfg["fast_runtime"],
            strict_validation=True,
            prefill_mode=cfg["prefill_mode"],
            indexer_dtype=cfg["indexer_dtype"],
            kv_cache_mode=cfg["kv_cache_mode"],
            kivi_group_size=64,
            kivi_recent_window=128,
            kivi_sink_tokens=4,
            skip_dense_mask=True,
            skip_dense=(idx > 0),
        )
        print(
            f"[Stage B +{time.perf_counter() - t0:6.1f}s] Finished {cfg['label']} -> {out_file.name}",
            flush=True,
        )

    summary = {
        "schema_version": "1.0",
        "host": "qwen35-9b",
        "lengths": args.lengths,
        "gen_tokens": args.gen_tokens,
        "arms": {
            "dense_bf16": reports[arm_configs[0]["label"]].get("arms", {}).get(DENSE_ARM),
            **{
                label: rep.get("arms", {}).get(TRITON_ARM)
                for label, rep in reports.items()
            },
        },
    }
    (args.out_dir / "stage_b_formal_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
