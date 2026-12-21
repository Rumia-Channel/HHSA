"""Phase 8B formal dev Gate evaluation (Gate 8B-L2 / Gate 8B-L3) on Qwen3.5-9B-Base.

Purpose
-------
Evaluate the frozen Qwen3.5-9B-Base model with the proven Selective g4 BF16 HHSA
backend (StaticFusedSparseBackend, r=4, normalized, no KIVI) against a fair Dense
Native BF16 reference on the PG-19 dev split at 16K and 32K, using one shared
protocol for both arms.

Pre-registered dev-only Gate criteria (docs/phase8b_8c_completion_plan_20261215.md
section 2 H8B-L2/L3 and AGENTS.md section 13):
  * paired book-level delta NLL (HHSA - Dense) mean <= 0.03 nats/token
  * book-level paired bootstrap 95% CI upper bound <= 0.03 nats/token
  * Needle/Passkey retrieval absolute drop (Dense - HHSA) <= 2.0 percentage points
  * dev split only; sealed_test is never read or written (sealed_test_untouched=true)

The retrieval probe is a custom RULER-style synthetic needle/passkey task and is
NOT the official RULER benchmark. Dense solvability (identifiability) is recorded.

The module is deliberately importable without torch: all evaluation/aggregation,
paired bootstrap, Gate decision, needle prompt construction, persistence and JSON
schema helpers are pure Python. Torch/Transformers/repo runtime objects are
imported lazily inside the GPU evaluation routines.

CLI example:
  python -m hhsa.eval.p8b_formal_gate
      --out-dir /vol/runs/phase8_modal/s3_formal_gate_16k_32k/<run_id>
      --model-root /vol/models
      --corpus-dir /vol/data/pg19_long_v1
      --checkpoint /vol/runs/phase8_modal/s3_gad_9b_arm3_32k_screen/s3_gad_9b_arm3_32k_screen_20261212T094405Z/stage_checkpoints/stage0_L8192_indexer.pt
      --lengths 16384 32768
      --budget-specs 2048:8192 4096:16384
      --n-books 9 --nll-eval-tokens 32 --retrieval-trials 15
      --max-wall-s 1100 --resume
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Frozen defaults and pre-registered thresholds
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0"
PURPOSE = "phase8b_formal_gate_dev_evaluation"
SPLIT = "dev"

DEFAULT_CHECKPOINT = (
    "/vol/runs/phase8_modal/s3_gad_9b_arm3_32k_screen/"
    "s3_gad_9b_arm3_32k_screen_20261212T094405Z/"
    "stage_checkpoints/stage0_L8192_indexer.pt"
)
DEFAULT_MODEL_ROOT = "/vol/models"
DEFAULT_CORPUS_DIR = "/vol/data/pg19_long_v1"
DEFAULT_MODEL_KEY = "qwen35-9b"
DEFAULT_LENGTHS = (16384, 32768)
DEFAULT_N_BOOKS = 9
DEFAULT_NLL_EVAL_TOKENS = 32
DEFAULT_RETRIEVAL_TRIALS = 15
DEFAULT_DEPTHS = (0.1, 0.3, 0.5, 0.7, 0.9)
DEFAULT_MAX_NEW_TOKENS = 24
DEFAULT_BUDGET_SPECS = ("2048:8192",)
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 20261212
DEFAULT_MAX_WALL_S = 900.0
FORMAL_MIN_SPEED_GEN_TOKENS = 128
FORMAL_MIN_SPEED_REPEATS = 5
FORMAL_MIN_SPEED_WARMUP = 3
DEFAULT_SPEED_GEN_TOKENS = FORMAL_MIN_SPEED_GEN_TOKENS
DEFAULT_SPEED_REPEATS = FORMAL_MIN_SPEED_REPEATS
DEFAULT_SPEED_WARMUP = FORMAL_MIN_SPEED_WARMUP
VALID_EVAL_TIERS = ("formal", "screening", "smoke")
A100_80GB_USD_PER_SEC = 0.000994
SPEED_RESERVE_S = 12.0

# Proven Qwen3.5-9B Selective g4 follower -> leader mapping (mirrors
# hhsa.eval.s1_stage_b_optimized.DEFAULT_F2L). The full-attention layer list itself
# is always derived dynamically from the loaded model config.
DEFAULT_F2L: dict[int, int] = {11: 7, 19: 15, 23: 15, 31: 27}

# Two-sided 95% Student-t critical values by degrees of freedom (matches
# hhsa.eval.s2_long_quality_ablation._T_CRIT_95).
_T_CRIT_95: dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    11: 2.200985,
    12: 2.178813,
    15: 2.131450,
    20: 2.085963,
}

PRE_REGISTERED_CRITERIA: dict[str, Any] = {
    "criteria_source": "docs/phase8b_8c_completion_plan_20261215.md section 2 H8B-L2/L3; AGENTS.md section 13",
    "max_paired_delta_nll_nats_per_token": 0.03,
    "max_paired_bootstrap_ci95_upper_nats_per_token": 0.03,
    "paired_delta_definition": "HHSA - Dense, book-level mean over evaluated continuation tokens then mean over books",
    "bootstrap_unit": "book",
    "bootstrap_confidence": 0.95,
    "bootstrap_resamples_default": DEFAULT_BOOTSTRAP_RESAMPLES,
    "bootstrap_seed_default": DEFAULT_BOOTSTRAP_SEED,
    "max_retrieval_absolute_drop_pp": 2.0,
    "retrieval_identifiability_requirement": "at least one Dense-solvable trial is required to judge non-inferiority",
    "dev_only": True,
    "sealed_test_untouched": True,
    "official_ruler_benchmark": False,
}

RETRIEVAL_TASK_ORIGIN = "custom_ruler_style_synthetic_needle_passkey_NOT_official_ruler"
PAIRED_NLL_CORPUS_POLICY = (
    "single_coherent_non_repeating_pg19_dev_books_teacher_forced_shared_prompt_continuation"
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def gate_id_for_length(seq_len: int) -> str:
    if int(seq_len) == 16384:
        return "Gate 8B-L2"
    if int(seq_len) == 32768:
        return "Gate 8B-L3"
    return f"Gate 8B-L{int(seq_len)}"


def _t_crit_95(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df > 20:
        return 1.959964
    keys = sorted(_T_CRIT_95.keys())
    for lo, hi in zip(keys[:-1], keys[1:]):
        if lo < df < hi:
            frac = (df - lo) / (hi - lo)
            return _T_CRIT_95[lo] + frac * (_T_CRIT_95[hi] - _T_CRIT_95[lo])
    return 1.959964


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmSpec:
    """Declarative specification for one evaluation arm."""

    arm_id: str
    kind: str  # "dense" | "hhsa"
    k_tokens: int | None = None
    c_tokens: int | None = None
    block_size: int = 4
    sharing_mode: str = "dense"
    follower_to_leader: tuple[tuple[int, int], ...] = ()
    enforce_sink_in_sel: bool = True
    mandatory_sink_blocks: int = 1

    def follower_map(self) -> dict[int, int]:
        return {int(f): int(l) for f, l in self.follower_to_leader}

    def budget_dict(self) -> dict[str, Any]:
        if self.kind == "dense":
            return {
                "unit_policy": "dense_full_context",
                "block_size_tokens": int(self.block_size),
                "k_tokens": None,
                "k_blocks": None,
                "c_tokens": None,
                "c_blocks": None,
                "sharing_mode": self.sharing_mode,
            }
        r = int(self.block_size)
        return {
            "unit_policy": "K_and_C_specified_in_tokens_and_blocks",
            "block_size_tokens": r,
            "k_tokens": int(self.k_tokens) if self.k_tokens is not None else None,
            "k_blocks": (int(self.k_tokens) // r) if self.k_tokens is not None else None,
            "c_tokens": int(self.c_tokens) if self.c_tokens is not None else None,
            "c_blocks": (int(self.c_tokens) // r) if self.c_tokens is not None else None,
            "sharing_mode": self.sharing_mode,
            "follower_to_leader": {str(k): int(v) for k, v in sorted(self.follower_map().items())},
            "mandatory_sink_blocks": int(self.mandatory_sink_blocks),
            "enforce_sink_in_sel": bool(self.enforce_sink_in_sel),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "kind": self.kind,
            "k_tokens": self.k_tokens,
            "c_tokens": self.c_tokens,
            "block_size": int(self.block_size),
            "sharing_mode": self.sharing_mode,
            "follower_to_leader": {str(k): int(v) for k, v in sorted(self.follower_map().items())},
            "enforce_sink_in_sel": bool(self.enforce_sink_in_sel),
            "mandatory_sink_blocks": int(self.mandatory_sink_blocks),
            "budget": self.budget_dict(),
        }


@dataclass
class NeedleSample:
    """Custom RULER-style single-needle passkey prompt built from real PG-19 filler."""

    sample_id: str
    task: str
    seq_len: int
    split: str
    seed: int
    depth: float
    prompt_ids: list[int]
    expected_values: list[str]
    evidence_spans: list[tuple[int, int]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Budget, arm, and CLI parsing helpers
# ---------------------------------------------------------------------------


def parse_layer_int_map(specs: Sequence[str] | None) -> dict[int, int]:
    """Parse `LAYER:DIST` specs (e.g. `7:8192`) into a `{layer: max_rel_dist}` map."""
    out: dict[int, int] = {}
    for raw in specs or []:
        text = str(raw).strip()
        if ":" not in text:
            raise ValueError(f"layer:value spec must be L:D (e.g. 7:8192), got {raw!r}")
        layer_str, val_str = text.split(":", 1)
        try:
            layer = int(layer_str.strip())
            val = int(val_str.strip())
        except ValueError as exc:
            raise ValueError(f"layer:value spec must contain integers L:D, got {raw!r}") from exc
        if layer < 0:
            raise ValueError(f"layer index must be >= 0, got {layer}")
        if val <= 0:
            raise ValueError(f"relative-distance clamp must be > 0, got {val}")
        if layer in out:
            raise ValueError(f"duplicate layer {layer} in --leader-rel-dist-clamp")
        out[layer] = val
    return out


def parse_follower_to_leader(specs: str | Sequence[str] | Mapping[int, int] | None) -> dict[int, int]:
    """Parse shared-KV F=L, F:L, comma/space lists; F=leader,F=leader; preserves empty."""
    if not specs: return {}
    if isinstance(specs, Mapping): return {int(k): int(v) for k, v in specs.items()}
    if isinstance(specs, str): raw_items = [x for x in re.split(r"[,\s]+", specs.strip()) if x]
    else:
        raw_items=[]
        for raw in specs:
            raw_items.extend(x for x in re.split(r"[,\s]+", str(raw).strip()) if x)
    out: dict[int,int]={}
    for raw in raw_items:
        if "=" in raw: left,right=raw.split("=",1)
        elif ":" in raw: left,right=raw.split(":",1)
        else: raise ValueError(f"follower:leader spec must be F=L or F:L, got {raw!r}")
        try: follower=int(left.strip()); leader=int(right.strip())
        except ValueError as exc: raise ValueError(f"integer follower/leader expected, got {raw!r}") from exc
        if follower <0 or leader <0 or follower==leader: raise ValueError(f"invalid follower/leader {raw!r}")
        if follower in out and out[follower]!=leader: raise ValueError(f"duplicate follower {follower}")
        out[follower]=leader
    return out


def parse_budget_specs(
    budget_specs: Sequence[str] | None = None,
    k_tokens: Sequence[int] | None = None,
    c_tokens: Sequence[int] | None = None,
) -> list[tuple[int, int]]:
    """Resolve K/C budget pairs from --budget-specs, --k-tokens/--c-tokens, or defaults."""
    pairs: list[tuple[int, int]] = []
    if budget_specs:
        for raw in budget_specs:
            text = str(raw).strip()
            if ":" not in text:
                raise ValueError(f"budget spec must be K:C (e.g. 2048:8192), got {raw!r}")
            k_str, c_str = text.split(":", 1)
            try:
                k = int(k_str.strip())
                c = int(c_str.strip())
            except ValueError as exc:
                raise ValueError(f"budget spec must contain integers K:C, got {raw!r}") from exc
            if k <= 0 or c <= 0:
                raise ValueError(f"K and C must be positive integers, got {raw!r}")
            if c < k:
                raise ValueError(f"C must be >= K, got {raw!r}")
            pairs.append((k, c))
    elif k_tokens:
        ks = [int(k) for k in k_tokens]
        if c_tokens:
            cs = [int(c) for c in c_tokens]
            if len(cs) != len(ks):
                raise ValueError(
                    f"--c-tokens length ({len(cs)}) must match --k-tokens length ({len(ks)}); "
                    "or use --budget-specs K:C pairs"
                )
            for k, c in zip(ks, cs):
                if k <= 0 or c <= 0:
                    raise ValueError(f"K and C must be positive integers, got K={k}, C={c}")
                if c < k:
                    raise ValueError(f"C must be >= K, got K={k}, C={c}")
                pairs.append((k, c))
        else:
            for k in ks:
                if k <= 0:
                    raise ValueError(f"K must be positive, got {k}")
                pairs.append((k, 4 * k))
    elif c_tokens:
        raise ValueError("--c-tokens requires --k-tokens (or pass --budget-specs K:C)")
    else:
        pairs = [(2048, 8192)]

    unique: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for pair in pairs:
        if pair not in seen:
            seen.add(pair)
            unique.append(pair)
    if not unique:
        raise ValueError("No K/C budget specs resolved")
    return unique


def build_arms(
    budget_pairs: Sequence[tuple[int, int]],
    *,
    block_size: int = 4,
    follower_to_leader: Mapping[int, int] | None = None,
) -> list[ArmSpec]:
    """Build Dense reference arm + one Selective g4 BF16 HHSA arm per K/C pair."""
    r = int(block_size)
    if r <= 0:
        raise ValueError(f"block_size must be positive, got {r}")
    f2l = dict(DEFAULT_F2L if follower_to_leader is None else follower_to_leader)
    f2l_tuple = tuple(sorted((int(k), int(v)) for k, v in f2l.items()))
    arms: list[ArmSpec] = [
        ArmSpec(
            arm_id="dense_native_bf16",
            kind="dense",
            block_size=r,
            sharing_mode="dense",
        )
    ]
    seen = {arms[0].arm_id}
    for k, c in budget_pairs:
        k_int, c_int = int(k), int(c)
        if k_int <= 0 or c_int <= 0 or c_int < k_int:
            raise ValueError(f"Invalid budget K={k_int}, C={c_int}; require 0 < K <= C")
        if k_int % r != 0:
            raise ValueError(f"K={k_int} must be divisible by block_size={r}")
        if c_int % r != 0:
            raise ValueError(f"C={c_int} must be divisible by block_size={r}")
        arm_id = f"hhsa_g4_k{k_int}_c{c_int}"
        if arm_id in seen:
            continue
        seen.add(arm_id)
        arms.append(
            ArmSpec(
                arm_id=arm_id,
                kind="hhsa",
                k_tokens=k_int,
                c_tokens=c_int,
                block_size=r,
                sharing_mode="selective_g4_4L",
                follower_to_leader=f2l_tuple,
                enforce_sink_in_sel=True,
                mandatory_sink_blocks=1,
            )
        )
    return arms


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path(DEFAULT_MODEL_ROOT))
    parser.add_argument("--model-key", default=DEFAULT_MODEL_KEY, help="Model host key from hhsa.eval.phase7_portability.HOSTS")
    parser.add_argument("--corpus-dir", type=Path, default=Path(DEFAULT_CORPUS_DIR))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(DEFAULT_CHECKPOINT),
        help="Indexer checkpoint (.pt). Defaults to preserved arm3_stage0_L8192. "
        "Can be swapped, e.g. .../stage_checkpoints/stage2_L32768_indexer.pt",
    )
    parser.add_argument("--lengths", type=int, nargs="+", default=list(DEFAULT_LENGTHS))
    parser.add_argument(
        "--follower-to-leader",
        default=None,
        help="Optional shared-KV map F=L,F=L,...; omitted preserves Qwen9B default on qwen35-9b, empty other models",
    )
    parser.add_argument(
        "--budget-specs",
        nargs="+",
        default=None,
        metavar="K:C",
        help="One or more K:C budgets, e.g. --budget-specs 2048:8192 4096:16384",
    )
    parser.add_argument(
        "--k-tokens",
        type=int,
        nargs="+",
        default=None,
        help="Optional K values; each gets C=4*K unless --c-tokens is supplied",
    )
    parser.add_argument(
        "--c-tokens",
        type=int,
        nargs="+",
        default=None,
        help="Optional C values paired positionally with --k-tokens",
    )
    parser.add_argument("--n-books", type=int, default=DEFAULT_N_BOOKS)
    parser.add_argument("--nll-eval-tokens", type=int, default=DEFAULT_NLL_EVAL_TOKENS)
    parser.add_argument("--retrieval-trials", type=int, default=DEFAULT_RETRIEVAL_TRIALS)
    parser.add_argument("--depths", type=float, nargs="+", default=list(DEFAULT_DEPTHS))
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--skip-speed", action="store_true", default=False)
    parser.add_argument("--speed-gen-tokens", type=int, default=DEFAULT_SPEED_GEN_TOKENS)
    parser.add_argument("--speed-repeats", type=int, default=DEFAULT_SPEED_REPEATS)
    parser.add_argument("--speed-warmup-steps", type=int, default=DEFAULT_SPEED_WARMUP)
    parser.add_argument(
        "--eval-tier",
        choices=VALID_EVAL_TIERS,
        default="formal",
        help="Explicit evaluation tier: formal (enforces gen>=128, repeats>=5, warmup>=3), screening, or smoke (non-formal can never emit formal_gate_passed=True)",
    )
    parser.add_argument(
        "--allow-policy-override-as-hybrid-ablation",
        action="store_true",
        default=False,
        help="Explicitly allow CLI --layer-k/c-override on top of --budget-policy-json and reclassify run as hybrid_manual_ablation",
    )
    parser.add_argument(
        "--rerank-followers",
        type=int,
        nargs="*",
        default=[],
        help="Follower layers that re-rank the leader candidate pool with their own Indexer (e.g. 11 23)",
    )
    parser.add_argument(
        "--leader-rel-dist-clamp",
        nargs="*",
        default=[],
        metavar="LAYER:DIST",
        help="Leader relative-distance clamp specs, e.g. 7:8192 (L7 clamp8k)",
    )
    parser.add_argument(
        "--layer-k-override",
        nargs="*",
        default=[],
        metavar="LAYER:K",
        help="Optional per-layer token budget K overrides for Layer-Adaptive K/C, e.g. 27:8192 31:8192",
    )
    parser.add_argument(
        "--layer-c-override",
        nargs="*",
        default=[],
        metavar="LAYER:C",
        help="Optional per-leader candidate pool C overrides for Layer-Adaptive K/C, e.g. 27:32768",
    )
    parser.add_argument(
        "--bf16-num-splits",
        type=int,
        default=16,
        help="Bounded Split-K splits for BF16 sparse decode (16=default FlashDecoding; 1=legacy unsplit)",
    )
    parser.add_argument(
        "--kv-mode",
        choices=("bf16", "kivi_k8v4", "kivi_k4v4"),
        default="bf16",
        help="Main KV cache mode for HHSA arms (Dense reference always runs native BF16 StaticCache)",
    )
    parser.add_argument(
        "--kivi-num-splits",
        type=int,
        default=16,
        help="Bounded Split-K splits for KIVI static sparse decode (default 16)",
    )
    parser.add_argument(
        "--kivi-kernel-variant",
        choices=["ref", "opt_v1", "opt_v2", "r25_gqa1_d128", "r25_gqa2_d128", "r25_gqa4_d128"],
        default="ref",
        help="KIVI K8V4 Split-K kernel variant (ref=untouched reference, opt_v2=b8834d1 baseline, r25_gqa{1,2,4}_d128=R25 2x128 tiled)",
    )
    parser.add_argument(
        "--topk-mode",
        choices=["torch_topk", "torch_topk_unsorted", "exact_triton_radix_hist", "exact_hierarchical_2stage", "approx_blockwise_topm"],
        default="torch_topk",
        help="R26 Top-K selection mode for INT8 leaders (default: torch_topk b8834d1 baseline).",
    )
    parser.add_argument(
        "--l3-temporal-reuse",
        action="store_true",
        default=False,
        help="R28: Enable strictly L3-only temporal reuse (forbids L7/L15/L27; default False).",
    )
    parser.add_argument("--l3-drift-threshold", type=float, default=0.08)
    parser.add_argument("--l3-max-reuse-interval", type=int, default=8)
    parser.add_argument(
        "--dense-kv-mode",
        choices=["bf16", "kivi_k8v4"],
        default="bf16",
        help="KV cache mode for the Dense arm (bf16=native Dense BF16; kivi_k8v4=100%% dense K8V4 control with zero sparse selection)",
    )
    parser.add_argument(
        "--use-int8-indexer",
        action="store_true",
        default=False,
        help="Enable INT8 Tensor Core Indexer Exact on leader layers inside StaticFusedSparseBackend",
    )
    parser.add_argument(
        "--budget-policy-json",
        type=Path,
        default=None,
        help="Optional train-calibrated Auto Layer-Adaptive K/C policy JSON (keys: k_per_layer, c_per_leader)",
    )
    parser.add_argument("--max-wall-s", type=float, default=DEFAULT_MAX_WALL_S)
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume an existing out-dir after verifying the immutable run fingerprint",
    )
    parser.add_argument(
        "--min-book-tokens",
        type=int,
        default=0,
        help="Optional minimum tokenized book length for book selection (e.g. 131072 to enforce identical 8 books across separate 64K and 128K runs).",
    )
    parser.add_argument(
        "--temporal-telemetry",
        action="store_true",
        default=False,
        help="Run a dedicated measurement-only R5 temporal selection telemetry pass AFTER formal speed (zero speed contamination, zero selection mutation).",
    )
    parser.add_argument(
        "--temporal-telemetry-steps",
        type=int,
        default=32,
        help="Autoregressive decode steps for the isolated temporal telemetry pass (default: 32).",
    )
    parser.add_argument(
        "--temporal-telemetry-books",
        type=int,
        default=2,
        help="Number of dev books for the isolated temporal telemetry pass (default: 2).",
    )
    parser.add_argument(
        "--strict-explicit-budgets",
        action="store_true",
        default=False,
        help="Require explicit K for EVERY full-attention layer and explicit C for EVERY leader; fail-fast BEFORE evaluation if applied K/C differs from requested K/C (fixes R15 follower inheritance).",
    )
    parser.add_argument(
        "--seed-dense-from-dir",
        type=Path,
        default=None,
        help="Optionally reuse identical same-session dense_native_bf16 records/speed from an existing run dir after verifying model_revision, corpus_sha256, nll_eval_tokens, and speed protocol match.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> dict[str, Any]:
    """Validate CLI args without touching torch/model files; return normalized config fields."""
    lengths: list[int] = []
    for raw in args.lengths:
        val = int(raw)
        if val <= 0:
            raise ValueError(f"--lengths must be positive, got {val}")
        if val not in lengths:
            lengths.append(val)
    if not lengths:
        raise ValueError("--lengths must contain at least one positive length")
    if int(args.n_books) < 1:
        raise ValueError("--n-books must be >= 1")
    if int(args.nll_eval_tokens) < 1:
        raise ValueError("--nll-eval-tokens must be >= 1")
    if int(args.retrieval_trials) < 0:
        raise ValueError("--retrieval-trials must be >= 0")
    if int(args.max_new_tokens) < 1:
        raise ValueError("--max-new-tokens must be >= 1")
    if int(args.bootstrap_resamples) < 1:
        raise ValueError("--bootstrap-resamples must be >= 1")
    if float(args.max_wall_s) <= 0:
        raise ValueError("--max-wall-s must be > 0")
    if int(args.speed_gen_tokens) < 1:
        raise ValueError("--speed-gen-tokens must be >= 1")
    if int(args.speed_repeats) < 1:
        raise ValueError("--speed-repeats must be >= 1")
    speed_warmup_steps = int(getattr(args, "speed_warmup_steps", DEFAULT_SPEED_WARMUP))
    if speed_warmup_steps < 1:
        raise ValueError("--speed-warmup-steps must be >= 1")
    eval_tier = str(getattr(args, "eval_tier", "formal")).strip().lower()
    if eval_tier not in VALID_EVAL_TIERS:
        raise ValueError(f"--eval-tier must be one of {VALID_EVAL_TIERS}, got {eval_tier!r}")
    if eval_tier == "formal" and not bool(args.skip_speed):
        if int(args.speed_gen_tokens) < FORMAL_MIN_SPEED_GEN_TOKENS:
            raise ValueError(
                f"formal tier requires --speed-gen-tokens >= {FORMAL_MIN_SPEED_GEN_TOKENS} "
                f"(got {int(args.speed_gen_tokens)}); use --eval-tier screening|smoke for shortened runs"
            )
        if int(args.speed_repeats) < FORMAL_MIN_SPEED_REPEATS:
            raise ValueError(
                f"formal tier requires --speed-repeats >= {FORMAL_MIN_SPEED_REPEATS} "
                f"(got {int(args.speed_repeats)}); use --eval-tier screening|smoke for shortened runs"
            )
        if speed_warmup_steps < FORMAL_MIN_SPEED_WARMUP:
            raise ValueError(
                f"formal tier requires --speed-warmup-steps >= {FORMAL_MIN_SPEED_WARMUP} "
                f"(got {speed_warmup_steps}); use --eval-tier screening|smoke for shortened runs"
            )
    depths = [float(d) for d in args.depths]
    for d in depths:
        if not (0.0 <= d <= 1.0):
            raise ValueError(f"--depths values must be in [0, 1], got {d}")
    if int(args.retrieval_trials) > 0 and not depths:
        raise ValueError("--depths must be non-empty when --retrieval-trials > 0")
    if str(args.checkpoint) and not Path(args.checkpoint).exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}. On Modal mount the /vol volume and pass a valid .pt path."
        )
    if not Path(args.model_root).exists():
        raise FileNotFoundError(f"Model root not found: {args.model_root}")
    if not Path(args.corpus_dir).is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {args.corpus_dir}")
    pairs = parse_budget_specs(args.budget_specs, args.k_tokens, args.c_tokens)
    return {
        "lengths": lengths,
        "depths": depths,
        "budget_pairs": pairs,
    }


# ---------------------------------------------------------------------------
# Pure-Python statistics, aggregation, and Gate decision
# ---------------------------------------------------------------------------


def _compute_book_level_paired_delta_stats_pure(
    cand_by_book: Mapping[str, Sequence[float]],
    ref_by_book: Mapping[str, Sequence[float]],
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Book-cluster paired delta-NLL stats (algorithmically mirrors s2_long_quality_ablation)."""
    common_ids = sorted(set(cand_by_book.keys()) & set(ref_by_book.keys()))
    if not common_ids:
        return {
            "n_books": 0,
            "total_tokens": 0,
            "mean_delta": None,
            "ci_interpretation": "exploratory_diagnostic_only_small_book_count_NOT_statistical_non_inferiority_proof",
        }

    book_deltas: dict[str, float] = {}
    book_cand_means: list[float] = []
    book_ref_means: list[float] = []
    total_tokens = 0
    for bid in common_ids:
        c_toks = [float(x) for x in cand_by_book[bid]]
        r_toks = [float(x) for x in ref_by_book[bid]]
        if len(c_toks) != len(r_toks) or not c_toks:
            continue
        deltas = [c - r for c, r in zip(c_toks, r_toks)]
        book_deltas[bid] = statistics.fmean(deltas)
        book_cand_means.append(statistics.fmean(c_toks))
        book_ref_means.append(statistics.fmean(r_toks))
        total_tokens += len(deltas)

    vals = [book_deltas[bid] for bid in sorted(book_deltas.keys())]
    n_books = len(vals)
    if n_books == 0:
        return {
            "n_books": 0,
            "total_tokens": 0,
            "mean_delta": None,
            "ci_interpretation": "exploratory_diagnostic_only_small_book_count_NOT_statistical_non_inferiority_proof",
        }

    mean_d = statistics.fmean(vals)
    med_d = statistics.median(vals)
    boot_ci95: list[float] | None = None
    if n_books > 1:
        std_b = statistics.stdev(vals)
        se_b = std_b / math.sqrt(n_books)
        t_val = _t_crit_95(n_books - 1)
        t_ci95: list[float] | None = [
            round(mean_d - t_val * se_b, 6),
            round(mean_d + t_val * se_b, 6),
        ]
        rng = random.Random(int(bootstrap_seed))
        boot_means: list[float] = []
        for _ in range(int(n_bootstrap)):
            sample = [vals[rng.randrange(n_books)] for _ in range(n_books)]
            boot_means.append(sum(sample) / n_books)
        boot_means.sort()
        lo_idx = int(0.025 * (int(n_bootstrap) - 1))
        hi_idx = int(0.975 * (int(n_bootstrap) - 1))
        boot_ci95 = [round(boot_means[lo_idx], 6), round(boot_means[hi_idx], 6)]
    else:
        std_b = 0.0
        se_b = 0.0
        t_ci95 = None

    return {
        "n_books": n_books,
        "total_tokens": total_tokens,
        "mean_delta": round(mean_d, 6),
        "median_book_delta": round(med_d, 6),
        "std_across_books": round(std_b, 6),
        "se_across_books": round(se_b, 6),
        "min_book_delta": round(min(vals), 6),
        "max_book_delta": round(max(vals), 6),
        "book_paired_t_ci95": t_ci95,
        "book_cluster_bootstrap_ci95": boot_ci95,
        "cand_mean_nll": round(statistics.fmean(book_cand_means), 6),
        "ref_mean_nll": round(statistics.fmean(book_ref_means), 6),
        "per_book_delta": {k: round(v, 6) for k, v in sorted(book_deltas.items())},
        "ci_interpretation": "exploratory_diagnostic_only_small_book_count_NOT_statistical_non_inferiority_proof",
    }


def compute_book_level_paired_delta_stats(
    cand_by_book: Mapping[str, Sequence[float]],
    ref_by_book: Mapping[str, Sequence[float]],
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    pure: bool = False,
) -> dict[str, Any]:
    """Compute book-level paired delta-NLL stats.

    Reuses hhsa.eval.s2_long_quality_ablation.compute_book_level_paired_delta_stats when
    torch/transformers are available; otherwise (or with pure=True) falls back to the
    algorithmically identical pure-Python implementation above.
    """
    if not pure:
        try:
            from hhsa.eval.s2_long_quality_ablation import (
                compute_book_level_paired_delta_stats as _canonical,
            )
        except ImportError:
            _canonical = None
        if _canonical is not None:
            return _canonical(
                cand_by_book,
                ref_by_book,
                n_bootstrap=int(n_bootstrap),
                bootstrap_seed=int(bootstrap_seed),
            )
    return _compute_book_level_paired_delta_stats_pure(
        cand_by_book,
        ref_by_book,
        n_bootstrap=int(n_bootstrap),
        bootstrap_seed=int(bootstrap_seed),
    )


def _safe_exp(value: float | None) -> float | None:
    if value is None:
        return None
    if not math.isfinite(value) or value > 700.0:
        return None
    return round(math.exp(value), 6)


def _records_for(
    records: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]] | None,
    arm_id: str,
    length_key: str,
) -> list[dict[str, Any]]:
    if not records:
        return []
    by_len = records.get(arm_id) or {}
    raw = by_len.get(length_key)
    if raw is None:
        raw = by_len.get(int(length_key)) if str(length_key).isdigit() else None
    return [dict(r) for r in (raw or [])]


def _speed_for(
    speed_records: Mapping[str, Mapping[str, Mapping[str, Any]]] | None,
    arm_id: str,
    length_key: str,
) -> dict[str, Any] | None:
    if not speed_records:
        return None
    by_len = speed_records.get(arm_id) or {}
    raw = by_len.get(length_key)
    if raw is None and str(length_key).isdigit():
        raw = by_len.get(int(length_key))
    return dict(raw) if raw is not None else None


def _book_nlls(records: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for rec in records:
        doc_id = str(rec.get("doc_id") or rec.get("sample_id") or "")
        per_tok = rec.get("per_token_nll")
        if doc_id and isinstance(per_tok, (list, tuple)) and per_tok:
            out[doc_id] = [float(x) for x in per_tok]
    return out


def aggregate_paired_nll(
    nll_records_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    arms: Sequence[ArmSpec],
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    pure_stats: bool = False,
) -> dict[str, Any]:
    """Aggregate per-book paired NLL, PPL, and book-level bootstrap delta stats."""
    dense_arm = next((a for a in arms if a.kind == "dense"), None)
    if dense_arm is None:
        raise ValueError("arms must include a dense reference arm")
    dense_by_book = _book_nlls(nll_records_by_arm.get(dense_arm.arm_id, []))

    by_arm: dict[str, dict[str, Any]] = {}
    record_index: dict[str, dict[str, Mapping[str, Any]]] = {}
    for arm in arms:
        recs = list(nll_records_by_arm.get(arm.arm_id, []))
        by_book = _book_nlls(recs)
        idx: dict[str, Mapping[str, Any]] = {}
        for rec in recs:
            doc_id = str(rec.get("doc_id") or rec.get("sample_id") or "")
            if doc_id:
                idx[doc_id] = rec
        record_index[arm.arm_id] = idx
        per_book: dict[str, dict[str, Any]] = {}
        for doc_id in sorted(by_book.keys()):
            per_tok = by_book[doc_id]
            mean_nll = statistics.fmean(per_tok)
            rec = idx.get(doc_id, {})
            per_book[doc_id] = {
                "doc_id": doc_id,
                "title": rec.get("title", ""),
                "n_tokens": len(per_tok),
                "mean_nll": round(mean_nll, 6),
                "ppl": _safe_exp(mean_nll),
                "prompt_token_ids_sha256": rec.get("prompt_token_ids_sha256"),
                "continuation_token_ids_sha256": rec.get("continuation_token_ids_sha256"),
                "wall_s": rec.get("wall_s"),
            }
        all_tokens = [x for toks in by_book.values() for x in toks]
        book_means = [statistics.fmean(by_book[doc_id]) for doc_id in by_book]
        book_mean_nll = round(statistics.fmean(book_means), 6) if book_means else None
        token_mean_nll = round(statistics.fmean(all_tokens), 6) if all_tokens else None
        by_arm[arm.arm_id] = {
            "arm_id": arm.arm_id,
            "kind": arm.kind,
            "n_books": len(by_book),
            "n_tokens": len(all_tokens),
            "book_mean_nll": book_mean_nll,
            "token_mean_nll": token_mean_nll,
            "ppl_book_mean": _safe_exp(book_mean_nll),
            "ppl_token_mean": _safe_exp(token_mean_nll),
            "per_book": per_book,
        }

    pairwise: dict[str, dict[str, Any]] = {}
    for arm in arms:
        if arm.kind == "dense":
            continue
        cand_by_book = _book_nlls(nll_records_by_arm.get(arm.arm_id, []))
        stats = compute_book_level_paired_delta_stats(
            cand_by_book,
            dense_by_book,
            n_bootstrap=int(n_bootstrap),
            bootstrap_seed=int(bootstrap_seed),
            pure=pure_stats,
        )
        mismatches: list[str] = []
        for doc_id in sorted(set(record_index.get(arm.arm_id, {})) & set(record_index.get(dense_arm.arm_id, {}))):
            c_rec = record_index[arm.arm_id][doc_id]
            d_rec = record_index[dense_arm.arm_id][doc_id]
            for key in ("prompt_token_ids_sha256", "continuation_token_ids_sha256"):
                c_val = c_rec.get(key)
                d_val = d_rec.get(key)
                if c_val is not None and d_val is not None and c_val != d_val:
                    mismatches.append(f"{doc_id}:{key}")
        cand_tok = by_arm[arm.arm_id]["token_mean_nll"]
        dense_tok = by_arm[dense_arm.arm_id]["token_mean_nll"]
        token_weighted_delta = (
            round(cand_tok - dense_tok, 6)
            if cand_tok is not None and dense_tok is not None
            else None
        )
        pairwise[arm.arm_id] = {
            "reference_arm_id": dense_arm.arm_id,
            "book_level_paired_delta": stats,
            "token_weighted_delta_nll": token_weighted_delta,
            "paired_inputs_identical": len(mismatches) == 0,
            "paired_input_sha_mismatch": mismatches,
        }

    return {
        "reference_arm_id": dense_arm.arm_id,
        "bootstrap_resamples": int(n_bootstrap),
        "bootstrap_seed": int(bootstrap_seed),
        "ci_policy": "book_level_paired_t_and_cluster_bootstrap_exploratory_diagnostic_only",
        "by_arm": by_arm,
        "pairwise_vs_reference": pairwise,
    }


def _record_exact_match(rec: Mapping[str, Any]) -> bool:
    if "exact_match" in rec:
        return bool(rec["exact_match"])
    score = rec.get("score")
    if isinstance(score, Mapping) and "exact_match" in score:
        return bool(score["exact_match"])
    return bool(rec.get("correct"))


def _compact_retrieval_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    score = rec.get("score") if isinstance(rec.get("score"), Mapping) else {}
    return {
        "trial_id": rec.get("trial_id") or rec.get("sample_id"),
        "depth": rec.get("depth"),
        "seed": rec.get("seed"),
        "exact_match": _record_exact_match(rec),
        "expected_hits": score.get("expected_hits"),
        "generated_text": rec.get("generated_text"),
    }


def _summarize_retrieval_arm(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_trial: dict[str, Mapping[str, Any]] = {}
    for rec in records:
        tid = str(rec.get("trial_id") or rec.get("sample_id") or "")
        if tid:
            by_trial[tid] = rec
    n_trials = len(by_trial)
    correct = sum(1 for rec in by_trial.values() if _record_exact_match(rec))
    em_rate = round(correct / n_trials, 6) if n_trials else None
    per_depth: dict[str, dict[str, Any]] = {}
    per_seed: dict[str, dict[str, Any]] = {}
    for tid in sorted(by_trial):
        rec = by_trial[tid]
        hit = 1 if _record_exact_match(rec) else 0
        depth = rec.get("depth")
        if depth is not None:
            dkey = f"{float(depth):.2f}"
            entry = per_depth.setdefault(dkey, {"n": 0, "correct": 0})
            entry["n"] += 1
            entry["correct"] += hit
        seed = rec.get("seed")
        if seed is not None:
            skey = str(seed)
            entry = per_seed.setdefault(skey, {"n": 0, "correct": 0})
            entry["n"] += 1
            entry["correct"] += hit
    for entry in list(per_depth.values()) + list(per_seed.values()):
        entry["em_rate"] = round(entry["correct"] / entry["n"], 6) if entry["n"] else None
    return {
        "n_trials": n_trials,
        "correct": correct,
        "em_rate": em_rate,
        "em_pct": round(em_rate * 100.0, 4) if em_rate is not None else None,
        "per_depth": {k: per_depth[k] for k in sorted(per_depth)},
        "per_seed": {k: per_seed[k] for k in sorted(per_seed)},
        "per_trial": [_compact_retrieval_record(by_trial[t]) for t in sorted(by_trial)],
    }


def aggregate_retrieval(
    retrieval_records_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    arms: Sequence[ArmSpec],
    *,
    planned_trial_ids: Sequence[str] | None = None,
    threshold_pp: float = 2.0,
) -> dict[str, Any]:
    """Aggregate Needle/Passkey EM, per-depth/seed rates, identifiability, and drops."""
    dense_arm = next((a for a in arms if a.kind == "dense"), None)
    if dense_arm is None:
        raise ValueError("arms must include a dense reference arm")
    planned_ids = [str(x) for x in (planned_trial_ids or [])]
    planned_set = set(planned_ids)

    by_arm: dict[str, dict[str, Any]] = {}
    per_arm_trial: dict[str, dict[str, Mapping[str, Any]]] = {}
    for arm in arms:
        recs = list(retrieval_records_by_arm.get(arm.arm_id, []))
        summary = _summarize_retrieval_arm(recs)
        trial_map: dict[str, Mapping[str, Any]] = {}
        for rec in recs:
            tid = str(rec.get("trial_id") or rec.get("sample_id") or "")
            if tid:
                trial_map[tid] = rec
        per_arm_trial[arm.arm_id] = trial_map
        if planned_set:
            complete = planned_set.issubset(set(trial_map.keys()))
        else:
            complete = len(recs) == 0
        summary["planned_trials"] = len(planned_set)
        summary["complete"] = bool(complete)
        if planned_set:
            summary["missing_trial_ids"] = sorted(planned_set - set(trial_map.keys()))
        else:
            summary["missing_trial_ids"] = []
        by_arm[arm.arm_id] = summary

    dense_map = per_arm_trial[dense_arm.arm_id]
    dense_n = len(dense_map)
    dense_correct_ids = {tid for tid, rec in dense_map.items() if _record_exact_match(rec)}
    dense_correct = len(dense_correct_ids)
    dense_solvable_rate = round(dense_correct / dense_n, 6) if dense_n else None
    dense_identifiability = {
        "n_trials": dense_n,
        "correct": dense_correct,
        "em_rate": dense_solvable_rate,
        "em_pct": round(dense_solvable_rate * 100.0, 4) if dense_solvable_rate is not None else None,
        "dense_solvable_rate": dense_solvable_rate,
        "dense_solvable_trials": dense_correct,
    }

    pairwise: dict[str, dict[str, Any]] = {}
    for arm in arms:
        if arm.kind == "dense":
            continue
        arm_map = per_arm_trial[arm.arm_id]
        overlap = sorted(set(arm_map.keys()) & set(dense_map.keys()))
        n_overlap = len(overlap)
        dense_correct_overlap = [tid for tid in overlap if tid in dense_correct_ids]
        hhsa_correct_overlap = [tid for tid in overlap if _record_exact_match(arm_map[tid])]
        paired_dense_rate = len(dense_correct_overlap) / n_overlap if n_overlap else None
        paired_hhsa_rate = len(hhsa_correct_overlap) / n_overlap if n_overlap else None
        paired_overlap_drop_pp = (
            round((paired_dense_rate - paired_hhsa_rate) * 100.0, 4)
            if paired_dense_rate is not None and paired_hhsa_rate is not None
            else None
        )
        identifiable_trials = len(dense_correct_overlap)
        identifiable_hhsa_correct = sum(1 for tid in dense_correct_overlap if _record_exact_match(arm_map[tid]))
        identifiable_drop_pp = (
            round((1.0 - (identifiable_hhsa_correct / identifiable_trials)) * 100.0, 4)
            if identifiable_trials > 0
            else None
        )
        dense_em = by_arm[dense_arm.arm_id]["em_rate"]
        arm_em = by_arm[arm.arm_id]["em_rate"]
        overall_em_drop_pp = (
            round((dense_em - arm_em) * 100.0, 4)
            if dense_em is not None and arm_em is not None
            else None
        )
        pairwise[arm.arm_id] = {
            "reference_arm_id": dense_arm.arm_id,
            "paired_overlap_trials": n_overlap,
            "paired_overlap_dense_correct": len(dense_correct_overlap),
            "paired_overlap_hhsa_correct": len(hhsa_correct_overlap),
            "overall_em_drop_pp": overall_em_drop_pp,
            "paired_overlap_drop_pp": paired_overlap_drop_pp,
            "identifiable_trials": identifiable_trials,
            "identifiable_hhsa_correct": identifiable_hhsa_correct,
            "identifiable_drop_pp": identifiable_drop_pp,
            "dense_solvable_rate": dense_solvable_rate,
            "threshold_pp": float(threshold_pp),
        }

    return {
        "reference_arm_id": dense_arm.arm_id,
        "task_origin": RETRIEVAL_TASK_ORIGIN,
        "official_ruler_benchmark": False,
        "threshold_pp": float(threshold_pp),
        "n_trials_planned": len(planned_set),
        "dense_identifiability": dense_identifiability,
        "by_arm": by_arm,
        "pairwise_vs_reference": pairwise,
    }


def evaluate_gate_for_length(
    *,
    length: int,
    arms: Sequence[ArmSpec],
    nll_agg: Mapping[str, Any],
    ret_agg: Mapping[str, Any],
    planned_book_ids: Sequence[str],
    planned_trial_ids: Sequence[str],
    thresholds: Mapping[str, Any] = PRE_REGISTERED_CRITERIA,
) -> dict[str, Any]:
    """Apply pre-registered Gate 8B criteria to one length; record every sub-check and reason."""
    dense_arm = next((a for a in arms if a.kind == "dense"), None)
    if dense_arm is None:
        raise ValueError("arms must include a dense reference arm")
    max_dnll = float(thresholds["max_paired_delta_nll_nats_per_token"])
    max_ci = float(thresholds.get("max_paired_bootstrap_ci95_upper_nats_per_token", max_dnll))
    max_drop_pp = float(thresholds["max_retrieval_absolute_drop_pp"])
    planned_books_set = {str(x) for x in planned_book_ids}
    planned_trials_set = {str(x) for x in planned_trial_ids}
    eps = 1e-9

    arm_gate_results: dict[str, dict[str, Any]] = {}
    hhsa_arms = [a for a in arms if a.kind == "hhsa"]
    for arm in hhsa_arms:
        nll_arm = nll_agg["by_arm"].get(arm.arm_id, {})
        nll_dense = nll_agg["by_arm"].get(dense_arm.arm_id, {})
        pair_nll = nll_agg["pairwise_vs_reference"].get(arm.arm_id, {})
        stats = pair_nll.get("book_level_paired_delta", {})
        dnll_mean = stats.get("mean_delta")
        ci95 = stats.get("book_cluster_bootstrap_ci95")
        nll_complete = (
            bool(planned_books_set)
            and set((nll_arm.get("per_book") or {}).keys()) == planned_books_set
            and set((nll_dense.get("per_book") or {}).keys()) == planned_books_set
            and bool(pair_nll.get("paired_inputs_identical", True))
        )
        nll_mean_ok = dnll_mean is not None and float(dnll_mean) <= max_dnll + eps
        nll_ci_ok = (
            ci95 is not None
            and isinstance(ci95, (list, tuple))
            and len(ci95) == 2
            and ci95[1] is not None
            and float(ci95[1]) <= max_ci + eps
        )
        inputs_identical = bool(pair_nll.get("paired_inputs_identical", True))

        ret_arm = ret_agg["by_arm"].get(arm.arm_id, {})
        ret_dense = ret_agg["by_arm"].get(dense_arm.arm_id, {})
        pair_ret = ret_agg["pairwise_vs_reference"].get(arm.arm_id, {})
        planned_n = len(planned_trials_set)
        ret_arm_ids = {str(t.get("trial_id")) for t in (ret_arm.get("per_trial") or [])}
        ret_dense_ids = {str(t.get("trial_id")) for t in (ret_dense.get("per_trial") or [])}
        ret_complete = (planned_n == 0) or (
            ret_arm_ids == planned_trials_set and ret_dense_ids == planned_trials_set
        )
        retrieval_evaluated = planned_n > 0 and ret_complete
        overlap_drop_pp = pair_ret.get("paired_overlap_drop_pp")
        ident_drop_pp = pair_ret.get("identifiable_drop_pp")
        identifiable_trials = int(pair_ret.get("identifiable_trials") or 0)
        ret_overall_ok = overlap_drop_pp is not None and float(overlap_drop_pp) <= max_drop_pp + eps
        ret_ident_ok = ident_drop_pp is not None and float(ident_drop_pp) <= max_drop_pp + eps
        dense_identifiable = identifiable_trials > 0

        checks = {
            "paired_nll_complete": bool(nll_complete),
            "paired_inputs_identical": bool(inputs_identical),
            "dnll_mean_le_threshold": bool(nll_mean_ok),
            "dnll_bootstrap_ci95_upper_le_threshold": bool(nll_ci_ok),
            "retrieval_evaluated": bool(retrieval_evaluated),
            "dense_task_identifiable": bool(dense_identifiable),
            "retrieval_overall_drop_pp_le_threshold": bool(ret_overall_ok),
            "retrieval_identifiable_drop_pp_le_threshold": bool(ret_ident_ok),
        }
        reasons: list[str] = []
        if not nll_complete:
            reasons.append("paired NLL data incomplete or paired prompt/continuation hashes mismatch")
        if not inputs_identical:
            reasons.append("paired prompt/continuation token-id SHA mismatch between Dense and HHSA")
        if not nll_mean_ok:
            reasons.append(f"paired delta NLL mean {dnll_mean} > threshold {max_dnll}")
        if not nll_ci_ok:
            reasons.append(f"bootstrap 95% CI upper {None if ci95 is None else ci95[1]} > threshold {max_ci}")
        if not retrieval_evaluated:
            reasons.append("retrieval trials not evaluated or incomplete")
        if not dense_identifiable:
            reasons.append("no Dense-solvable retrieval trial (task not identifiable)")
        if not ret_overall_ok:
            reasons.append(f"paired retrieval drop {overlap_drop_pp} pp > threshold {max_drop_pp} pp")
        if not ret_ident_ok:
            reasons.append(f"identifiable retrieval drop {ident_drop_pp} pp > threshold {max_drop_pp} pp")
        passed = all(checks.values())
        arm_gate_results[arm.arm_id] = {
            "arm_id": arm.arm_id,
            "k_tokens": arm.k_tokens,
            "c_tokens": arm.c_tokens,
            "paired_nll": {
                "mean_delta_nll": dnll_mean,
                "bootstrap_ci95": ci95,
                "book_paired_t_ci95": stats.get("book_paired_t_ci95"),
                "n_books": stats.get("n_books"),
                "n_tokens": stats.get("total_tokens"),
                "median_book_delta": stats.get("median_book_delta"),
                "std_across_books": stats.get("std_across_books"),
                "threshold_mean_nll": max_dnll,
                "threshold_ci95_upper": max_ci,
                "per_book_delta": stats.get("per_book_delta"),
                "paired_inputs_identical": inputs_identical,
                "complete": bool(nll_complete),
            },
            "retrieval": {
                "overall_em_drop_pp": pair_ret.get("overall_em_drop_pp"),
                "paired_overlap_drop_pp": overlap_drop_pp,
                "identifiable_drop_pp": ident_drop_pp,
                "identifiable_trials": identifiable_trials,
                "dense_solvable_rate": pair_ret.get("dense_solvable_rate"),
                "hhsa_em_rate": ret_arm.get("em_rate"),
                "dense_em_rate": ret_dense.get("em_rate"),
                "threshold_drop_pp": max_drop_pp,
                "complete": bool(ret_complete),
            },
            "checks": checks,
            "passed": bool(passed),
            "complete": bool(nll_complete and ret_complete),
            "reasons": reasons,
        }

    passing_arms = [a.arm_id for a in hhsa_arms if arm_gate_results[a.arm_id]["passed"]]
    selected_arm_id = next((a.arm_id for a in hhsa_arms if arm_gate_results[a.arm_id]["passed"]), None)
    primary_arm_id = hhsa_arms[0].arm_id if hhsa_arms else None
    length_complete = bool(hhsa_arms) and all(
        arm_gate_results[a.arm_id]["complete"] for a in hhsa_arms
    )
    passed_length = bool(length_complete and len(passing_arms) > 0)
    return {
        "gate_id": gate_id_for_length(length),
        "length": int(length),
        "passed": passed_length,
        "length_complete": bool(length_complete),
        "passing_arms": passing_arms,
        "selected_arm_id": selected_arm_id,
        "primary_arm_id": primary_arm_id,
        "primary_arm_passed": bool(primary_arm_id is not None and arm_gate_results[primary_arm_id]["passed"]),
        "any_arm_passed": bool(len(passing_arms) > 0),
        "thresholds": {
            "max_paired_delta_nll_nats_per_token": max_dnll,
            "max_paired_bootstrap_ci95_upper_nats_per_token": max_ci,
            "max_retrieval_absolute_drop_pp": max_drop_pp,
        },
        "arm_gate_results": arm_gate_results,
        "reasons": (
            []
            if passed_length
            else (
                ["length data incomplete (NLL/retrieval)"]
                if not length_complete
                else [
                    f"{arm_id}: " + "; ".join(arm_gate_results[arm_id]["reasons"])
                    for arm_id in [a.arm_id for a in hhsa_arms]
                    if not arm_gate_results[arm_id]["passed"]
                ]
            )
        ),
    }


# ---------------------------------------------------------------------------
# Pure-Python needle prompt and document selection helpers
# ---------------------------------------------------------------------------


def sha256_token_ids(token_ids: Sequence[int]) -> str:
    payload = ",".join(str(int(x)) for x in token_ids).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenize_dev_documents(tokenizer: Any, docs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Tokenize PG-19 dev docs once for both NLL books and retrieval filler (non-repeating)."""
    out: list[dict[str, Any]] = []
    for doc in docs:
        text = str(doc.get("text") or "")
        if not text:
            continue
        tokens = [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
        tokens_with_nl = [int(x) for x in tokenizer.encode(text + "\n", add_special_tokens=False)]
        out.append(
            {
                "doc_id": str(doc.get("doc_id", f"doc_{len(out)}")),
                "title": str(doc.get("title", "")),
                "tokens": tokens,
                "tokens_with_nl": tokens_with_nl,
                "token_count": len(tokens),
            }
        )
    return out


def select_eligible_books(
    tokenized_docs: Sequence[Mapping[str, Any]],
    *,
    seq_len: int,
    nll_eval_tokens: int,
    n_books: int,
) -> list[dict[str, Any]]:
    """Select n_books coherent non-repeating books with >= seq_len + nll_eval_tokens tokens."""
    needed = int(seq_len) + int(nll_eval_tokens)
    eligible = [dict(d) for d in tokenized_docs if len(d.get("tokens", [])) >= needed]
    if len(eligible) < int(n_books):
        raise RuntimeError(
            f"Only {len(eligible)} PG-19 dev books have >= {needed} tokens at L={seq_len} "
            f"(requested --n-books {n_books}). Repeating short texts is prohibited; "
            "lower --n-books or use a corpus with longer books."
        )
    selected = eligible[: int(n_books)]
    for book in selected:
        book["prompt_tokens"] = int(seq_len)
        book["continuation_tokens"] = int(nll_eval_tokens)
    return selected


def build_filler_tokens_for_needle(
    filler_docs: Sequence[Sequence[int]],
    *,
    budget_tokens: int,
    rng: random.Random,
) -> list[int]:
    """Assemble strictly non-repeating real-corpus filler tokens of exact length budget_tokens."""
    if not filler_docs:
        raise ValueError("No filler documents available for needle haystack")
    order = list(range(len(filler_docs)))
    rng.shuffle(order)
    toks: list[int] = []
    for idx in order:
        if len(toks) >= budget_tokens:
            break
        toks.extend(int(x) for x in filler_docs[idx])
    if len(toks) < budget_tokens:
        raise RuntimeError(
            f"Filler corpus lacks sufficient non-repeating tokens: got {len(toks)} < {budget_tokens}. "
            "Repeating short texts is strictly prohibited."
        )
    return toks[:budget_tokens]


def build_needle_passkey_sample(
    tokenizer: Any,
    filler_docs: Sequence[Sequence[int]],
    *,
    seq_len: int,
    depth: float,
    seed: int,
    sample_idx: int = 0,
    split: str = SPLIT,
) -> NeedleSample:
    """Build a custom RULER-style single-needle passkey prompt of exact length seq_len.

    Mirrors s2_long_quality_eval.build_depth_sensitivity_sample semantics without
    importing torch: one passkey snippet is inserted at the requested depth into
    non-repeating PG-19 dev filler, followed by a short question.
    """
    depth_f = float(depth)
    if not (0.0 <= depth_f <= 1.0):
        raise ValueError(f"depth must be in [0, 1], got {depth}")
    seq_len_i = int(seq_len)
    if seq_len_i <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    rng = random.Random(int(seed))
    key_id = f"POS-{rng.randint(100, 999)}"
    magic = str(rng.randint(100000, 999999))
    snippet = f"\nThe special magic number for key {key_id} is {magic}.\n"
    question = (
        f"\nQuestion: What is the special magic number for key {key_id}?\n"
        f"Answer: The special magic number for key {key_id} is "
    )
    q_ids = [int(x) for x in tokenizer.encode(question, add_special_tokens=False)]
    s_ids = [int(x) for x in tokenizer.encode(snippet, add_special_tokens=False)]
    budget = seq_len_i - len(q_ids) - len(s_ids)
    if budget < 64:
        raise ValueError(f"seq_len={seq_len_i} too small for needle passkey sample (filler budget={budget})")
    filler = build_filler_tokens_for_needle(filler_docs, budget_tokens=budget, rng=rng)
    target = max(0, min(budget, int(round(depth_f * budget))))
    prompt_ids = filler[:target] + s_ids + filler[target:] + q_ids
    if len(prompt_ids) != seq_len_i:
        raise RuntimeError(
            f"Needle prompt length mismatch: built {len(prompt_ids)} tokens, expected {seq_len_i}"
        )
    evidence_spans = [(target, target + len(s_ids))]
    sample_id = (
        f"{split}_needle_passkey_L{seq_len_i}_d{int(round(depth_f * 100)):02d}_{int(sample_idx):03d}"
    )
    return NeedleSample(
        sample_id=sample_id,
        task="needle_passkey_depth",
        seq_len=len(prompt_ids),
        split=split,
        seed=int(seed),
        depth=round(depth_f, 4),
        prompt_ids=prompt_ids,
        expected_values=[magic],
        evidence_spans=evidence_spans,
        metadata={
            "key_id": key_id,
            "depth": round(depth_f, 2),
            "sample_idx": int(sample_idx),
            "task_origin": RETRIEVAL_TASK_ORIGIN,
            "single_needle": True,
            "repetition_used": False,
            "filler_source": "pg19_dev_single_split_non_repeating",
        },
    )


def build_retrieval_trial_specs(
    *,
    seq_len: int,
    n_trials: int,
    depths: Sequence[float] = DEFAULT_DEPTHS,
) -> list[dict[str, Any]]:
    """Deterministic trial schedule spanning all depths round-robin with distinct seeds."""
    if int(n_trials) < 0:
        raise ValueError(f"n_trials must be >= 0, got {n_trials}")
    depth_list = [float(d) for d in depths]
    if int(n_trials) > 0 and not depth_list:
        raise ValueError("depths must be non-empty when n_trials > 0")
    base_seed = 10_000 + int(seq_len) * 17
    specs: list[dict[str, Any]] = []
    for i in range(int(n_trials)):
        d_idx = i % len(depth_list)
        rep = i // len(depth_list)
        depth = depth_list[d_idx]
        seed = base_seed + 300 + d_idx * 31 + rep
        sample_idx = d_idx * 10 + rep
        trial_id = (
            f"L{int(seq_len)}_needle_trial{i:03d}_d{int(round(depth * 100)):02d}_s{seed}"
        )
        specs.append(
            {
                "trial_index": i,
                "trial_id": trial_id,
                "depth": depth,
                "seed": seed,
                "sample_idx": sample_idx,
                "depth_index": d_idx,
                "rep_index": rep,
            }
        )
    return specs


# ---------------------------------------------------------------------------
# JSON summary / schema validation / manifest helpers
# ---------------------------------------------------------------------------


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(payload), indent=2, ensure_ascii=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def canonical_fingerprint(fingerprint_config: Mapping[str, Any]) -> str:
    blob = json.dumps(_json_safe(fingerprint_config), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def make_run_manifest(
    *,
    fingerprint: str,
    fingerprint_config: Mapping[str, Any],
    config: Mapping[str, Any],
    checkpoint_info: Mapping[str, Any],
    model_info: Mapping[str, Any],
    git_info: Mapping[str, Any],
    environment_info: Mapping[str, Any],
    created_utc: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "purpose": PURPOSE,
        "created_utc": created_utc or utc_now_iso(),
        "fingerprint": fingerprint,
        "fingerprint_config": _json_safe(fingerprint_config),
        "config": _json_safe(config),
        "checkpoint": _json_safe(checkpoint_info),
        "model": _json_safe(model_info),
        "git": _json_safe(git_info),
        "environment": _json_safe(environment_info),
    }


SUMMARY_REQUIRED_KEYS = (
    "schema_version",
    "purpose",
    "dev_only",
    "sealed_test_untouched",
    "official_ruler_benchmark",
    "retrieval_task_origin",
    "paired_nll_corpus_policy",
    "formal_gate_passed",
    "gate_outcome",
    "gate_ids_by_length",
    "pre_registered_criteria",
    "fingerprint",
    "config",
    "checkpoint",
    "model",
    "arms",
    "git",
    "completion",
    "gates_by_length",
    "results_by_length",
    "gate_basis",
    "status",
)

GATE_REQUIRED_KEYS = (
    "gate_id",
    "length",
    "passed",
    "length_complete",
    "passing_arms",
    "selected_arm_id",
    "primary_arm_id",
    "primary_arm_passed",
    "any_arm_passed",
    "thresholds",
    "arm_gate_results",
    "reasons",
)

ARM_GATE_REQUIRED_KEYS = (
    "arm_id",
    "paired_nll",
    "retrieval",
    "checks",
    "passed",
    "complete",
    "reasons",
)

LENGTH_RESULT_REQUIRED_KEYS = (
    "seq_len",
    "paired_nll",
    "retrieval",
    "speed",
    "completed_counts",
    "complete",
)


def validate_summary_schema(summary: Mapping[str, Any]) -> bool:
    """Validate required summary/Gate schema keys and types for tests and artifacts."""
    if not isinstance(summary, Mapping):
        raise ValueError("summary must be a mapping")
    missing = [k for k in SUMMARY_REQUIRED_KEYS if k not in summary]
    if missing:
        raise ValueError(f"summary missing required keys: {missing}")
    if summary["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"unexpected schema_version: {summary['schema_version']!r}")
    if summary["dev_only"] is not True:
        raise ValueError("dev_only must be True")
    if summary["sealed_test_untouched"] is not True:
        raise ValueError("sealed_test_untouched must be True")
    if summary["official_ruler_benchmark"] is not False:
        raise ValueError("official_ruler_benchmark must be False")
    if not isinstance(summary["formal_gate_passed"], bool):
        raise ValueError("formal_gate_passed must be bool")
    if str(summary.get("eval_tier", "formal")) != "formal" and summary["formal_gate_passed"]:
        raise ValueError("Non-formal (screening/smoke) run cannot emit formal_gate_passed=True")
    if summary["gate_outcome"] not in ("passed", "failed", "incomplete", "non_formal_passed", "incomplete_planned_work", "quality_only_skip_speed"):
        raise ValueError(f"invalid gate_outcome: {summary['gate_outcome']!r}")
    if not isinstance(summary["arms"], list) or not summary["arms"]:
        raise ValueError("arms must be a non-empty list")
    checkpoint = summary["checkpoint"]
    if not isinstance(checkpoint, Mapping) or not all(k in checkpoint for k in ("path", "sha256", "block_size")):
        raise ValueError("checkpoint must contain path, sha256, block_size")
    model = summary["model"]
    if not isinstance(model, Mapping) or not all(k in model for k in ("repo", "revision", "model_sha")):
        raise ValueError("model must contain repo, revision, model_sha")
    criteria = summary["pre_registered_criteria"]
    for threshold_key in (
        "max_paired_delta_nll_nats_per_token",
        "max_paired_bootstrap_ci95_upper_nats_per_token",
        "max_retrieval_absolute_drop_pp",
    ):
        if threshold_key not in criteria:
            raise ValueError(f"pre_registered_criteria missing {threshold_key}")

    gates = summary["gates_by_length"]
    results = summary["results_by_length"]
    if not isinstance(gates, Mapping) or not isinstance(results, Mapping):
        raise ValueError("gates_by_length and results_by_length must be mappings")
    if set(gates.keys()) != set(results.keys()):
        raise ValueError("gates_by_length and results_by_length keys must match")
    for lkey, gate in gates.items():
        if not isinstance(gate, Mapping):
            raise ValueError(f"gate entry {lkey} must be a mapping")
        missing_gate = [k for k in GATE_REQUIRED_KEYS if k not in gate]
        if missing_gate:
            raise ValueError(f"gate {lkey} missing keys: {missing_gate}")
        if not isinstance(gate["arm_gate_results"], Mapping):
            raise ValueError(f"arm_gate_results for {lkey} must be a mapping")
        for arm_id, arm_gate in gate["arm_gate_results"].items():
            missing_arm = [k for k in ARM_GATE_REQUIRED_KEYS if k not in arm_gate]
            if missing_arm:
                raise ValueError(f"arm gate {lkey}/{arm_id} missing keys: {missing_arm}")
            if not isinstance(arm_gate["checks"], Mapping) or not arm_gate["checks"]:
                raise ValueError(f"checks for {lkey}/{arm_id} must be a non-empty mapping")
            if not all(isinstance(v, bool) for v in arm_gate["checks"].values()):
                raise ValueError(f"checks for {lkey}/{arm_id} must be bool values")
            if not isinstance(arm_gate["passed"], bool):
                raise ValueError(f"passed for {lkey}/{arm_id} must be bool")
            if not isinstance(arm_gate["reasons"], list):
                raise ValueError(f"reasons for {lkey}/{arm_id} must be a list")
    for lkey, res in results.items():
        if not isinstance(res, Mapping):
            raise ValueError(f"result entry {lkey} must be a mapping")
        missing_res = [k for k in LENGTH_RESULT_REQUIRED_KEYS if k not in res]
        if missing_res:
            raise ValueError(f"result {lkey} missing keys: {missing_res}")
        for section in ("paired_nll", "retrieval", "speed"):
            if not isinstance(res[section], Mapping):
                raise ValueError(f"result {lkey}/{section} must be a mapping")
        for section in ("paired_nll", "retrieval"):
            if "by_arm" not in res[section] or "pairwise_vs_reference" not in res[section]:
                raise ValueError(f"result {lkey}/{section} missing by_arm/pairwise_vs_reference")
    return True


def build_summary_payload(
    *,
    manifest: Mapping[str, Any],
    arms: Sequence[ArmSpec],
    lengths: Sequence[int],
    nll_records_by_arm_length: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]] | None = None,
    retrieval_records_by_arm_length: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]] | None = None,
    speed_records_by_arm_length: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    planned_book_ids_by_length: Mapping[Any, Sequence[str]] | None = None,
    retrieval_trial_ids_by_length: Mapping[Any, Sequence[str]] | None = None,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    elapsed_wall_s: float = 0.0,
    skip_speed: bool = False,
    pure_stats: bool = False,
    now_utc: str | None = None,
) -> dict[str, Any]:
    """Assemble per-length results, Gate decisions, and rationale from stored records."""
    planned_books_by_length = dict(planned_book_ids_by_length or {})
    planned_trials_by_length = dict(retrieval_trial_ids_by_length or {})
    thresholds = dict(PRE_REGISTERED_CRITERIA)
    results_by_length: dict[str, Any] = {}
    gates_by_length: dict[str, Any] = {}
    missing: list[dict[str, Any]] = []
    length_keys: list[str] = []

    for length_raw in lengths:
        length = int(length_raw)
        lkey = str(length)
        length_keys.append(lkey)
        nll_by_arm = {
            arm.arm_id: _records_for(nll_records_by_arm_length, arm.arm_id, lkey) for arm in arms
        }
        ret_by_arm = {
            arm.arm_id: _records_for(retrieval_records_by_arm_length, arm.arm_id, lkey) for arm in arms
        }
        speed_by_arm: dict[str, Any] = {}
        for arm in arms:
            speed_rec = _speed_for(speed_records_by_arm_length, arm.arm_id, lkey)
            if speed_rec is not None:
                speed_by_arm[arm.arm_id] = speed_rec
        planned_books = [
            str(x)
            for x in (
                planned_books_by_length.get(length)
                if length in planned_books_by_length
                else planned_books_by_length.get(lkey, [])
            )
        ]
        planned_trials = [
            str(x)
            for x in (
                planned_trials_by_length.get(length)
                if length in planned_trials_by_length
                else planned_trials_by_length.get(lkey, [])
            )
        ]
        for arm in arms:
            nll_docs = {
                str(r.get("doc_id") or r.get("sample_id"))
                for r in nll_by_arm[arm.arm_id]
            }
            ret_tids = {
                str(r.get("trial_id") or r.get("sample_id"))
                for r in ret_by_arm[arm.arm_id]
            }
            for doc_id in planned_books:
                if doc_id not in nll_docs:
                    missing.append(
                        {
                            "kind": "paired_nll",
                            "length": length,
                            "arm_id": arm.arm_id,
                            "item_id": doc_id,
                        }
                    )
            for tid in planned_trials:
                if tid not in ret_tids:
                    missing.append(
                        {
                            "kind": "retrieval",
                            "length": length,
                            "arm_id": arm.arm_id,
                            "item_id": tid,
                        }
                    )
            if not skip_speed and arm.arm_id not in speed_by_arm:
                missing.append(
                    {
                        "kind": "speed",
                        "length": length,
                        "arm_id": arm.arm_id,
                        "item_id": "speed",
                    }
                )

        nll_agg = aggregate_paired_nll(
            nll_by_arm,
            arms,
            n_bootstrap=int(bootstrap_resamples),
            bootstrap_seed=int(bootstrap_seed),
            pure_stats=pure_stats,
        )
        ret_agg = aggregate_retrieval(
            ret_by_arm,
            arms,
            planned_trial_ids=planned_trials,
            threshold_pp=float(thresholds["max_retrieval_absolute_drop_pp"]),
        )
        gate = evaluate_gate_for_length(
            length=length,
            arms=arms,
            nll_agg=nll_agg,
            ret_agg=ret_agg,
            planned_book_ids=planned_books,
            planned_trial_ids=planned_trials,
            thresholds=thresholds,
        )
        speed_complete = True if skip_speed else all(a.arm_id in speed_by_arm for a in arms)
        speed_section = {
            "skipped": bool(skip_speed),
            "complete": bool(speed_complete),
            "measurement_modes": {
                arm_id: rec.get("measurement_mode") for arm_id, rec in speed_by_arm.items()
            },
            "by_arm": speed_by_arm,
        }
        completed_counts = {
            "n_books_planned": len(planned_books),
            "retrieval_trials_planned": len(planned_trials),
            "by_arm": {
                arm.arm_id: {
                    "paired_nll_completed": len(
                        {str(r.get("doc_id") or r.get("sample_id")) for r in nll_by_arm[arm.arm_id]}
                    ),
                    "retrieval_completed": len(
                        {str(r.get("trial_id") or r.get("sample_id")) for r in ret_by_arm[arm.arm_id]}
                    ),
                    "speed_completed": arm.arm_id in speed_by_arm,
                }
                for arm in arms
            },
        }
        results_by_length[lkey] = {
            "seq_len": length,
            "paired_nll": nll_agg,
            "retrieval": ret_agg,
            "speed": speed_section,
            "completed_counts": completed_counts,
            "complete": bool(gate["length_complete"] and speed_complete),
        }
        gates_by_length[lkey] = gate

    eval_tier = str((manifest.get("config") or {}).get("eval_tier", "formal")).strip().lower()
    planned_work_complete = len(missing) == 0
    all_gate_data_complete = bool(length_keys) and all(
        gates_by_length[k]["length_complete"] for k in length_keys
    )
    criteria_passed = bool(length_keys) and all(gates_by_length[k]["passed"] for k in length_keys)
    quality_only_gate_passed = bool(criteria_passed and all_gate_data_complete)
    # Formal pass requires formal tier + ALL planned work (incl. speed) complete + quality criteria passed!
    formal_gate_passed = bool(criteria_passed and eval_tier == "formal" and planned_work_complete and not skip_speed)
    if formal_gate_passed:
        gate_outcome = "passed"
    elif criteria_passed and eval_tier == "formal" and skip_speed:
        gate_outcome = "quality_only_skip_speed"
    elif criteria_passed and eval_tier == "formal" and not planned_work_complete:
        gate_outcome = "incomplete_planned_work"
    elif criteria_passed and eval_tier != "formal":
        gate_outcome = "non_formal_passed"
    elif all_gate_data_complete:
        gate_outcome = "failed"
    else:
        gate_outcome = "incomplete"
    status = "ok" if planned_work_complete else "incomplete_wall_budget"

    gate_basis = {
        "criteria_source": thresholds["criteria_source"],
        "dev_only": True,
        "sealed_test_untouched": True,
        "official_ruler_benchmark": False,
        "by_length": {
            lkey: {
                "gate_id": gates_by_length[lkey]["gate_id"],
                "passed": gates_by_length[lkey]["passed"],
                "selected_arm_id": gates_by_length[lkey]["selected_arm_id"],
                "passing_arms": gates_by_length[lkey]["passing_arms"],
                "primary_arm_id": gates_by_length[lkey]["primary_arm_id"],
                "primary_arm_passed": gates_by_length[lkey]["primary_arm_passed"],
                "arm_gate_results": {
                    arm_id: {
                        "passed": arm_gate["passed"],
                        "checks": arm_gate["checks"],
                        "reasons": arm_gate["reasons"],
                    }
                    for arm_id, arm_gate in gates_by_length[lkey]["arm_gate_results"].items()
                },
            }
            for lkey in length_keys
        },
    }

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "purpose": PURPOSE,
        "dev_only": True,
        "sealed_test_untouched": True,
        "official_ruler_benchmark": False,
        "retrieval_task_origin": RETRIEVAL_TASK_ORIGIN,
        "paired_nll_corpus_policy": PAIRED_NLL_CORPUS_POLICY,
        "evaluation_scope": (
            "formal_dev_gate_8B_L2_L3_only_no_sealed_test"
            if eval_tier == "formal"
            else f"{eval_tier}_dev_non_formal_no_sealed_test"
        ),
        "eval_tier": eval_tier,
        "status": status,
        "formal_gate_passed": bool(formal_gate_passed),
        "tier_criteria_passed": bool(criteria_passed),
        "gate_outcome": gate_outcome,
        "gate_ids_by_length": {str(int(L)): gate_id_for_length(int(L)) for L in lengths},
        "pre_registered_criteria": thresholds,
        "fingerprint": manifest.get("fingerprint"),
        "created_utc": manifest.get("created_utc"),
        "updated_utc": now_utc or utc_now_iso(),
        "elapsed_wall_s": round(float(elapsed_wall_s), 3),
        "estimated_cost_usd": round(float(elapsed_wall_s) * A100_80GB_USD_PER_SEC, 5),
        "config": manifest.get("config"),
        "checkpoint": manifest.get("checkpoint"),
        "model": manifest.get("model"),
        "git": manifest.get("git"),
        "environment": manifest.get("environment"),
        "arms": [arm.to_dict() for arm in arms],
        "completion": {
            "lengths_requested": [int(L) for L in lengths],
            "lengths_gate_data_complete": [
                int(L) for L in lengths if gates_by_length[str(int(L))]["length_complete"]
            ],
            "planned_work_complete": bool(planned_work_complete),
            "gate_data_complete": bool(all_gate_data_complete),
            "missing": missing,
        },
        "gates_by_length": gates_by_length,
        "results_by_length": results_by_length,
        "gate_basis": gate_basis,
    }
    return _json_safe(summary)


# ---------------------------------------------------------------------------
# Incremental persistence / resume store (pure Python)
# ---------------------------------------------------------------------------


class FormalGateStore:
    """Per-sample JSONL and per-(arm,length) JSON persistence with resumable loading."""

    def __init__(self, out_dir: Path | str) -> None:
        self.out_dir = Path(out_dir)
        self.records_dir = self.out_dir / "records"
        self.speed_dir = self.out_dir / "speed"
        self.arm_results_dir = self.out_dir / "arm_results"
        self.manifest_path = self.out_dir / "run_manifest.json"
        self.summary_path = self.out_dir / "p8b_formal_gate_summary.json"
        self.malformed_lines = 0

    def prepare(self, manifest_payload: Mapping[str, Any], *, resume: bool) -> dict[str, Any]:
        existing_dirs_have_files = any(
            d.exists() and any(p.is_file() for p in d.iterdir())
            for d in (self.records_dir, self.speed_dir, self.arm_results_dir)
        )
        if self.manifest_path.exists():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if not resume:
                raise RuntimeError(
                    f"{self.out_dir} already contains run_manifest.json (fingerprint="
                    f"{existing.get('fingerprint')}). Pass --resume to continue it or choose a new --out-dir."
                )
            if existing.get("fingerprint") != manifest_payload.get("fingerprint"):
                raise ValueError(
                    "Resume config mismatch: existing run fingerprint "
                    f"{existing.get('fingerprint')} != current {manifest_payload.get('fingerprint')}. "
                    "Use a new --out-dir for a different config."
                )
            return existing
        if existing_dirs_have_files:
            raise RuntimeError(
                f"{self.out_dir} contains records without run_manifest.json; refusing to mix runs. "
                "Choose a new --out-dir."
            )
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.records_dir.mkdir(parents=True, exist_ok=True)
        self.speed_dir.mkdir(parents=True, exist_ok=True)
        self.arm_results_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.manifest_path, manifest_payload)
        return dict(manifest_payload)

    def paired_nll_path(self, arm_id: str, length: int) -> Path:
        return self.records_dir / f"paired_nll_{arm_id}_L{int(length)}.jsonl"

    def retrieval_path(self, arm_id: str, length: int) -> Path:
        return self.records_dir / f"retrieval_{arm_id}_L{int(length)}.jsonl"

    def speed_path(self, arm_id: str, length: int) -> Path:
        return self.speed_dir / f"speed_{arm_id}_L{int(length)}.json"

    def arm_result_path(self, arm_id: str, length: int) -> Path:
        return self.arm_results_dir / f"{arm_id}_L{int(length)}.json"

    def append_record(self, kind: str, arm_id: str, length: int, record: Mapping[str, Any]) -> Path:
        if kind == "paired_nll":
            path = self.paired_nll_path(arm_id, length)
        elif kind == "retrieval":
            path = self.retrieval_path(arm_id, length)
        else:
            raise ValueError(f"unsupported record kind {kind!r}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_json_safe(record), ensure_ascii=False) + "\n")
            f.flush()
        return path

    def save_speed_record(self, arm_id: str, length: int, record: Mapping[str, Any]) -> Path:
        path = self.speed_path(arm_id, length)
        write_json_atomic(path, record)
        return path

    def save_arm_result(self, arm_id: str, length: int, payload: Mapping[str, Any]) -> Path:
        path = self.arm_result_path(arm_id, length)
        write_json_atomic(path, payload)
        return path

    def write_summary(self, summary: Mapping[str, Any]) -> Path:
        write_json_atomic(self.summary_path, summary)
        return self.summary_path

    def _read_jsonl(self, path: Path, expected_fingerprint: str | None = None) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        out: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    self.malformed_lines += 1
                    continue
                if expected_fingerprint is not None and rec.get("fingerprint") not in (None, expected_fingerprint):
                    raise ValueError(
                        f"Record fingerprint mismatch in {path}: {rec.get('fingerprint')} != {expected_fingerprint}"
                    )
                out.append(rec)
        return out

    def load_all(self, *, expected_fingerprint: str | None = None) -> dict[str, Any]:
        paired: dict[str, dict[str, list[dict[str, Any]]]] = {}
        retrieval: dict[str, dict[str, list[dict[str, Any]]]] = {}
        speed: dict[str, dict[str, dict[str, Any]]] = {}
        if self.records_dir.exists():
            for path in sorted(self.records_dir.glob("paired_nll_*_L*.jsonl")):
                stem = path.name[len("paired_nll_") : -len(".jsonl")]
                arm_id, len_part = stem.rsplit("_L", 1)
                recs = self._read_jsonl(path, expected_fingerprint)
                paired.setdefault(arm_id, {})[len_part] = recs
            for path in sorted(self.records_dir.glob("retrieval_*_L*.jsonl")):
                stem = path.name[len("retrieval_") : -len(".jsonl")]
                arm_id, len_part = stem.rsplit("_L", 1)
                recs = self._read_jsonl(path, expected_fingerprint)
                retrieval.setdefault(arm_id, {})[len_part] = recs
        if self.speed_dir.exists():
            for path in sorted(self.speed_dir.glob("speed_*_L*.json")):
                stem = path.name[len("speed_") : -len(".json")]
                arm_id, len_part = stem.rsplit("_L", 1)
                rec = json.loads(path.read_text(encoding="utf-8"))
                if expected_fingerprint is not None and rec.get("fingerprint") not in (None, expected_fingerprint):
                    raise ValueError(
                        f"Speed record fingerprint mismatch in {path}: {rec.get('fingerprint')} != {expected_fingerprint}"
                    )
                speed.setdefault(arm_id, {})[len_part] = rec
        return {"paired_nll": paired, "retrieval": retrieval, "speed": speed}


def _ensure_nested_records(
    store_data: Mapping[str, Any],
    kind: str,
    arms: Sequence[ArmSpec],
    lengths: Sequence[int],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    raw = store_data.get(kind, {}) if store_data else {}
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for arm in arms:
        out[arm.arm_id] = {}
        for length in lengths:
            lkey = str(int(length))
            out[arm.arm_id][lkey] = list((raw.get(arm.arm_id) or {}).get(lkey, []))
    return out


# ---------------------------------------------------------------------------
# Runtime (torch/transformers) helpers - imported lazily so module import is pure
# ---------------------------------------------------------------------------


def _log(t0: float, msg: str) -> None:
    print(f"[P8B-FormalGate +{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)


def gather_git_info(repo_root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"commit_sha": None, "dirty": None}
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode == 0:
            info["commit_sha"] = res.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if st.returncode == 0:
            info["dirty"] = bool(st.stdout.strip())
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def gather_environment_info(device: Any) -> dict[str, Any]:
    import torch
    import transformers

    env: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": getattr(torch, "__version__", None),
        "transformers": getattr(transformers, "__version__", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "gpu_name": None,
        "gpu_count": None,
    }
    if torch.cuda.is_available() and getattr(device, "type", "cpu") == "cuda":
        env["gpu_name"] = torch.cuda.get_device_name(device)
        env["gpu_count"] = int(torch.cuda.device_count())
    return env


def extract_model_facts(model: Any) -> dict[str, Any]:
    text_cfg = model.config.get_text_config(decoder=True)
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types is None:
        raise ValueError("Model text config has no layer_types; cannot derive full_attention_layers dynamically")
    full_attn_layers = [int(i) for i, lt in enumerate(layer_types) if str(lt) == "full_attention"]
    if not full_attn_layers: raise ValueError("Model config contains no full_attention layers")
    num_q_heads = int(text_cfg.num_attention_heads); per_layer = getattr(text_cfg, "per_layer_config", None) or []
    if isinstance(per_layer, Mapping):
        full_per = [per_layer.get(i, per_layer.get(str(i))) for i in full_attn_layers if i in per_layer or str(i) in per_layer]
    elif isinstance(per_layer, Sequence):
        full_per = [per_layer[i] for i in full_attn_layers if i < len(per_layer)]
    else:
        full_per = []
    full_per = [x for x in full_per if x is not None]; full_cfg = full_per[0] if full_per else text_cfg
    head_dim = int(getattr(text_cfg, "global_head_dim", None) or getattr(full_cfg, "head_dim", None) or getattr(text_cfg, "head_dim", int(text_cfg.hidden_size) // num_q_heads))
    num_kv_heads = int(getattr(text_cfg, "num_global_key_value_heads", None) or getattr(full_cfg, "num_key_value_heads", None) or getattr(text_cfg, "num_key_value_heads", 1) or 1)
    return {
        "vocab_size": int(text_cfg.vocab_size), "num_q_heads": num_q_heads, "num_kv_heads": num_kv_heads, "head_dim": head_dim,
        "hidden_size": int(text_cfg.hidden_size), "num_hidden_layers": int(text_cfg.num_hidden_layers), "full_attention_layers": full_attn_layers,
        "follower_to_leader": {}, "follower_to_leader_native": {}, "layer_types": [str(x) for x in (layer_types or [])],
    }


def load_runtime_model_and_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from hhsa.core.indexer import IndexerBank
    from hhsa.eval.phase7_portability import HOSTS
    from hhsa.training.host_loading import load_host_backbone

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_key = str(getattr(args, "model_key", DEFAULT_MODEL_KEY) or DEFAULT_MODEL_KEY)
    if model_key not in HOSTS:
        raise ValueError(f"Unknown model_key {model_key!r}; available={sorted(HOSTS)}")
    host = HOSTS[model_key]
    model_dir = Path(args.model_root) / host.repo / host.revision
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Pinned model directory missing: {model_dir}. Expected {host.repo}@{host.revision} under {args.model_root}."
        )
    hb = load_host_backbone(
        host_key=model_key,
        model_repo=host.repo,
        model_rev=host.revision,
        model_root=Path(args.model_root),
        device=device,
        dtype=torch.bfloat16,
        query_chunk_size=None,
        attn_implementation="sdpa",
    )
    hb.model.eval()
    facts = extract_model_facts(hb.model)
    checkpoint_path = Path(args.checkpoint)
    checkpoint_sha = sha256_file(checkpoint_path)
    bank, bank_meta = IndexerBank.load_checkpoint(checkpoint_path, map_location=device)
    bank = bank.to(device=device, dtype=torch.bfloat16).eval()
    block_size = int(bank.config.block_size)
    bank_layers = [int(x) for x in bank.layer_indices]
    missing_layers = sorted(set(facts["full_attention_layers"]) - set(bank_layers))
    if missing_layers:
        raise ValueError(
            f"Checkpoint {checkpoint_path} lacks Indexer layers for dynamic full_attention_layers "
            f"{facts['full_attention_layers']} (missing {missing_layers})"
        )
    if int(bank.hidden_size) != int(facts["hidden_size"]):
        raise ValueError(
            f"Checkpoint hidden_size {bank.hidden_size} != model hidden_size {facts['hidden_size']}"
        )
    if int(bank.num_layers) != int(facts["num_hidden_layers"]):
        raise ValueError(
            f"Checkpoint num_layers {bank.num_layers} != model num_hidden_layers {facts['num_hidden_layers']}"
        )
    return {
        "device": device,
        "host": host,
        "model": hb.model,
        "tokenizer": hb.tokenizer,
        "adapter": hb.adapter,
        "model_sha": hb.model_sha,
        "model_dir": model_dir,
        "facts": facts,
        "model_key": model_key,
        "bank": bank,
        "bank_meta": bank_meta,
        "bank_layers": bank_layers,
        "block_size": block_size,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha,
    }


def build_runtime_arm_backend(
    arm: ArmSpec,
    *,
    bank: Any,
    full_attn_layers: Sequence[int],
    max_cache_len: int,
    num_q_heads: int,
    head_dim: int,
    device: Any,
    rerank_followers: Sequence[int] = (),
    leader_rel_dist_clamp: Mapping[int, int] | None = None,
    token_budget_per_layer: Mapping[int, int] | None = None,
    candidate_budget_per_leader: Mapping[int, int] | None = None,
    bf16_num_splits: int = 16,
    kivi_num_splits: int = 16,
    kivi_kernel_variant: str = "ref",
    dense_kv_mode: str = "bf16",
    use_int8_indexer: bool = False,
    strict_explicit_layer_budgets: bool = False,
    topk_mode: str = "torch_topk",
    l3_temporal_reuse: bool = False,
    l3_drift_threshold: float = 0.08,
    l3_max_reuse_interval: int = 8,
) -> Any:
    import torch
    from hhsa.cache.hybrid_static_graph import StaticFusedSparseBackend
    from hhsa.kernels.triton_dense_static_decode import (
        StaticDenseKiviGraphBackend,
        StaticDenseTritonGraphBackend,
    )

    if arm.kind == "dense":
        if str(dense_kv_mode) != "bf16":
            return StaticDenseKiviGraphBackend(
                num_q_heads=int(num_q_heads),
                head_dim=int(head_dim),
                max_cache_len=int(max_cache_len),
                device=device,
                num_splits=int(kivi_num_splits),
                kivi_kernel_variant=str(kivi_kernel_variant),
            )
        return StaticDenseTritonGraphBackend(
            num_q_heads=int(num_q_heads),
            head_dim=int(head_dim),
            device=device,
        )
    return StaticFusedSparseBackend(
        indexer_bank=bank,
        full_attention_layers=list(full_attn_layers),
        follower_to_leader=arm.follower_map(),
        max_cache_len=int(max_cache_len),
        token_budget=int(arm.k_tokens),
        candidate_budget=int(arm.c_tokens),
        mandatory_sink_blocks=int(arm.mandatory_sink_blocks),
        enforce_sink_in_sel=bool(arm.enforce_sink_in_sel),
        dtype=torch.bfloat16,
        device=device,
        enable_partial_graph=False,
        kivi_num_splits=int(kivi_num_splits),
        kivi_kernel_variant=str(kivi_kernel_variant),
        bf16_num_splits=int(bf16_num_splits),
        use_int8_indexer=bool(use_int8_indexer),
        num_q_heads=int(num_q_heads),
        head_dim=int(head_dim),
        rerank_followers=tuple(int(x) for x in rerank_followers),
        leader_rel_dist_clamp=(
            {int(k): int(v) for k, v in leader_rel_dist_clamp.items()}
            if leader_rel_dist_clamp
            else None
        ),
        token_budget_per_layer=(
            {int(k): int(v) for k, v in token_budget_per_layer.items()}
            if token_budget_per_layer
            else None
        ),
        candidate_budget_per_leader=(
            {int(k): int(v) for k, v in candidate_budget_per_leader.items()}
            if candidate_budget_per_leader
            else None
        ),
        strict_explicit_layer_budgets=bool(strict_explicit_layer_budgets),
        topk_mode=str(topk_mode or "torch_topk"),
        l3_temporal_reuse=bool(l3_temporal_reuse),
        l3_drift_threshold=float(l3_drift_threshold),
        l3_max_reuse_interval=int(l3_max_reuse_interval),
    )


def _make_eval_cache(model_config: Any, max_cache_len: int, kv_mode: str = "bf16") -> Any:
    from transformers import StaticCache

    if kv_mode == "bf16":
        return StaticCache(config=model_config, max_cache_len=int(max_cache_len))
    from hhsa.cache.hybrid_kivi_static_cache import make_hybrid_kivi_static_cache_for_mode

    return make_hybrid_kivi_static_cache_for_mode(
        kv_mode, model_config=model_config, max_cache_len=int(max_cache_len)
    )


def run_paired_nll_for_book(
    *,
    model: Any,
    backend: Any,
    cache_argument: str,
    prompt_ids: Sequence[int],
    continuation_ids: Sequence[int],
    max_cache_len: int,
    device: Any,
    kv_mode: str = "bf16",
    expect_int8_indexer: bool = False,
    is_hhsa_arm: bool = True,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from hhsa.utils.device import synchronize

    seq_len = len(prompt_ids)
    if not continuation_ids:
        raise ValueError("continuation_ids must be non-empty")
    with torch.inference_mode():
        cache = _make_eval_cache(model.config, int(max_cache_len), kv_mode=kv_mode)
        if hasattr(backend, "reset_state"):
            backend.reset_state()
        prompt_t = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
        t_s0 = time.perf_counter()
        out = model(
            input_ids=prompt_t,
            cache_position=torch.arange(seq_len, device=device, dtype=torch.long),
            use_cache=True,
            logits_to_keep=1,
            **{cache_argument: cache},
        )
        logits_pre = out.logits[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
        nlls: list[float] = []
        for idx, tgt_id in enumerate(continuation_ids):
            if idx == 0:
                step_logits = logits_pre
            else:
                prev_tok = torch.tensor(
                    [[int(continuation_ids[idx - 1])]], dtype=torch.long, device=device
                )
                cp = torch.tensor([seq_len + idx - 1], dtype=torch.long, device=device)
                out = model(
                    input_ids=prev_tok,
                    cache_position=cp,
                    use_cache=True,
                    logits_to_keep=1,
                    **{cache_argument: cache},
                )
                step_logits = out.logits[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
            nll = float(
                F.cross_entropy(step_logits, torch.tensor([int(tgt_id)], dtype=torch.long)).item()
            )
            if not math.isfinite(nll):
                raise RuntimeError(
                    f"Non-finite NLL at continuation index {idx} for prompt len={seq_len}"
                )
            nlls.append(nll)
        synchronize(device); wall_s = round(time.perf_counter() - t_s0, 3); _check_runtime_dispatch(backend, cache, kv_mode, stage="paired_nll", expect_int8_indexer=expect_int8_indexer, is_hhsa_arm=is_hhsa_arm); del cache, out, prompt_t
    return {
        "per_token_nll": [round(x, 6) for x in nlls],
        "mean_nll": round(statistics.fmean(nlls), 6),
        "wall_s": wall_s,
    }


def run_retrieval_trial(
    *,
    model: Any,
    tokenizer: Any,
    backend: Any,
    cache_argument: str,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    max_cache_len: int,
    device: Any,
    capture_indexer_diagnostics: bool = False,
    kv_mode: str = "bf16",
    expect_int8_indexer: bool = False,
    is_hhsa_arm: bool = True,
) -> dict[str, Any]:
    import torch
    from hhsa.eval.s2_long_quality_eval import score_retrieval_sample
    from hhsa.utils.device import synchronize

    seq_len = len(prompt_ids)
    with torch.inference_mode():
        cache = _make_eval_cache(model.config, int(max_cache_len), kv_mode=kv_mode)
        if hasattr(backend, "reset_state"):
            backend.reset_state()
        prompt_t = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
        t_s0 = time.perf_counter()
        out = model(
            input_ids=prompt_t,
            cache_position=torch.arange(seq_len, device=device, dtype=torch.long),
            use_cache=True,
            logits_to_keep=1,
            **{cache_argument: cache},
        )
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_ids: list[int] = [int(nxt.item())]
        leader_tok_slots: dict[int, list[int]] = {}
        leader_pool_blocks: dict[int, list[int]] = {}
        for step_idx in range(int(max_new_tokens) - 1):
            prev_tok = nxt.to(device=device, dtype=torch.long)
            cp = torch.tensor([seq_len + step_idx], dtype=torch.long, device=device)
            out = model(
                input_ids=prev_tok,
                cache_position=cp,
                use_cache=True,
                logits_to_keep=1,
                **{cache_argument: cache},
            )
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            if step_idx == 0 and capture_indexer_diagnostics and hasattr(backend, "candidate_buf"):
                for lid in getattr(backend, "leader_layers", ()):
                    leader_tok_slots[int(lid)] = (
                        backend.candidate_buf.token_slots_buf(lid).view(-1).detach().to("cpu").tolist()
                    )
                    leader_pool_blocks[int(lid)] = (
                        backend.candidate_buf.pool_slots_buf(lid).view(-1).detach().to("cpu").tolist()
                    )
            gen_ids.append(int(nxt.item()))
        synchronize(device); wall_s = round(time.perf_counter() - t_s0, 3); _check_runtime_dispatch(backend, cache, kv_mode, stage="retrieval", expect_int8_indexer=expect_int8_indexer, is_hhsa_arm=is_hhsa_arm); del cache, out, prompt_t
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return {
        "generated_token_ids": gen_ids,
        "generated_text": gen_text,
        "wall_s": wall_s,
        "leader_token_slots": leader_tok_slots,
        "leader_pool_blocks": leader_pool_blocks,
        "score_fn": score_retrieval_sample,
    }


def resolve_and_validate_effective_budget_policy(
    *,
    budget_policy_json: Path | str | None,
    cli_k_overrides: Mapping[int, int] | None,
    cli_c_overrides: Mapping[int, int] | None,
    full_attention_layers: Sequence[int],
    follower_to_leader: Mapping[int, int],
    block_size: int,
    checkpoint_sha256: str | None = None,
    model_revision: str | None = None,
    allow_policy_override_as_hybrid_ablation: bool = False,
) -> tuple[dict[int, int], dict[int, int], dict[str, Any] | None]:
    """Validate formal Auto policy + CLI override rules, cross-check provenance, and re-validate effective K/C."""
    cli_k = {int(k): int(v) for k, v in (cli_k_overrides or {}).items()}
    cli_c = {int(k): int(v) for k, v in (cli_c_overrides or {}).items()}
    fa_set = {int(x) for x in full_attention_layers}
    f2l = {int(f): int(l) for f, l in follower_to_leader.items()}
    leaders = sorted(fa_set - set(f2l.keys()))
    r = max(1, int(block_size))

    effective_k: dict[int, int] = {}
    effective_c: dict[int, int] = {}
    policy_meta: dict[str, Any] | None = None

    if budget_policy_json is not None:
        pol_path = Path(budget_policy_json)
        raw_pol = json.loads(pol_path.read_text(encoding="utf-8"))
        from hhsa.core.calibration_provenance import validate_formal_train_calibration_policy

        raw_pol = validate_formal_train_calibration_policy(raw_pol)
        prov = raw_pol.get("measurement_provenance") or {}
        if checkpoint_sha256 is not None:
            prov_ckpt = str(prov.get("checkpoint_sha256") or "")
            if prov_ckpt.lower() != str(checkpoint_sha256).lower():
                raise ValueError(
                    f"budget policy checkpoint_sha256 {prov_ckpt!r} does not match loaded checkpoint {checkpoint_sha256!r}"
                )
        if model_revision is not None:
            conds = prov.get("conditions") or {}
            prov_rev = conds.get("model_revision")
            if not prov_rev or str(prov_rev) != str(model_revision):
                raise ValueError(
                    f"budget policy model_revision {prov_rev!r} missing or does not match loaded model_revision {model_revision!r}"
                )

        has_cli_override = bool(cli_k or cli_c)
        if has_cli_override and not allow_policy_override_as_hybrid_ablation:
            raise ValueError(
                "Manual CLI --layer-k-override/--layer-c-override cannot be applied on top of a formal "
                "--budget-policy-json without --allow-policy-override-as-hybrid-ablation "
                "(refusing to misclassify hybrid/manual edits as formal auto-calibrated)"
            )
        classification = "hybrid_manual_ablation" if has_cli_override else "formal_auto_calibrated"
        effective_k = {int(k): int(v) for k, v in (raw_pol.get("k_per_layer") or {}).items()}
        effective_c = {int(k): int(v) for k, v in (raw_pol.get("c_per_leader") or {}).items()}
        effective_k.update(cli_k)
        effective_c.update(cli_c)
        policy_meta = {
            "path": str(pol_path),
            "sha256": sha256_file(pol_path),
            "method": raw_pol.get("method"),
            "calibration_source": raw_pol.get("calibration_source"),
            "policy_classification": classification,
            "cli_k_override_applied": {str(k): int(v) for k, v in sorted(cli_k.items())},
            "cli_c_override_applied": {str(k): int(v) for k, v in sorted(cli_c.items())},
            "effective_k_per_layer": {str(k): int(v) for k, v in sorted(effective_k.items())},
            "effective_c_per_leader": {str(k): int(v) for k, v in sorted(effective_c.items())},
        }
    else:
        effective_k = dict(cli_k)
        effective_c = dict(cli_c)
        if effective_k or effective_c:
            policy_meta = {
                "path": None,
                "sha256": None,
                "method": "manual_cli_override",
                "calibration_source": None,
                "policy_classification": "manual_adaptive_baseline",
                "effective_k_per_layer": {str(k): int(v) for k, v in sorted(effective_k.items())},
                "effective_c_per_leader": {str(k): int(v) for k, v in sorted(effective_c.items())},
            }

    # Re-validate effective K/C against discovered model topology, block alignment, and C >= K sharing.
    bad_k_layers = sorted(set(effective_k.keys()) - fa_set)
    if bad_k_layers:
        raise ValueError(f"Effective K contains layers outside full_attention_layers {sorted(fa_set)}: {bad_k_layers}")
    bad_c_leaders = sorted(set(effective_c.keys()) - set(leaders))
    if bad_c_leaders:
        raise ValueError(f"Effective C contains non-leader layers (leaders={leaders}): {bad_c_leaders}")
    for lid, k_val in effective_k.items():
        if k_val <= 0 or k_val % r != 0:
            raise ValueError(f"Effective K for layer {lid} ({k_val}) must be positive and divisible by block_size={r}")
    for lid, c_val in effective_c.items():
        if c_val <= 0 or c_val % r != 0:
            raise ValueError(f"Effective C for leader {lid} ({c_val}) must be positive and divisible by block_size={r}")
        if lid in effective_k and effective_k[lid] > c_val:
            raise ValueError(f"Effective leader {lid} K={effective_k[lid]} exceeds C={c_val}")
    for fid, lid in f2l.items():
        if fid in effective_k and lid in effective_c and effective_k[fid] > effective_c[lid]:
            raise ValueError(f"Effective follower {fid} K={effective_k[fid]} exceeds leader {lid} C={effective_c[lid]}")

    return effective_k, effective_c, policy_meta


def _query_nvml_process_used_mib() -> dict[str, float | None]:
    """Read live NVML process memory AND device-level used memory (container PID namespace safe)."""
    import os
    import subprocess
    import torch

    proc_mib: float | None = None
    dev_used_mib: float | None = None
    try:
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            dev_used_mib = round((total_b - free_b) / (1024.0**2), 2)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        pid_str = str(os.getpid())
        rows = []
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2:
                rows.append((parts[0], float(parts[1])))
                if parts[0] == pid_str:
                    proc_mib = float(parts[1])
        # Inside single-tenant container where host PID != container PID, single active compute app IS this process
        if proc_mib is None and len(rows) == 1:
            proc_mib = rows[0][1]
    except Exception:
        pass
    return {"nvml_process_used_mib": proc_mib, "nvml_device_used_mib": dev_used_mib}


def _check_runtime_dispatch(
    backend: Any,
    cache: Any,
    kv_mode: str = "bf16",
    *,
    stage: str = "",
    expect_int8_indexer: bool = False,
    is_hhsa_arm: bool = True,
) -> dict[str, Any]:
    """Shared runtime checks for NLL/retrieval/speed; fail-closed on requested INT8/KIVI/HHSA dispatch."""
    if kv_mode != "bf16": _check_kivi_zero_dual_retention(cache, kv_mode)
    if not hasattr(backend, "runtime_audit"):
        if not is_hhsa_arm and kv_mode == "bf16" and not expect_int8_indexer:
            return {}  # native Dense has no HHSA dispatch to check
        raise RuntimeError(f"backend.runtime_audit missing on HHSA/KIVI/INT8 path (stage={stage})")
    audit = backend.runtime_audit(cache=cache); counts = audit.get("dispatch_counts", {}) or {}; where = f" stage={stage}" if stage else ""
    if int(counts.get("silent_fallbacks", 0) or 0) != 0: raise RuntimeError(f"silent_fallbacks{where}: {counts}")
    if kv_mode != "bf16" and int(counts.get("kivi_decode_calls", 0) or 0) <= 0: raise RuntimeError(f"KIVI kernel did not fire{where}: {counts}")
    check_int8 = bool(expect_int8_indexer or audit.get("use_int8_indexer"))
    if check_int8:
        if expect_int8_indexer and not bool(audit.get("use_int8_indexer")):
            raise RuntimeError(f"Requested INT8 Indexer was silently disabled in backend{where}: {audit}")
        if int(counts.get("int8_leader_calls", 0) or 0) <= 0:
            raise RuntimeError(f"INT8 Indexer did not fire{where}: {counts}")
        if int(counts.get("bf16_leader_calls", 0) or 0) != 0:
            raise RuntimeError(f"BF16 leader calls on intended INT8 Indexer path{where}: {counts}")
        dual_int8 = list(audit.get("bf16_indexer_dual_retention_int8_leaders") or [])
        if dual_int8:
            raise RuntimeError(f"BF16 leader block-cache dual retention on INT8 leaders{where}: {dual_int8}")
    return audit


def _check_kivi_zero_dual_retention(cache: Any, kv_mode: str = "kivi_k8v4") -> bool | None:
    """Inspect actual retained K/V, not KIVI `bf16_*` counterfactual-byte fields."""
    if kv_mode == "bf16" and not getattr(cache, "is_static_kivi", False):
        return None
    if not getattr(cache, "is_static_kivi", False):
        raise RuntimeError(f"expected KIVI cache for kv_mode={kv_mode}")
    full_attention_layers = tuple(int(x) for x in getattr(cache, "full_attention_layers", ()))
    if not full_attention_layers:
        raise RuntimeError("KIVI cache has no full-attention layers; zero dual retention cannot be verified")
    for lid in full_attention_layers:
        layer = cache.get_kivi_layer(lid)
        if getattr(layer, "keys", None) is not None or getattr(layer, "values", None) is not None:
            raise RuntimeError(
                f"KIVI dual-retention violation at layer {lid}: uncompressed BF16 keys/values retained"
            )
    return True


def run_speed_measurement_for_arm(
    *,
    model: Any,
    backend: Any,
    cache_argument: str,
    prompt_ids: Sequence[int],
    gen_tokens: int,
    repeats: int,
    max_cache_len: int,
    device: Any,
    vocab_size: int,
    decode_mode: str = "graph",
    kv_mode: str = "bf16",
    warmup_steps: int = DEFAULT_SPEED_WARMUP,
) -> dict[str, Any]:
    """Measure prefill time, eager/CUDA-Graph TPOT, E2E, and full VRAM/memory breakdown."""
    import torch
    from hhsa.eval.s1_stage_b_optimized import (
        AuditedFullModelGraphRunner,
        _measure_static_cache_mib,
        _summarize_samples,
    )
    from hhsa.utils.device import synchronize

    seq_len = len(prompt_ids)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    prefill_ms_samples: list[float] = []
    tpot_ms_samples: list[float] = []
    capture_ms_samples: list[float] = []
    warmup_ms_samples: list[float] = []
    graph_capture_ms_samples: list[float] = []
    graph_mem_delta_mib_samples: list[float] = []
    graph_audits: list[dict[str, Any]] = []
    measured_modes: list[str] = []
    last_cache_mib = 0.0
    last_runtime_audit: dict[str, Any] = {}
    use_graph = decode_mode == "graph" and device.type == "cuda"

    def _fresh_prefill(timed: bool) -> tuple[Any, Any, float | None, float]:
        cache = _make_eval_cache(model.config, int(max_cache_len), kv_mode=kv_mode)
        if hasattr(backend, "reset_state"):
            backend.reset_state()
        prompt_t = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
        synchronize(device)
        t_p0 = time.perf_counter()
        out = model(
            input_ids=prompt_t,
            cache_position=torch.arange(seq_len, device=device, dtype=torch.long),
            use_cache=True,
            logits_to_keep=1,
            **{cache_argument: cache},
        )
        synchronize(device)
        prefill_ms = (time.perf_counter() - t_p0) * 1000.0 if timed else None
        first_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True).clone()
        if getattr(cache, "is_static_kivi", False):
            _check_kivi_zero_dual_retention(cache, kv_mode)
            cache_mib = float(cache.total_live_bytes()) / (1024.0**2)
        else:
            cache_mib = float(_measure_static_cache_mib(cache))
        del out, prompt_t
        return cache, first_tok, prefill_ms, cache_mib

    with torch.inference_mode():
        for _rep in range(int(repeats)):
            if not use_graph:
                cache, first_tok, prefill_ms, cache_mib = _fresh_prefill(timed=True)
                if prefill_ms is not None:
                    prefill_ms_samples.append(prefill_ms)
                last_cache_mib = cache_mib
                cur_tok = first_tok
                synchronize(device)
                t_d0 = time.perf_counter()
                for step_idx in range(int(gen_tokens)):
                    cp = torch.tensor([seq_len + step_idx], dtype=torch.long, device=device)
                    out = model(
                        input_ids=cur_tok,
                        cache_position=cp,
                        use_cache=True,
                        logits_to_keep=1,
                        **{cache_argument: cache},
                    )
                    cur_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                synchronize(device)
                elapsed_ms = (time.perf_counter() - t_d0) * 1000.0
                tpot_ms_samples.append(elapsed_ms / max(1, int(gen_tokens)))
                measured_modes.append("eager_decode")
                if kv_mode != "bf16":
                    _check_kivi_zero_dual_retention(cache, kv_mode)
                if hasattr(backend, "runtime_audit"):
                    last_runtime_audit = backend.runtime_audit(cache=cache)
                del cache, out
                continue

            cache, first_tok, prefill_ms, cache_mib = _fresh_prefill(timed=True)
            if prefill_ms is not None:
                prefill_ms_samples.append(prefill_ms)
            last_cache_mib = cache_mib
            runner = AuditedFullModelGraphRunner(
                model,
                cache=cache,
                cache_argument=cache_argument,
                device=device,
                vocab_size=vocab_size,
                capture_logits=False,
            )
            synchronize(device)
            mem_before_cap = float(torch.cuda.memory_allocated(device)) / (1024.0**2)
            t_c0 = time.perf_counter()
            audit = runner.capture(first_tok, start_pos=seq_len, warmup_steps=int(warmup_steps))
            synchronize(device)
            capture_ms = (time.perf_counter() - t_c0) * 1000.0
            mem_after_cap = float(torch.cuda.memory_allocated(device)) / (1024.0**2)
            graph_mem_delta_mib_samples.append(max(0.0, mem_after_cap - mem_before_cap))
            capture_ms_samples.append(capture_ms)
            warmup_ms_samples.append(float(getattr(runner, "jit_warmup_ms", 0.0)))
            graph_capture_ms_samples.append(float(getattr(runner, "graph_capture_ms", 0.0)))
            if audit.captured and not audit.fallback_to_eager:
                synchronize(device)
                t_d0 = time.perf_counter()
                for _ in range(int(gen_tokens)):
                    _ = runner.replay()
                synchronize(device)
                elapsed_ms = (time.perf_counter() - t_d0) * 1000.0
                tpot_ms_samples.append(elapsed_ms / max(1, int(gen_tokens)))
                measured_modes.append("full_model_cuda_graph")
                audit.graph_replay_count = int(gen_tokens)
                if kv_mode != "bf16":
                    _check_kivi_zero_dual_retention(cache, kv_mode)
                if hasattr(backend, "runtime_audit"):
                    last_runtime_audit = backend.runtime_audit(cache=cache)
                graph_audits.append(audit.as_dict())
                del runner, cache
            else:
                graph_audits.append(audit.as_dict())
                del runner, cache
                use_graph = False
                cache, first_tok, _unused, cache_mib = _fresh_prefill(timed=False)
                last_cache_mib = cache_mib
                cur_tok = first_tok
                synchronize(device)
                t_d0 = time.perf_counter()
                for step_idx in range(int(gen_tokens)):
                    cp = torch.tensor([seq_len + step_idx], dtype=torch.long, device=device)
                    out = model(
                        input_ids=cur_tok,
                        cache_position=cp,
                        use_cache=True,
                        logits_to_keep=1,
                        **{cache_argument: cache},
                    )
                    cur_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                synchronize(device)
                elapsed_ms = (time.perf_counter() - t_d0) * 1000.0
                tpot_ms_samples.append(elapsed_ms / max(1, int(gen_tokens)))
                measured_modes.append("eager_fallback_after_graph_capture_failure")
                if kv_mode != "bf16":
                    _check_kivi_zero_dual_retention(cache, kv_mode)
                if hasattr(backend, "runtime_audit"):
                    last_runtime_audit = backend.runtime_audit(cache=cache)
                del cache, out

    peak_alloc = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0**2)
        if device.type == "cuda"
        else 0.0
    )
    peak_reserved = (
        float(torch.cuda.max_memory_reserved(device)) / (1024.0**2)
        if device.type == "cuda"
        else 0.0
    )
    audit_memory: dict[str, Any] = last_runtime_audit.get("memory_bytes", {}) or {}
    indexer_bf16_bytes = int(audit_memory.get("indexer_bf16_cache_bytes", 0) or 0)
    indexer_int8_bytes = int(audit_memory.get("indexer_int8_cache_bytes", 0) or 0)
    kivi_splitk_workspace_bytes = int(audit_memory.get("kivi_splitk_workspace_bytes", 0) or 0)
    bf16_splitk_workspace_bytes = int(audit_memory.get("bf16_splitk_workspace_bytes", 0) or 0)
    if not audit_memory and hasattr(backend, "indexer_cache") and hasattr(backend.indexer_cache, "allocated_bytes"):
        indexer_bf16_bytes = int(backend.indexer_cache.allocated_bytes())
    if hasattr(backend, "int8_cache_bytes") and not audit_memory:
        indexer_int8_bytes = int(backend.int8_cache_bytes())
    indexer_cache_bytes = int(indexer_bf16_bytes + indexer_int8_bytes)
    split_k_workspace_bytes = int(kivi_splitk_workspace_bytes + bf16_splitk_workspace_bytes)
    indexer_mib = round(indexer_cache_bytes / (1024.0**2), 3)
    kivi_cache_audit: dict[str, Any] = last_runtime_audit.get("kivi_cache_audit", {}) or {}
    kivi_memory_breakdown: dict[str, Any] = kivi_cache_audit.get("memory_breakdown", {}) or {}
    memory_breakdown: dict[str, Any] = {
        **kivi_memory_breakdown,
        "indexer_bf16_cache_bytes": int(indexer_bf16_bytes),
        "indexer_int8_cache_bytes": int(indexer_int8_bytes),
        "kivi_splitk_workspace_bytes": int(kivi_splitk_workspace_bytes),
        "bf16_splitk_workspace_bytes": int(bf16_splitk_workspace_bytes),
        "split_k_workspace_bytes": int(split_k_workspace_bytes),
        "indexer_cache_bytes": int(indexer_cache_bytes),
        "kv_cache_bytes_reserved": int(round(float(last_cache_mib) * (1024.0**2))),
    }
    quant_metadata_bytes = int(
        kivi_memory_breakdown.get(
            "reserved_metadata_bytes",
            kivi_memory_breakdown.get("active_metadata_bytes", 0),
        )
        or 0
    )
    kv_cache_bytes = int(round(float(last_cache_mib) * (1024.0**2)))
    gdn_state_bytes = int(kivi_memory_breakdown.get("gdn_state_bytes", 0) or 0)
    if kv_mode != "bf16":
        main_kv_cache_bytes = int(kivi_memory_breakdown.get("reserved_kv_bytes", kv_cache_bytes) or 0)
    else:
        main_kv_cache_bytes = int(kv_cache_bytes - gdn_state_bytes)
    zero_bf16_dual_retention = kivi_cache_audit.get("zero_bf16_dual_retention") if kv_mode != "bf16" else None
    if kv_mode != "bf16":
        if zero_bf16_dual_retention is not True:
            raise RuntimeError(f"KIVI zero_bf16_dual_retention verification failed for kv_mode={kv_mode}")
    dispatch_counts: dict[str, Any] = last_runtime_audit.get("dispatch_counts", {}) or {}
    if last_runtime_audit:
        if int(dispatch_counts.get("silent_fallbacks", 0) or 0) != 0:
            raise RuntimeError(f"silent_fallbacks detected; dispatch audit failed: {dispatch_counts}")
        if kv_mode != "bf16" and int(dispatch_counts.get("kivi_decode_calls", 0) or 0) <= 0:
            raise RuntimeError(f"KIVI kernel did not fire; dispatch audit failed: {dispatch_counts}")
        if bool(last_runtime_audit.get("use_int8_indexer")) and int(dispatch_counts.get("int8_leader_calls", 0) or 0) <= 0:
            raise RuntimeError(f"INT8 Indexer did not fire; dispatch audit failed: {dispatch_counts}")
    mode_summary = (
        measured_modes[0]
        if measured_modes and all(m == measured_modes[0] for m in measured_modes)
        else (";".join(sorted(set(measured_modes))) if measured_modes else "not_measured")
    )
    prefill_sum = _summarize_samples(prefill_ms_samples)
    tpot_sum = _summarize_samples(tpot_ms_samples)
    tpot_med = tpot_sum.get("median")
    prefill_med = prefill_sum.get("median")
    e2e_med_ms = (
        round(float(prefill_med) + float(tpot_med) * int(gen_tokens), 3)
        if (prefill_med is not None and tpot_med is not None)
        else None
    )
    tok_per_s = round(1000.0 / float(tpot_med), 2) if (tpot_med and float(tpot_med) > 0) else None
    nvml_mem = _query_nvml_process_used_mib() if device.type == "cuda" else {"nvml_process_used_mib": None, "nvml_device_used_mib": None}
    return {
        "measurement_mode": mode_summary,
        "kv_mode": str(kv_mode),
        "graph_requested": bool(decode_mode == "graph"),
        "graph_captured": bool(
            device.type == "cuda"
            and decode_mode == "graph"
            and "full_model_cuda_graph" in measured_modes
        ),
        "graph_captured_all": bool(measured_modes and all(m == "full_model_cuda_graph" for m in measured_modes)),
        "measurement_mode_mixed": bool(len(set(measured_modes)) > 1),
        "graph_audits": graph_audits,
        "capture_time_excluded_from_tpot": True,
        "prefill_prompt_tokens": int(seq_len),
        "gen_tokens": int(gen_tokens),
        "repeats": int(repeats),
        "prefill_ms": prefill_sum,
        "tpot_ms": tpot_sum,
        "tokens_per_sec": tok_per_s,
        "e2e_ms_median": e2e_med_ms,
        "capture_ms": _summarize_samples(capture_ms_samples),  # warmup + capture; see separate fields
        "warmup_ms": _summarize_samples(warmup_ms_samples),
        "graph_capture_ms": _summarize_samples(graph_capture_ms_samples),
        "cuda_graph_mem_delta_mib": _summarize_samples(graph_mem_delta_mib_samples),
        "peak_vram_mib": round(peak_alloc, 2),
        "peak_vram_reserved_mib": round(peak_reserved, 2),
        "nvml_process_used_mib": nvml_mem["nvml_process_used_mib"],
        "nvml_device_used_mib": nvml_mem["nvml_device_used_mib"],
        "kv_cache_mib": round(float(last_cache_mib), 2),
        "kv_cache_bytes": int(kv_cache_bytes),
        "main_kv_cache_bytes": int(main_kv_cache_bytes),
        "gdn_state_bytes": int(gdn_state_bytes),
        "quant_metadata_bytes": int(quant_metadata_bytes),
        "indexer_cache_mib": indexer_mib,
        "indexer_cache_bytes": int(indexer_cache_bytes),
        "split_k_workspace_bytes": int(split_k_workspace_bytes),
        "memory_breakdown": memory_breakdown,
        "memory_bytes": {
            **audit_memory,
            "split_k_workspace_bytes": int(split_k_workspace_bytes),
            "indexer_cache_bytes": int(indexer_cache_bytes),
        },
        "zero_bf16_dual_retention": zero_bf16_dual_retention,
        "runtime_audit": last_runtime_audit,
        "measurement_note": (
            "Prefill and decode are measured separately; graph warmup and capture time are excluded from TPOT; "
            "graph decode TPOT times only runner.replay() steps; eager mode times model() decode steps; "
            "peak_vram_mib is torch.cuda.max_memory_allocated after reset at arm start (includes model weights)."
        ),
    }


# ---------------------------------------------------------------------------
# Runtime main
# ---------------------------------------------------------------------------


def run_evaluation(args: argparse.Namespace) -> int:
    import torch
    from hhsa.eval.s2_long_quality_eval import (
        compute_indexer_attribution,
        load_split_documents,
        score_retrieval_sample,
    )

    t0 = time.perf_counter()
    normalized = validate_args(args)
    lengths: list[int] = normalized["lengths"]
    depths: list[float] = normalized["depths"]
    budget_pairs: list[tuple[int, int]] = normalized["budget_pairs"]
    out_dir = Path(args.out_dir)
    store = FormalGateStore(out_dir)

    env = load_runtime_model_and_checkpoint(args)
    device = env["device"]
    model = env["model"]
    tokenizer = env["tokenizer"]
    adapter = env["adapter"]
    facts = env["facts"]
    bank = env["bank"]
    block_size = int(env["block_size"])
    checkpoint_sha = str(env["checkpoint_sha256"])
    model_key = str(env.get("model_key", getattr(args, "model_key", DEFAULT_MODEL_KEY)) or DEFAULT_MODEL_KEY)
    follower_arg = getattr(args, "follower_to_leader", None)
    explicit_follower = parse_follower_to_leader(follower_arg or "")
    if follower_arg is not None:
        follower_to_leader = explicit_follower
    else:
        follower_to_leader = DEFAULT_F2L if model_key == DEFAULT_MODEL_KEY else {}
    invalid_follower_layers = sorted((set(follower_to_leader) | set(follower_to_leader.values())) - set(int(x) for x in facts["full_attention_layers"]))
    if invalid_follower_layers:
        raise ValueError(f"Follower/leader layers not in discovered full_attention_layers: {invalid_follower_layers}")
    arms = build_arms(budget_pairs, block_size=block_size, follower_to_leader=follower_to_leader)
    full_attn_layers = list(facts["full_attention_layers"])
    _log(
        t0,
        f"Model loaded: {env['host'].repo}@{env['host'].revision} device={device} "
        f"full_attention_layers={full_attn_layers} block_size={block_size}",
    )
    _log(
        t0,
        f"Checkpoint loaded: {env['checkpoint_path']} sha256={checkpoint_sha[:12]} "
        f"bank_layers={env['bank_layers']}",
    )
    _log(
        t0,
        "Arms: " + ", ".join(f"{a.arm_id}(K={a.k_tokens},C={a.c_tokens})" for a in arms),
    )

    docs, split_meta = load_split_documents(Path(args.corpus_dir), SPLIT)
    if split_meta.get("split") != "dev":
        raise ValueError("Formal Gate may only use the dev split; sealed_test must remain untouched")
    tokenized_docs = tokenize_dev_documents(tokenizer, docs)
    filler_docs = [d["tokens_with_nl"] for d in tokenized_docs]
    books_by_length: dict[int, list[dict[str, Any]]] = {}
    trials_by_length: dict[int, list[dict[str, Any]]] = {}
    needle_samples_by_length: dict[int, dict[str, NeedleSample]] = {}
    # Select books eligible for the MAXIMUM requested length (or --min-book-tokens) so
    # 64K and 128K runs always evaluate the EXACT same 8 book IDs (001..008)!
    max_req_len = max(max(lengths), int(getattr(args, "min_book_tokens", 0) or 0))
    common_books = select_eligible_books(
        tokenized_docs,
        seq_len=max_req_len,
        nll_eval_tokens=int(args.nll_eval_tokens),
        n_books=int(args.n_books),
    )
    for length in lengths:
        books = list(common_books)
        books_by_length[length] = books
        trial_specs = build_retrieval_trial_specs(
            seq_len=length,
            n_trials=int(args.retrieval_trials),
            depths=depths,
        )
        trials_by_length[length] = trial_specs
        samples: dict[str, NeedleSample] = {}
        for spec in trial_specs:
            sample = build_needle_passkey_sample(
                tokenizer,
                filler_docs,
                seq_len=length,
                depth=float(spec["depth"]),
                seed=int(spec["seed"]),
                sample_idx=int(spec["sample_idx"]),
                split=SPLIT,
            )
            samples[str(spec["trial_id"])] = sample
        needle_samples_by_length[length] = samples
        _log(
            t0,
            f"L={length}: eligible books={len(books)} "
            f"[{', '.join(b['doc_id'] for b in books)}]; retrieval trials={len(trial_specs)} "
            f"depths={depths}",
        )

    cli_k_overrides = parse_layer_int_map(args.layer_k_override)
    cli_c_overrides = parse_layer_int_map(args.layer_c_override)
    layer_k_overrides, layer_c_overrides, budget_policy_meta = resolve_and_validate_effective_budget_policy(
        budget_policy_json=args.budget_policy_json,
        cli_k_overrides=cli_k_overrides,
        cli_c_overrides=cli_c_overrides,
        full_attention_layers=full_attn_layers,
        follower_to_leader=follower_to_leader,
        block_size=block_size,
        checkpoint_sha256=checkpoint_sha,
        model_revision=env["host"].revision,
        allow_policy_override_as_hybrid_ablation=bool(getattr(args, "allow_policy_override_as_hybrid_ablation", False)),
    )
    eval_tier = str(getattr(args, "eval_tier", "formal")).strip().lower()
    speed_warmup_steps = int(getattr(args, "speed_warmup_steps", DEFAULT_SPEED_WARMUP))

    config: dict[str, Any] = {
        "eval_tier": eval_tier,
        "split": SPLIT,
        "corpus_dir": str(args.corpus_dir),
        "corpus_file": "dev.jsonl",
        "corpus_sha256": split_meta.get("sha256"),
        "corpus_doc_count": split_meta.get("doc_count"),
        "model_root": str(args.model_root),
        "model_repo": env["host"].repo,
        "model_revision": env["host"].revision,
        "checkpoint_requested": str(args.checkpoint),
        "lengths": lengths,
        "budget_specs": [[int(k), int(c)] for k, c in budget_pairs],
        "budget_specs_cli": {
            "budget_specs": list(args.budget_specs) if args.budget_specs else None,
            "k_tokens": list(args.k_tokens) if args.k_tokens else None,
            "c_tokens": list(args.c_tokens) if args.c_tokens else None,
        },
        "n_books": int(args.n_books),
        "nll_eval_tokens": int(args.nll_eval_tokens),
        "retrieval_trials": int(args.retrieval_trials),
        "depths": depths,
        "max_new_tokens": int(args.max_new_tokens),
        "bootstrap_resamples": int(args.bootstrap_resamples),
        "bootstrap_seed": int(args.bootstrap_seed),
        "skip_speed": bool(args.skip_speed),
        "speed_gen_tokens": int(args.speed_gen_tokens),
        "speed_repeats": int(args.speed_repeats),
        "speed_warmup_steps": int(speed_warmup_steps),
        "max_wall_s": float(args.max_wall_s),
        "resume": bool(args.resume),
        "device": str(device),
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "indexer_backend": "StaticFusedSparseBackend",
        "dense_backend": "StaticDenseTritonGraphBackend",
        "kivi_quantization": str(args.kv_mode if args.kv_mode != "bf16" else "none_bf16"),
        "kv_mode": str(args.kv_mode),
        "kivi_num_splits": int(args.kivi_num_splits),
        "bf16_num_splits": int(args.bf16_num_splits),
        "use_int8_indexer": bool(args.use_int8_indexer),
        "host_key": str(env.get("model_key", DEFAULT_MODEL_KEY)),
        "num_q_heads": int(facts["num_q_heads"]),
        "head_dim": int(facts["head_dim"]),
        "hidden_size": int(facts["hidden_size"]),
        "num_hidden_layers": int(facts["num_hidden_layers"]),
        "full_attention_layers": full_attn_layers,
        "follower_to_leader": {str(k): int(v) for k, v in sorted(follower_to_leader.items())},
        "follower_to_leader_native": facts["follower_to_leader"],
        "rerank_followers": sorted(int(x) for x in args.rerank_followers),
        "leader_rel_dist_clamp": {
            str(k): int(v) for k, v in sorted(parse_layer_int_map(args.leader_rel_dist_clamp).items())
        },
        "layer_k_override": {str(k): int(v) for k, v in sorted(layer_k_overrides.items())},
        "layer_c_override": {str(k): int(v) for k, v in sorted(layer_c_overrides.items())},
        "strict_explicit_budgets": bool(getattr(args, "strict_explicit_budgets", False)),
        "kivi_kernel_variant": str(getattr(args, "kivi_kernel_variant", "ref")),
        "topk_mode": str(getattr(args, "topk_mode", "torch_topk")),
        "l3_temporal_reuse": bool(getattr(args, "l3_temporal_reuse", False)),
        "dense_kv_mode": str(getattr(args, "dense_kv_mode", "bf16")),
        "seeded_dense_from_dir": (
            str(getattr(args, "seed_dense_from_dir"))
            if getattr(args, "seed_dense_from_dir", None) is not None
            else None
        ),
        "budget_policy": budget_policy_meta,
        "block_size": block_size,
        "arms": [a.to_dict() for a in arms],
    }
    fingerprint_config = {
        "schema_version": SCHEMA_VERSION,
        "purpose": PURPOSE,
        "model_key": model_key,
        "split": SPLIT,
        "corpus_file": "dev.jsonl",
        "corpus_sha256": split_meta.get("sha256"),
        "model_repo": env["host"].repo,
        "model_revision": env["host"].revision,
        "checkpoint_sha256": checkpoint_sha,
        "block_size": block_size,
        "lengths": lengths,
        "budget_specs": [[int(k), int(c)] for k, c in budget_pairs],
        "n_books": int(args.n_books),
        "nll_eval_tokens": int(args.nll_eval_tokens),
        "retrieval_trials": int(args.retrieval_trials),
        "depths": depths,
        "max_new_tokens": int(args.max_new_tokens),
        "bootstrap_resamples": int(args.bootstrap_resamples),
        "bootstrap_seed": int(args.bootstrap_seed),
        "rerank_followers": sorted(int(x) for x in args.rerank_followers),
        "follower_to_leader": {str(k): int(v) for k, v in sorted(follower_to_leader.items())},
        "leader_rel_dist_clamp": {
            str(k): int(v) for k, v in sorted(parse_layer_int_map(args.leader_rel_dist_clamp).items())
        },
    }
    if layer_k_overrides:
        fingerprint_config["layer_k_override"] = {
            str(k): int(v) for k, v in sorted(layer_k_overrides.items())
        }
    if layer_c_overrides:
        fingerprint_config["layer_c_override"] = {
            str(k): int(v) for k, v in sorted(layer_c_overrides.items())
        }
    fingerprint_config["eval_tier"] = eval_tier
    fingerprint_config["speed_gen_tokens"] = int(args.speed_gen_tokens)
    fingerprint_config["speed_repeats"] = int(args.speed_repeats)
    fingerprint_config["speed_warmup_steps"] = int(speed_warmup_steps)
    fingerprint_config["kv_mode"] = str(args.kv_mode)
    fingerprint_config["kivi_num_splits"] = int(args.kivi_num_splits)
    fingerprint_config["kivi_kernel_variant"] = str(getattr(args, "kivi_kernel_variant", "ref"))
    fingerprint_config["dense_kv_mode"] = str(getattr(args, "dense_kv_mode", "bf16"))
    fingerprint_config["bf16_num_splits"] = int(args.bf16_num_splits)
    fingerprint_config["use_int8_indexer"] = bool(args.use_int8_indexer)
    if budget_policy_meta is not None:
        fingerprint_config["budget_policy"] = budget_policy_meta
    fingerprint = canonical_fingerprint(fingerprint_config)
    repo_root = Path(__file__).resolve().parents[3]
    checkpoint_info = {
        "path": str(env["checkpoint_path"]),
        "requested_path": str(args.checkpoint),
        "sha256": checkpoint_sha,
        "block_size": block_size,
        "bank_layers": env["bank_layers"],
        "hidden_size": int(bank.hidden_size),
        "num_layers": int(bank.num_layers),
        "metadata": env["bank_meta"],
        "default_checkpoint": str(DEFAULT_CHECKPOINT),
    }
    model_info = {
        "repo": env["host"].repo,
        "revision": env["host"].revision,
        "model_sha": env["model_sha"],
        "model_dir": str(env["model_dir"]),
        "host_key": str(env.get("model_key", DEFAULT_MODEL_KEY)),
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "device": str(device),
        "gpu_name": None,
        **facts,
    }
    env_info = gather_environment_info(device)
    model_info["gpu_name"] = env_info.get("gpu_name")
    manifest_payload = make_run_manifest(
        fingerprint=fingerprint,
        fingerprint_config=fingerprint_config,
        config=config,
        checkpoint_info=checkpoint_info,
        model_info=model_info,
        git_info=gather_git_info(repo_root),
        environment_info=env_info,
    )
    manifest = store.prepare(manifest_payload, resume=bool(args.resume))
    existing = (
        store.load_all(expected_fingerprint=fingerprint)
        if args.resume
        else {"paired_nll": {}, "retrieval": {}, "speed": {}}
    )
    nll_records = _ensure_nested_records(existing, "paired_nll", arms, lengths)
    ret_records = _ensure_nested_records(existing, "retrieval", arms, lengths)
    speed_records: dict[str, dict[str, Any]] = {}
    for arm in arms:
        speed_records[arm.arm_id] = {}
        for length in lengths:
            lkey = str(int(length))
            rec = (existing.get("speed", {}).get(arm.arm_id) or {}).get(lkey)
            if rec is not None:
                speed_records[arm.arm_id][lkey] = rec
    if getattr(args, "seed_dense_from_dir", None) is not None:
        seed_dir = Path(args.seed_dense_from_dir)
        seed_manifest = json.loads((seed_dir / "run_manifest.json").read_text(encoding="utf-8"))
        seed_cfg = seed_manifest.get("config") or {}
        # Strict compatibility verification before reusing same-session Dense BF16 records
        for key, expected in (
            ("nll_eval_tokens", int(args.nll_eval_tokens)),
            ("retrieval_trials", int(args.retrieval_trials)),
            ("speed_gen_tokens", int(args.speed_gen_tokens)),
            ("speed_repeats", int(args.speed_repeats)),
            ("speed_warmup_steps", int(speed_warmup_steps)),
        ):
            if int(seed_cfg.get(key, -1)) != expected:
                raise RuntimeError(
                    f"--seed-dense-from-dir compatibility mismatch on {key}: seed={seed_cfg.get(key)} vs cur={expected}"
                )
        if str(seed_cfg.get("dense_kv_mode") or "bf16") != str(getattr(args, "dense_kv_mode", "bf16")):
            raise RuntimeError(
                f"--seed-dense-from-dir dense_kv_mode mismatch: seed={seed_cfg.get('dense_kv_mode')} vs cur={getattr(args, 'dense_kv_mode', 'bf16')}"
            )
        dense_arm_id = next(a.arm_id for a in arms if a.kind == "dense")
        for length in lengths:
            lkey = str(int(length))
            nll_src = seed_dir / "records" / f"paired_nll_{dense_arm_id}_L{length}.jsonl"
            ret_src = seed_dir / "records" / f"retrieval_{dense_arm_id}_L{length}.jsonl"
            spd_src = seed_dir / "speed" / f"speed_{dense_arm_id}_L{length}.json"
            if not (nll_src.exists() and ret_src.exists() and spd_src.exists()):
                raise FileNotFoundError(
                    f"--seed-dense-from-dir missing dense artifacts for L={length} under {seed_dir}"
                )
            if not nll_records[dense_arm_id][lkey]:
                for line in nll_src.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        rec = json.loads(line)
                        rec["seeded_from_dir"] = str(seed_dir)
                        store.append_record("paired_nll", dense_arm_id, int(length), rec)
                        nll_records[dense_arm_id][lkey].append(rec)
            if not ret_records[dense_arm_id][lkey]:
                for line in ret_src.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        rec = json.loads(line)
                        rec["seeded_from_dir"] = str(seed_dir)
                        store.append_record("retrieval", dense_arm_id, int(length), rec)
                        ret_records[dense_arm_id][lkey].append(rec)
            if lkey not in speed_records[dense_arm_id]:
                sp_rec = json.loads(spd_src.read_text(encoding="utf-8"))
                sp_rec["seeded_from_dir"] = str(seed_dir)
                store.save_speed_record(dense_arm_id, int(length), sp_rec)
                speed_records[dense_arm_id][lkey] = sp_rec
        _log(t0, f"Seeded verified same-session dense records/speed from {seed_dir}")

    _log(
        t0,
        f"Manifest ready fingerprint={fingerprint[:12]} resume={bool(args.resume)} "
        f"existing NLL records={sum(len(v) for a in nll_records.values() for v in a.values())} "
        f"existing retrieval records={sum(len(v) for a in ret_records.values() for v in a.values())}",
    )

    planned_books_by_length = {
        L: [str(b["doc_id"]) for b in books_by_length[L]] for L in lengths
    }
    planned_trial_ids_by_length = {
        L: [str(s["trial_id"]) for s in trials_by_length[L]] for L in lengths
    }

    def _build_summary() -> dict[str, Any]:
        summary = build_summary_payload(
            manifest=manifest,
            arms=arms,
            lengths=lengths,
            nll_records_by_arm_length=nll_records,
            retrieval_records_by_arm_length=ret_records,
            speed_records_by_arm_length=speed_records,
            planned_book_ids_by_length=planned_books_by_length,
            retrieval_trial_ids_by_length=planned_trial_ids_by_length,
            bootstrap_resamples=int(args.bootstrap_resamples),
            bootstrap_seed=int(args.bootstrap_seed),
            elapsed_wall_s=time.perf_counter() - t0,
            skip_speed=bool(args.skip_speed),
        )
        validate_summary_schema(summary)
        return summary

    def _write_summary() -> dict[str, Any]:
        summary = _build_summary()
        store.write_summary(summary)
        return summary

    def _budget_exhausted() -> bool:
        return (time.perf_counter() - t0) >= (float(args.max_wall_s) - SPEED_RESERVE_S)

    adapter.install(model)
    budget_exhausted = False
    try:
        with torch.inference_mode():
            for length in lengths:
                if budget_exhausted:
                    break
                books = books_by_length[length]
                trial_specs = trials_by_length[length]
                samples = needle_samples_by_length[length]
                max_cache_len = (
                    int(length)
                    + max(int(args.nll_eval_tokens), int(args.max_new_tokens), int(args.speed_gen_tokens) + 8)
                    + 16
                )
                for arm in arms:
                    if budget_exhausted:
                        break
                    _log(t0, f"=== L={length} arm={arm.arm_id} ===")
                    backend = build_runtime_arm_backend(
                        arm,
                        bank=bank,
                        full_attn_layers=full_attn_layers,
                        max_cache_len=max_cache_len,
                        num_q_heads=int(facts["num_q_heads"]),
                        head_dim=int(facts["head_dim"]),
                        device=device,
                        rerank_followers=tuple(int(x) for x in args.rerank_followers),
                        leader_rel_dist_clamp=parse_layer_int_map(args.leader_rel_dist_clamp),
                        token_budget_per_layer=layer_k_overrides or None,
                        candidate_budget_per_leader=layer_c_overrides or None,
                        bf16_num_splits=int(args.bf16_num_splits),
                        kivi_num_splits=int(args.kivi_num_splits),
                        kivi_kernel_variant=str(getattr(args, "kivi_kernel_variant", "ref")),
                        dense_kv_mode=str(getattr(args, "dense_kv_mode", "bf16")),
                        use_int8_indexer=bool(args.use_int8_indexer),
                        strict_explicit_layer_budgets=bool(getattr(args, "strict_explicit_budgets", False)),
                        topk_mode=str(getattr(args, "topk_mode", "torch_topk")),
                        l3_temporal_reuse=bool(getattr(args, "l3_temporal_reuse", False)),
                        l3_drift_threshold=float(getattr(args, "l3_drift_threshold", 0.08)),
                        l3_max_reuse_interval=int(getattr(args, "l3_max_reuse_interval", 8)),
                    )
                    if arm.kind == "hhsa" and bool(getattr(args, "strict_explicit_budgets", False)):
                        exp_k = {int(k): int(v) for k, v in (layer_k_overrides or {}).items()}
                        exp_c = {int(k): int(v) for k, v in (layer_c_overrides or {}).items()}
                        act_k = {int(k): int(v) for k, v in getattr(backend, "token_budget_per_layer", {}).items()}
                        act_c = {int(k): int(v) for k, v in getattr(backend, "candidate_budget_per_leader", {}).items()}
                        if act_k != exp_k or act_c != exp_c:
                            raise RuntimeError(
                                f"PRE-EVAL STRICT BUDGET VERIFICATION FAILED for {arm.arm_id}: "
                                f"requested K={exp_k} vs applied K={act_k}; requested C={exp_c} vs applied C={act_c}"
                            )
                        if getattr(backend.candidate_buf, "inherited_follower_budgets", {}):
                            raise RuntimeError(
                                f"PRE-EVAL STRICT BUDGET VERIFICATION FAILED: implicit follower inheritance detected: "
                                f"{backend.candidate_buf.inherited_follower_budgets}"
                            )
                        _log(t0, f"STRICT BUDGET VERIFIED BEFORE EVAL: K={act_k} C={act_c} (sumK={sum(act_k.values())}, sumC={sum(act_c.values())})")
                    adapter.set_attention_backend(backend)
                    kv_mode = str(args.kv_mode) if arm.kind == "hhsa" else str(getattr(args, "dense_kv_mode", "bf16"))
                    lkey = str(length)
                    try:
                        # 1) Paired NLL per book
                        done_docs = {
                            str(r.get("doc_id") or r.get("sample_id"))
                            for r in nll_records[arm.arm_id][lkey]
                        }
                        for book in books:
                            doc_id = str(book["doc_id"])
                            if doc_id in done_docs:
                                continue
                            if _budget_exhausted():
                                budget_exhausted = True
                                _log(t0, f"max_wall_s guard hit before NLL L={length} {arm.arm_id} {doc_id}")
                                break
                            prompt_ids = book["tokens"][: int(length)]
                            cont_ids = book["tokens"][int(length) : int(length) + int(args.nll_eval_tokens)]
                            res = run_paired_nll_for_book(
                                model=model,
                                backend=backend,
                                cache_argument=env["host"].cache_argument,
                                prompt_ids=prompt_ids,
                                continuation_ids=cont_ids,
                                max_cache_len=max_cache_len,
                                device=device,
                                kv_mode=kv_mode,
                                expect_int8_indexer=bool(args.use_int8_indexer and arm.kind != "dense"),
                                is_hhsa_arm=(arm.kind != "dense"),
                            )
                            rec = {
                                "record_type": "paired_nll",
                                "schema_version": SCHEMA_VERSION,
                                "fingerprint": fingerprint,
                                "arm_id": arm.arm_id,
                                "kind": arm.kind,
                                "length": int(length),
                                "doc_id": doc_id,
                                "title": book.get("title", ""),
                                "prompt_tokens": len(prompt_ids),
                                "nll_eval_tokens": len(cont_ids),
                                "continuation_token_ids": [int(x) for x in cont_ids],
                                "per_token_nll": res["per_token_nll"],
                                "mean_nll": res["mean_nll"],
                                "ppl": _safe_exp(res["mean_nll"]),
                                "prompt_token_ids_sha256": sha256_token_ids(prompt_ids),
                                "continuation_token_ids_sha256": sha256_token_ids(cont_ids),
                                "wall_s": res["wall_s"],
                                "timestamp_utc": utc_now_iso(),
                            }
                            store.append_record("paired_nll", arm.arm_id, length, rec)
                            nll_records[arm.arm_id][lkey].append(rec)
                            done_docs.add(doc_id)
                            _log(
                                t0,
                                f"NLL L={length} {arm.arm_id} {doc_id}: mean_nll={rec['mean_nll']:.4f} "
                                f"ppl={rec['ppl']} ({rec['wall_s']:.2f}s)",
                            )
                            _write_summary()
                            gc.collect()
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                        # 2) Needle/Passkey retrieval trials
                        if not budget_exhausted:
                            done_trials = {
                                str(r.get("trial_id") or r.get("sample_id"))
                                for r in ret_records[arm.arm_id][lkey]
                            }
                            for spec in trial_specs:
                                trial_id = str(spec["trial_id"])
                                if trial_id in done_trials:
                                    continue
                                if _budget_exhausted():
                                    budget_exhausted = True
                                    _log(t0, f"max_wall_s guard hit before retrieval L={length} {arm.arm_id} {trial_id}")
                                    break
                                sample = samples[trial_id]
                                res = run_retrieval_trial(
                                    model=model,
                                    tokenizer=tokenizer,
                                    backend=backend,
                                    cache_argument=env["host"].cache_argument,
                                    prompt_ids=sample.prompt_ids,
                                    max_new_tokens=int(args.max_new_tokens),
                                    max_cache_len=max_cache_len,
                                    device=device,
                                    capture_indexer_diagnostics=(arm.kind == "hhsa"),
                                    kv_mode=kv_mode,
                                    expect_int8_indexer=bool(args.use_int8_indexer and arm.kind != "dense"),
                                    is_hhsa_arm=(arm.kind != "dense"),
                                )
                                score = score_retrieval_sample(
                                    res["generated_text"], sample.expected_values, []
                                )
                                attr: dict[str, Any] = {}
                                if arm.kind == "hhsa" and res["leader_token_slots"]:
                                    attr = compute_indexer_attribution(
                                        leader_token_slots=res["leader_token_slots"],
                                        leader_pool_blocks=res["leader_pool_blocks"],
                                        evidence_spans=sample.evidence_spans,
                                        decoy_spans=[],
                                        block_size=block_size,
                                    )
                                rec = {
                                    "record_type": "retrieval",
                                    "schema_version": SCHEMA_VERSION,
                                    "fingerprint": fingerprint,
                                    "arm_id": arm.arm_id,
                                    "kind": arm.kind,
                                    "length": int(length),
                                    "trial_id": trial_id,
                                    "trial_index": int(spec["trial_index"]),
                                    "depth": float(spec["depth"]),
                                    "seed": int(spec["seed"]),
                                    "sample_idx": int(spec["sample_idx"]),
                                    "sample_id": sample.sample_id,
                                    "task": sample.task,
                                    "task_origin": RETRIEVAL_TASK_ORIGIN,
                                    "official_ruler_benchmark": False,
                                    "seq_len": len(sample.prompt_ids),
                                    "prompt_token_ids_sha256": sha256_token_ids(sample.prompt_ids),
                                    "expected_values": list(sample.expected_values),
                                    "decoy_values": [],
                                    "generated_token_ids": res["generated_token_ids"],
                                    "generated_text": res["generated_text"],
                                    "exact_match": bool(score["exact_match"]),
                                    "score": score,
                                    "evidence_attribution": attr,
                                    "wall_s": res["wall_s"],
                                    "timestamp_utc": utc_now_iso(),
                                }
                                store.append_record("retrieval", arm.arm_id, length, rec)
                                ret_records[arm.arm_id][lkey].append(rec)
                                done_trials.add(trial_id)
                                _log(
                                    t0,
                                    f"RET L={length} {arm.arm_id} d={rec['depth']:.2f} seed={rec['seed']}: "
                                    f"em={rec['exact_match']} ({rec['wall_s']:.2f}s)",
                                )
                                _write_summary()
                                gc.collect()
                                if device.type == "cuda":
                                    torch.cuda.empty_cache()
                        # 3) Speed/VRAM (representative condition)
                        if not budget_exhausted and not args.skip_speed:
                            if lkey not in speed_records.get(arm.arm_id, {}):
                                if _budget_exhausted():
                                    budget_exhausted = True
                                    _log(t0, f"max_wall_s guard hit before speed L={length} {arm.arm_id}")
                                else:
                                    speed_prompt_book = books[0]
                                    speed_prompt = speed_prompt_book["tokens"][: int(length)]
                                    speed_rec = run_speed_measurement_for_arm(
                                        model=model,
                                        backend=backend,
                                        cache_argument=env["host"].cache_argument,
                                        prompt_ids=speed_prompt,
                                        gen_tokens=int(args.speed_gen_tokens),
                                        repeats=int(args.speed_repeats),
                                        max_cache_len=max_cache_len,
                                        device=device,
                                        vocab_size=int(facts["vocab_size"]),
                                        decode_mode="graph",
                                        kv_mode=kv_mode,
                                        warmup_steps=speed_warmup_steps,
                                    )
                                    speed_rec.update(
                                        {
                                            "record_type": "speed",
                                            "schema_version": SCHEMA_VERSION,
                                            "fingerprint": fingerprint,
                                            "arm_id": arm.arm_id,
                                            "kind": arm.kind,
                                            "length": int(length),
                                            "seq_len": int(length),
                                            "prompt_source_doc_id": str(speed_prompt_book["doc_id"]),
                                            "prompt_source_title": str(speed_prompt_book.get("title", "")),
                                            "timestamp_utc": utc_now_iso(),
                                            "estimated_cost_usd": None,
                                        }
                                    )
                                    store.save_speed_record(arm.arm_id, length, speed_rec)
                                    speed_records.setdefault(arm.arm_id, {})[lkey] = speed_rec
                                    _log(
                                        t0,
                                        f"SPEED L={length} {arm.arm_id}: mode={speed_rec['measurement_mode']} "
                                        f"prefill_med_ms={speed_rec['prefill_ms'].get('median')} "
                                        f"tpot_med_ms={speed_rec['tpot_ms'].get('median')} "
                                        f"peak_vram_mib={speed_rec['peak_vram_mib']}",
                                    )
                                    _write_summary()
                                    gc.collect()
                                    if device.type == "cuda":
                                        torch.cuda.empty_cache()
                        # 4) Dedicated, speed-isolated R5 Temporal Selection Telemetry Pass (measurement-only!)
                        if bool(getattr(args, "temporal_telemetry", False)) and arm.kind == "hhsa" and not budget_exhausted:
                            from hhsa.eval.temporal_telemetry_harness import run_temporal_telemetry_for_book

                            tel_dir = out_dir / "temporal_telemetry"
                            tel_dir.mkdir(parents=True, exist_ok=True)
                            n_tel_books = max(1, min(int(getattr(args, "temporal_telemetry_books", 2)), len(books)))
                            tel_steps = max(2, int(getattr(args, "temporal_telemetry_steps", 32)))
                            tel_reports = []
                            for b_tel in books[:n_tel_books]:
                                tel_rep = run_temporal_telemetry_for_book(
                                    model=model,
                                    backend=backend,
                                    cache_argument=env["host"].cache_argument,
                                    prompt_ids=b_tel["tokens"][: int(length)],
                                    decode_steps=tel_steps,
                                    max_cache_len=int(length) + tel_steps + 16,
                                    device=device,
                                    kv_mode=kv_mode,
                                    block_size=block_size,
                                    doc_id=str(b_tel["doc_id"]),
                                )
                                tel_reports.append(tel_rep)
                            tel_path = tel_dir / f"{arm.arm_id}_L{length}_temporal_telemetry.json"
                            tel_path.write_text(
                                json.dumps({"arm_id": arm.arm_id, "length": int(length), "books": tel_reports}, indent=2) + "\n",
                                encoding="utf-8",
                            )
                            _log(t0, f"TEMPORAL TELEMETRY L={length} {arm.arm_id}: saved {tel_path} ({n_tel_books} books x {tel_steps} steps)")
                        # Save per-arm per-length aggregate snapshot
                        summary_now = _write_summary()
                        len_res = summary_now["results_by_length"].get(lkey, {})
                        arm_snapshot = {
                            "schema_version": SCHEMA_VERSION,
                            "fingerprint": fingerprint,
                            "arm_id": arm.arm_id,
                            "length": int(length),
                            "paired_nll": (len_res.get("paired_nll", {}).get("by_arm") or {}).get(arm.arm_id),
                            "paired_nll_vs_reference": (
                                len_res.get("paired_nll", {}).get("pairwise_vs_reference") or {}
                            ).get(arm.arm_id),
                            "retrieval": (len_res.get("retrieval", {}).get("by_arm") or {}).get(arm.arm_id),
                            "retrieval_vs_reference": (
                                len_res.get("retrieval", {}).get("pairwise_vs_reference") or {}
                            ).get(arm.arm_id),
                            "speed": (len_res.get("speed", {}).get("by_arm") or {}).get(arm.arm_id),
                            "gate": (
                                summary_now.get("gates_by_length", {})
                                .get(lkey, {})
                                .get("arm_gate_results", {})
                                .get(arm.arm_id)
                            ),
                            "updated_utc": utc_now_iso(),
                        }
                        store.save_arm_result(arm.arm_id, length, arm_snapshot)
                    finally:
                        del backend
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
    finally:
        adapter.uninstall(model)

    summary = _write_summary()
    _log(
        t0,
        f"Done: status={summary['status']} formal_gate_passed={summary['formal_gate_passed']} "
        f"gate_outcome={summary['gate_outcome']} elapsed={summary['elapsed_wall_s']:.1f}s "
        f"est_cost_usd={summary['estimated_cost_usd']:.4f} out={out_dir}",
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_evaluation(args)


if __name__ == "__main__":
    raise SystemExit(main())
