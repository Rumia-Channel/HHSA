"""Phase 8B 16K/32K Staged Ablation & Dev Configuration Selection on Qwen3.5-9B-Base.

Strict Scope & Policy:
  - Dev evaluation & configuration selection ONLY (`formal_gate_passed: false`, `sealed_test_untouched: true`).
  - Reuses existing `arm3_stage0` checkpoint without additional distillation.
  - Excludes host-inapplicable Gemma 4 features (`d512_shared_kv`, `d512_splitk`,
    `gemma4_bidirectional_spans`, `gemma4_native_kv_sharing`, `gemma4_proportional_rope_d512`).
  - Measures Quality (PG-19 dev paired ΔNLL, AMR, Needle retrieval), TTFT, TPOT (CUDA Graph),
    and Peak VRAM / KV Live MiB under a unified protocol.
  - Persists each completed `(arm, seq_len)` result incrementally for resumable execution.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from hhsa.core.layer_adaptive_budget import (
    AdaptiveBudgetPolicy,
    LengthTier,
    ResolvedAdaptiveBudgets,
    make_deep_weighted_adaptive_policy,
)
from hhsa.core.superblock_search import SuperBlockConfig
from hhsa.kernels.triton_block_sparse_prefill_2d import (
    BlockSparseSchedule2D,
    TritonPrefill2DConfig,
    build_block_sparse_schedule_2d,
    triton_block_sparse_prefill_2d,
)
from hhsa.kernels.triton_int8_indexer_selection import (
    StaticPrePaddedInt8KeyCache,
    fused_int8_tc_indexer_select,
)
from hhsa.kernels.triton_superblock_graph import SuperBlockStaticGraphRuntime

DEFAULT_ARM3_STAGE0_CHECKPOINT = (
    "/vol/runs/phase8_modal/s3_gad_9b_arm3_32k_screen/"
    "s3_gad_9b_arm3_32k_screen_20261212T094405Z/"
    "stage_checkpoints/stage0_L8192_indexer.pt"
)

QWEN35_9B_FULL_ATTN_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31)
QWEN35_9B_F2L: dict[int, int] = {11: 7, 19: 15, 23: 15, 31: 27}
QWEN35_9B_RERANK_FOLLOWERS: tuple[int, ...] = (11, 23)

EXCLUDED_HOST_INAPPLICABLE_FEATURES: tuple[str, ...] = (
    "d512_shared_kv",
    "d512_splitk",
    "gemma4_bidirectional_spans",
    "gemma4_native_kv_sharing",
    "gemma4_proportional_rope_d512",
)


@dataclass(frozen=True)
class AblationArmSpec:
    """Declarative specification for one staged ablation arm."""

    arm_id: str
    label: str
    k_tokens: int
    c_tokens: int
    is_dense: bool = False
    use_adaptive_kc: bool = False
    use_int8_indexer: bool = False
    use_superblock: bool = False
    kv_quant_mode: str = "bf16"  # "bf16" or "k8v4" (D=256 GQA KIVI)
    use_sparse_prefill_2d: bool = False
    selection_mode: str = "exact"
    comparison_base: str = "arm0_native_dense"


def build_base_ablation_arms() -> list[AblationArmSpec]:
    """Build Arms 0..6 (K1024 efficiency baseline) + K2048 Legacy HHSA (Arm 1 K2048).

    Arm 7 (Best Integrated K1024 & K2048) is determined dynamically from Arms 1..6.
    """
    return [
        AblationArmSpec(
            arm_id="arm0_native_dense",
            label="Native Dense (BF16)",
            k_tokens=0,
            c_tokens=0,
            is_dense=True,
            comparison_base="self",
        ),
        AblationArmSpec(
            arm_id="arm1_hhsa_bf16_k1024",
            label="Legacy HHSA BF16 (K1024/C4096)",
            k_tokens=1024,
            c_tokens=4096,
            comparison_base="arm0_native_dense",
        ),
        AblationArmSpec(
            arm_id="arm2_adaptive_kc_k1024",
            label="+ Adaptive K/C (K_avg=1024/C4096)",
            k_tokens=1024,
            c_tokens=4096,
            use_adaptive_kc=True,
            comparison_base="arm1_hhsa_bf16_k1024",
        ),
        AblationArmSpec(
            arm_id="arm3_int8_exact_k1024",
            label="+ INT8 Indexer Exact (K1024/C4096)",
            k_tokens=1024,
            c_tokens=4096,
            use_int8_indexer=True,
            comparison_base="arm1_hhsa_bf16_k1024",
        ),
        AblationArmSpec(
            arm_id="arm4_superblock_k1024",
            label="+ Super-block Search on INT8 Exact (K1024/C4096)",
            k_tokens=1024,
            c_tokens=4096,
            use_int8_indexer=True,
            use_superblock=True,
            comparison_base="arm3_int8_exact_k1024",
        ),
        AblationArmSpec(
            arm_id="arm5_kivi_k8v4_k1024",
            label="+ KV Quantization D=256 K8V4 (K1024/C4096)",
            k_tokens=1024,
            c_tokens=4096,
            kv_quant_mode="k8v4",
            comparison_base="arm1_hhsa_bf16_k1024",
        ),
        AblationArmSpec(
            arm_id="arm6_sparse_prefill_k1024",
            label="+ Indexer-Driven 2D Sparse Prefill (K1024/C4096)",
            k_tokens=1024,
            c_tokens=4096,
            use_sparse_prefill_2d=True,
            comparison_base="arm1_hhsa_bf16_k1024",
        ),
        AblationArmSpec(
            arm_id="arm1_hhsa_bf16_k2048",
            label="Legacy HHSA BF16 (K2048/C8192)",
            k_tokens=2048,
            c_tokens=8192,
            comparison_base="arm0_native_dense",
        ),
    ]


@dataclass(frozen=True)
class Arm7SelectionCriteria:
    """Explicit, non-unconditional decision thresholds for Arm 7 integration."""

    adaptive_kc_max_dnll_regression: float = 0.005
    int8_max_dnll_regression: float = 0.005
    superblock_max_dnll_regression_vs_arm3: float = 0.005
    kivi_k8v4_max_dnll_regression: float = 0.015
    sparse_prefill_max_dnll_regression: float = 0.010


def select_arm7_configuration(
    arm_results: Mapping[str, Mapping[str, Any]],
    *,
    criteria: Arm7SelectionCriteria | None = None,
    k_budgets: Sequence[int] = (1024, 2048),
) -> tuple[list[AblationArmSpec], dict[str, Any]]:
    """Determine Arm 7 (K1024 & K2048) strictly from measured Arm 1..6 results.

    Never unconditionally adopts K8V4, Super-block, or 2D Sparse Prefill.
    """
    crit = criteria or Arm7SelectionCriteria()

    def _mean_metric(arm_id: str, field_name: str) -> float | None:
        by_len = arm_results.get(arm_id, {})
        vals = [
            float(rec[field_name])
            for rec in by_len.values()
            if isinstance(rec, Mapping) and rec.get(field_name) is not None
        ]
        return (sum(vals) / len(vals)) if vals else None

    a1_dnll = _mean_metric("arm1_hhsa_bf16_k1024", "delta_nll_vs_dense")
    a1_tpot = _mean_metric("arm1_hhsa_bf16_k1024", "tpot_ms")
    a1_ttft = _mean_metric("arm1_hhsa_bf16_k1024", "ttft_ms")
    a1_vram = _mean_metric("arm1_hhsa_bf16_k1024", "kv_cache_live_mib")

    rationale: dict[str, Any] = {}

    # 1) Adaptive K/C (Arm 2 vs Arm 1)
    a2_dnll = _mean_metric("arm2_adaptive_kc_k1024", "delta_nll_vs_dense")
    use_adaptive = False
    if a1_dnll is not None and a2_dnll is not None:
        use_adaptive = (a2_dnll - a1_dnll) <= crit.adaptive_kc_max_dnll_regression
    rationale["adaptive_kc"] = {
        "adopted": use_adaptive,
        "arm1_dnll": a1_dnll,
        "arm2_dnll": a2_dnll,
        "threshold": crit.adaptive_kc_max_dnll_regression,
    }

    # 2) INT8 Indexer Exact (Arm 3 vs Arm 1)
    a3_dnll = _mean_metric("arm3_int8_exact_k1024", "delta_nll_vs_dense")
    a3_tpot = _mean_metric("arm3_int8_exact_k1024", "tpot_ms")
    use_int8 = False
    if a1_dnll is not None and a3_dnll is not None:
        use_int8 = (a3_dnll - a1_dnll) <= crit.int8_max_dnll_regression
    rationale["int8_indexer_exact"] = {
        "adopted": use_int8,
        "arm1_dnll": a1_dnll,
        "arm3_dnll": a3_dnll,
        "arm1_tpot_ms": a1_tpot,
        "arm3_tpot_ms": a3_tpot,
        "threshold": crit.int8_max_dnll_regression,
    }

    # 3) Super-block Search (Arm 4 vs Arm 3 — isolated comparison!)
    a4_dnll = _mean_metric("arm4_superblock_k1024", "delta_nll_vs_dense")
    a4_tpot = _mean_metric("arm4_superblock_k1024", "tpot_ms")
    use_sb = False
    if use_int8 and a3_dnll is not None and a4_dnll is not None and a3_tpot is not None and a4_tpot is not None:
        dnll_ok = (a4_dnll - a3_dnll) <= crit.superblock_max_dnll_regression_vs_arm3
        speed_ok = a4_tpot < a3_tpot
        use_sb = dnll_ok and speed_ok
    rationale["superblock_search"] = {
        "adopted": use_sb,
        "arm3_dnll": a3_dnll,
        "arm4_dnll": a4_dnll,
        "arm3_tpot_ms": a3_tpot,
        "arm4_tpot_ms": a4_tpot,
        "requires_int8_and_tpot_gain": True,
    }

    # 4) KV Quantization D=256 K8V4 (Arm 5 vs Arm 1)
    a5_dnll = _mean_metric("arm5_kivi_k8v4_k1024", "delta_nll_vs_dense")
    a5_vram = _mean_metric("arm5_kivi_k8v4_k1024", "kv_cache_live_mib")
    use_k8v4 = False
    if a1_dnll is not None and a5_dnll is not None:
        dnll_ok = (a5_dnll - a1_dnll) <= crit.kivi_k8v4_max_dnll_regression
        vram_ok = (a5_vram is not None and a1_vram is not None and a5_vram < a1_vram)
        use_k8v4 = dnll_ok and vram_ok
    rationale["kv_quant_k8v4"] = {
        "adopted": use_k8v4,
        "arm1_dnll": a1_dnll,
        "arm5_dnll": a5_dnll,
        "arm1_kv_mib": a1_vram,
        "arm5_kv_mib": a5_vram,
        "threshold": crit.kivi_k8v4_max_dnll_regression,
    }

    # 5) Indexer-Driven 2D Sparse Prefill (Arm 6 vs Arm 1)
    a6_dnll = _mean_metric("arm6_sparse_prefill_k1024", "delta_nll_vs_dense")
    a6_ttft = _mean_metric("arm6_sparse_prefill_k1024", "ttft_ms")
    use_sp2d = False
    if a1_dnll is not None and a6_dnll is not None and a1_ttft is not None and a6_ttft is not None:
        dnll_ok = (a6_dnll - a1_dnll) <= crit.sparse_prefill_max_dnll_regression
        ttft_ok = a6_ttft < a1_ttft
        use_sp2d = dnll_ok and ttft_ok
    rationale["sparse_prefill_2d"] = {
        "adopted": use_sp2d,
        "arm1_dnll": a1_dnll,
        "arm6_dnll": a6_dnll,
        "arm1_ttft_ms": a1_ttft,
        "arm6_ttft_ms": a6_ttft,
        "threshold": crit.sparse_prefill_max_dnll_regression,
    }

    specs: list[AblationArmSpec] = []
    for kb in k_budgets:
        cb = kb * 4
        specs.append(
            AblationArmSpec(
                arm_id=f"arm7_best_k{kb}",
                label=f"Best Integrated (K{kb}/C{cb})",
                k_tokens=int(kb),
                c_tokens=int(cb),
                use_adaptive_kc=use_adaptive,
                use_int8_indexer=use_int8,
                use_superblock=use_sb,
                kv_quant_mode="k8v4" if use_k8v4 else "bf16",
                use_sparse_prefill_2d=use_sp2d,
                comparison_base=f"arm1_hhsa_bf16_k{kb}",
            )
        )
    return specs, rationale


def resolve_qwen35_adaptive_budgets(
    *,
    k_avg_tokens: int,
    c_tokens: int,
    seq_len: int,
    block_size: int = 4,
    use_adaptive_kc: bool = True,
) -> ResolvedAdaptiveBudgets:
    """Resolve layer-wise K/C budgets for Qwen3.5-9B-Base without hardcoding layer IDs."""
    tier = (LengthTier(max_seq_len=max(1_048_576, int(seq_len)), base_k=int(k_avg_tokens), base_c=int(c_tokens)),)
    if use_adaptive_kc:
        dw = make_deep_weighted_adaptive_policy()
        policy = AdaptiveBudgetPolicy(
            length_tiers=tier,
            depth_rules=dw.depth_rules,
            min_k=min(256, int(k_avg_tokens)),
            max_k=max(int(k_avg_tokens) * 2, 8192),
            max_c=max(int(c_tokens), 32768),
        )
    else:
        policy = AdaptiveBudgetPolicy(
            length_tiers=tier,
            depth_rules=(),
            min_k=min(256, int(k_avg_tokens)),
            max_k=max(int(k_avg_tokens), 8192),
            max_c=max(int(c_tokens), 32768),
        )
    return policy.resolve(
        full_attention_layers=QWEN35_9B_FULL_ATTN_LAYERS,
        follower_to_leader=QWEN35_9B_F2L,
        rerank_followers=QWEN35_9B_RERANK_FOLLOWERS,
        seq_len=int(seq_len),
        block_size=int(block_size),
    )


@torch.no_grad()
def build_indexer_driven_tile_mask_2d(
    q_idx: torch.Tensor,  # [H_idx, L, D_idx]
    k_idx_blocks: torch.Tensor,  # [n_blocks, D_idx]
    w_idx: torch.Tensor,  # [H_idx]
    *,
    seq_len: int,
    q_tile_size: int = 32,
    kv_tile_size: int = 32,
    block_size: int = 4,
    keep_kv_tiles_per_q_tile: int = 32,
    sink_tiles: int = 1,
    local_tiles: int = 2,
) -> torch.Tensor:
    """Build a causal 2D tile mask `[n_qt, n_kvt]` strictly from actual Indexer scores.

    Never materializes a dense `[L, L]` attention matrix (operates at tile granularity
    `[n_qt, n_kvt]` where `n_qt = ceil(L / 32)`).
    """
    device = q_idx.device
    n_qt = max(1, (int(seq_len) + q_tile_size - 1) // q_tile_size)
    n_kvt = max(1, (int(seq_len) + kv_tile_size - 1) // kv_tile_size)
    blocks_per_kv_tile = max(1, kv_tile_size // block_size)

    # Pool Q-indexer vectors per Q-tile [n_qt, H_idx, D_idx]
    pad_q = n_qt * q_tile_size - int(q_idx.shape[1])
    if pad_q > 0:
        q_padded = F.pad(q_idx, (0, 0, 0, pad_q))
    else:
        q_padded = q_idx[:, : n_qt * q_tile_size, :]
    q_tiles = q_padded.view(q_idx.shape[0], n_qt, q_tile_size, q_idx.shape[2]).mean(dim=2)
    q_tiles = q_tiles.permute(1, 0, 2).to(torch.float32)  # [n_qt, H_idx, D_idx]

    # Pool K-indexer blocks per KV-tile [n_kvt, D_idx]
    needed_blks = n_kvt * blocks_per_kv_tile
    if int(k_idx_blocks.shape[0]) < needed_blks:
        k_padded = F.pad(k_idx_blocks, (0, 0, 0, needed_blks - int(k_idx_blocks.shape[0])))
    else:
        k_padded = k_idx_blocks[:needed_blks]
    k_tiles = k_padded.view(n_kvt, blocks_per_kv_tile, k_idx_blocks.shape[1]).mean(dim=1).to(torch.float32)

    # Coarse tile score [n_qt, n_kvt] weighted by positive w_idx
    raw = torch.einsum("qhd,kd->qhk", q_tiles, k_tiles)
    tile_scores = (F.relu(raw) * w_idx.to(torch.float32).view(1, -1, 1)).sum(dim=1)  # [n_qt, n_kvt]

    q_idx_ar = torch.arange(n_qt, device=device)[:, None]
    k_idx_ar = torch.arange(n_kvt, device=device)[None, :]
    causal_ok = k_idx_ar <= q_idx_ar
    mandatory = causal_ok & (
        (k_idx_ar < int(sink_tiles)) | (k_idx_ar >= (q_idx_ar - int(local_tiles) + 1))
    )

    masked_scores = tile_scores.masked_fill(~causal_ok, float("-inf"))
    masked_scores = masked_scores.masked_fill(mandatory, float("inf"))
    k_sel = min(n_kvt, max(1, int(keep_kv_tiles_per_q_tile)))
    _, top_idx = torch.topk(masked_scores, k=k_sel, dim=-1)

    tile_mask = torch.zeros((n_qt, n_kvt), dtype=torch.bool, device=device)
    tile_mask.scatter_(1, top_idx, True)
    tile_mask = (tile_mask | mandatory) & causal_ok
    return tile_mask


class AblationProgressStore:
    """Incremental per-arm JSON persistence and resume manager."""

    def __init__(self, out_dir: Path, *, checkpoint_path: str) -> None:
        self.out_dir = Path(out_dir)
        self.arms_dir = self.out_dir / "arms"
        self.arms_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = checkpoint_path
        self.summary_path = self.out_dir / "ablation_summary.json"
        self.results: dict[str, dict[str, dict[str, Any]]] = {}
        self.arm7_rationale: dict[str, Any] | None = None

    def arm_file(self, arm_id: str, seq_len: int) -> Path:
        return self.arms_dir / f"{arm_id}_L{int(seq_len)}.json"

    def load_existing(self) -> int:
        loaded = 0
        for p in sorted(self.arms_dir.glob("*_L*.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
                arm_id = str(rec["arm_id"])
                len_key = str(int(rec["seq_len"]))
                self.results.setdefault(arm_id, {})[len_key] = rec
                loaded += 1
            except Exception:
                continue
        return loaded

    def is_completed(self, arm_id: str, seq_len: int) -> bool:
        return str(int(seq_len)) in self.results.get(arm_id, {})

    def save_arm_result(self, arm_id: str, seq_len: int, record: Mapping[str, Any]) -> None:
        len_key = str(int(seq_len))
        rec = dict(record)
        rec["arm_id"] = arm_id
        rec["seq_len"] = int(seq_len)
        self.results.setdefault(arm_id, {})[len_key] = rec
        target = self.arm_file(arm_id, seq_len)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(target)
        self.write_summary()

    def compute_isolations(self) -> dict[str, dict[str, Any]]:
        """Compute pairwise deltas isolating each technique's quality and speed/VRAM effect."""
        pairs = [
            ("sparsity_k1024_vs_dense", "arm1_hhsa_bf16_k1024", "arm0_native_dense"),
            ("adaptive_kc_vs_legacy", "arm2_adaptive_kc_k1024", "arm1_hhsa_bf16_k1024"),
            ("int8_exact_vs_legacy", "arm3_int8_exact_k1024", "arm1_hhsa_bf16_k1024"),
            ("superblock_vs_int8_exact", "arm4_superblock_k1024", "arm3_int8_exact_k1024"),
            ("kivi_k8v4_vs_legacy", "arm5_kivi_k8v4_k1024", "arm1_hhsa_bf16_k1024"),
            ("sparse_prefill_2d_vs_legacy", "arm6_sparse_prefill_k1024", "arm1_hhsa_bf16_k1024"),
            ("best_k1024_vs_legacy_k1024", "arm7_best_k1024", "arm1_hhsa_bf16_k1024"),
            ("legacy_k2048_vs_dense", "arm1_hhsa_bf16_k2048", "arm0_native_dense"),
            ("best_k2048_vs_legacy_k2048", "arm7_best_k2048", "arm1_hhsa_bf16_k2048"),
        ]
        out: dict[str, dict[str, Any]] = {}
        for name, cand_id, base_id in pairs:
            cand_map = self.results.get(cand_id, {})
            base_map = self.results.get(base_id, {})
            for len_key, cand in cand_map.items():
                if len_key not in base_map:
                    continue
                base = base_map[len_key]
                entry: dict[str, Any] = {}
                for field_name in (
                    "delta_nll_vs_dense",
                    "mean_amr",
                    "needle_acc",
                    "ttft_ms",
                    "tpot_ms",
                    "peak_vram_mib",
                    "kv_cache_live_mib",
                ):
                    cv = cand.get(field_name)
                    bv = base.get(field_name)
                    if cv is not None and bv is not None:
                        entry[f"diff_{field_name}"] = round(float(cv) - float(bv), 6)
                out.setdefault(len_key, {})[name] = entry
        return out

    def write_summary(self) -> Path:
        payload = {
            "schema_version": "1.0",
            "purpose": "phase8b_16k_32k_dev_ablation_selection",
            "dev_selection_only": True,
            "formal_gate_passed": False,
            "sealed_test_untouched": True,
            "additional_distillation_applied": False,
            "checkpoint": self.checkpoint_path,
            "excluded_host_inapplicable_features": list(EXCLUDED_HOST_INAPPLICABLE_FEATURES),
            "arm7_selection_rationale": self.arm7_rationale,
            "results_by_arm": self.results,
            "isolated_contributions_by_length": self.compute_isolations(),
        }
        tmp = self.summary_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.summary_path)
        return self.summary_path


class Phase8BAblationAttentionBackend:
    """Unified attention backend for Phase 8B 16K/32K staged ablation on Qwen3.5-9B-Base.

    Supports:
      - Dense SDPA vs real Indexer-driven 2D Block-Sparse Prefill (`triton_block_sparse_prefill_2d`)
      - Uniform vs Adaptive K/C (`ResolvedAdaptiveBudgets`)
      - BF16 Indexer vs INT8 TC Indexer (`StaticPrePaddedInt8KeyCache`, `selection_mode="exact"`)
      - Optional Super-Block 2-stage search (`SuperBlockStaticGraphRuntime`) on top of INT8 Exact
      - Optional D=256 GQA KIVI K8V4 (`HybridKiviStaticCache`)
    """

    def __init__(
        self,
        *,
        arm: AblationArmSpec,
        indexer_bank: Any,
        budgets: ResolvedAdaptiveBudgets,
        max_seq_len: int,
        block_size: int = 4,
        d_idx: int = 128,
        h_idx: int = 4,
        mandatory_sink_blocks: int = 4,
        device: torch.device | str = "cpu",
    ) -> None:
        self.arm = arm
        self.indexer_bank = indexer_bank
        self.budgets = budgets
        self.max_seq_len = int(max_seq_len)
        self.block_size = int(block_size)
        self.max_blocks = max(1, (int(max_seq_len) + self.block_size - 1) // self.block_size)
        self.d_idx = int(d_idx)
        self.h_idx = int(h_idx)
        self.mandatory_sink_blocks = int(mandatory_sink_blocks)
        self.device = torch.device(device)
        self.leaders = sorted(set(QWEN35_9B_F2L.values()) | {3})

        self.k_idx_bufs: dict[int, torch.Tensor] = {
            lid: torch.zeros((self.max_blocks, self.d_idx), dtype=torch.float32, device=self.device)
            for lid in QWEN35_9B_FULL_ATTN_LAYERS
        }
        self._n_blocks: dict[int, int] = {lid: 0 for lid in QWEN35_9B_FULL_ATTN_LAYERS}
        self._pending_raw: dict[int, torch.Tensor] = {
            lid: torch.zeros((1, 1, self.block_size, self.d_idx), dtype=torch.float32, device=self.device)
            for lid in QWEN35_9B_FULL_ATTN_LAYERS
        }
        self._pending_pos: dict[int, torch.Tensor] = {
            lid: torch.zeros((1, self.block_size), dtype=torch.long, device=self.device)
            for lid in QWEN35_9B_FULL_ATTN_LAYERS
        }
        self._pending_cnt: dict[int, int] = {lid: 0 for lid in QWEN35_9B_FULL_ATTN_LAYERS}

        self.leader_pool_bufs: dict[int, torch.Tensor] = {
            lid: torch.full(
                (1, 1, max(1, budgets.c_per_leader[lid] // self.block_size)),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
            for lid in self.leaders
        }
        self.layer_token_bufs: dict[int, torch.Tensor] = {
            lid: torch.full((budgets.k_per_layer[lid],), -1, dtype=torch.int32, device=self.device)
            for lid in QWEN35_9B_FULL_ATTN_LAYERS
        }

        self.int8_caches: dict[int, StaticPrePaddedInt8KeyCache] = {}
        if arm.use_int8_indexer:
            for lid in self.leaders:
                self.int8_caches[lid] = StaticPrePaddedInt8KeyCache(
                    max_blocks=self.max_blocks,
                    h_idx=self.h_idx,
                    d_idx=self.d_idx,
                    token_budget=budgets.k_per_layer[lid],
                    device=self.device,
                )

        self.superblock_runtime: SuperBlockStaticGraphRuntime | None = None
        if arm.use_superblock:
            l2l = {lid: QWEN35_9B_F2L.get(lid, lid) for lid in QWEN35_9B_FULL_ATTN_LAYERS}
            self.superblock_runtime = SuperBlockStaticGraphRuntime(
                policy=make_deep_weighted_adaptive_policy(),
                total_layers=32,
                leader_layers=self.leaders,
                leader_for_layer=l2l,
                max_blocks=self.max_blocks,
                d_idx=self.d_idx,
                sb_config=SuperBlockConfig(),
                block_size=self.block_size,
                max_token_budget=budgets.max_k,
                device=self.device,
                dtype=torch.float32,
            )

        self.prefill_sparsity_pcts: list[float] = []

    def reset_state(self) -> None:
        for lid in QWEN35_9B_FULL_ATTN_LAYERS:
            self.k_idx_bufs[lid].zero_()
            self._n_blocks[lid] = 0
            self._pending_cnt[lid] = 0
        self.prefill_sparsity_pcts.clear()

    def _finalize_blocks(self, idx_mod: Any, raw_blocks: torch.Tensor, start_pos: torch.Tensor) -> torch.Tensor:
        from hhsa.core.indexer import apply_rope_from_positions, rms_normalize_no_weight

        blk = raw_blocks.to(torch.float32)
        if getattr(idx_mod.config, "pre_pool_k_norm", False):
            blk = rms_normalize_no_weight(blk, eps=idx_mod.config.rms_norm_eps)
        pooled = blk.mean(dim=3)
        normed = idx_mod.k_norm(pooled) if idx_mod.k_norm is not None else pooled
        roped = apply_rope_from_positions(
            normed, start_pos, idx_mod.config.rope_theta, rotary_dim=idx_mod.config.rotary_dim
        )
        return roped.squeeze(0).squeeze(0).detach()

    @torch.no_grad()
    def __call__(self, inputs: Any, query_chunk_size: int | None = None, observer: Any = None) -> Any:
        from hhsa.core.contracts import AttentionOutput
        from hhsa.kernels.triton_fused_selection import (
            direct_expand_block_slots_to_tokens,
            fused_follower_rerank_select_expand,
            fused_leader_score_select_expand,
        )

        lid = int(inputs.layer_idx)
        q, k, v = inputs.query, inputs.key, inputs.value
        tq = int(q.shape[2])
        idx_mod = self.indexer_bank.layers[str(lid)]
        q_idx = idx_mod.project_q(inputs.hidden_states, inputs.query_positions)
        w_raw = idx_mod.project_w(inputs.hidden_states)
        w_vec = (
            w_raw[0, :, 0].to(torch.float32)
            if w_raw is not None
            else torch.ones((self.h_idx,), dtype=torch.float32, device=q.device)
        )
        raw_k = idx_mod.project_k_raw(inputs.hidden_states)
        r = self.block_size

        if tq > 1:
            n_blks = min(self.max_blocks, tq // r)
            used = n_blks * r
            if n_blks > 0:
                blk_view = raw_k[:, :, :used, :].view(1, 1, n_blks, r, self.d_idx)
                bpos = inputs.query_positions[:, 0:used:r]
                k_blks = self._finalize_blocks(idx_mod, blk_view, bpos)
                self.k_idx_bufs[lid][:n_blks].copy_(k_blks)
            self._n_blocks[lid] = n_blks
            rem = tq - used
            if rem > 0:
                self._pending_raw[lid][:, :, :rem, :].copy_(raw_k[:, :, used:tq, :].to(torch.float32))
                self._pending_pos[lid][:, :rem].copy_(inputs.query_positions[:, used:tq])
            self._pending_cnt[lid] = rem

            if lid in self.int8_caches and n_blks > 0:
                self.int8_caches[lid].prefill_from_float(self.k_idx_bufs[lid][:n_blks])
            if self.superblock_runtime is not None and lid in self.leaders and n_blks > 0:
                self.superblock_runtime.prefill_superblocks(lid, self.k_idx_bufs[lid][:n_blks], n_blocks=n_blks)

            if self.arm.use_sparse_prefill_2d and n_blks > 0:
                tile_mask = build_indexer_driven_tile_mask_2d(
                    q_idx[0],
                    self.k_idx_bufs[lid][:n_blks],
                    w_vec,
                    seq_len=tq,
                )
                schedule: BlockSparseSchedule2D = build_block_sparse_schedule_2d(tile_mask, seq_len=tq)
                out_pf, pf_stats = triton_block_sparse_prefill_2d(
                    q, k, v, schedule, scaling=float(inputs.scaling), use_triton=q.is_cuda
                )
                self.prefill_sparsity_pcts.append(float(pf_stats["tile_sparsity_pct"]))
                return AttentionOutput(output=out_pf.to(q.dtype), selected_positions=None, diagnostics=pf_stats)

            # Dense SDPA prefill
            n_rep = int(q.shape[1]) // int(k.shape[1])
            k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
            v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
            out_pf = F.scaled_dot_product_attention(
                q, k_exp, v_exp, is_causal=True, scale=float(inputs.scaling)
            )
            return AttentionOutput(output=out_pf, selected_positions=None, diagnostics={"mode": "dense_sdpa"})

        # Decode step (tq == 1)
        pc = self._pending_cnt[lid]
        self._pending_raw[lid][:, :, pc : pc + 1, :].copy_(raw_k.to(torch.float32))
        self._pending_pos[lid][:, pc : pc + 1].copy_(inputs.query_positions)
        pc += 1
        if pc == r:
            nb = self._n_blocks[lid]
            if nb < self.max_blocks:
                k_blk = self._finalize_blocks(
                    idx_mod,
                    self._pending_raw[lid].view(1, 1, 1, r, self.d_idx),
                    self._pending_pos[lid][:, 0:1],
                )
                self.k_idx_bufs[lid][nb : nb + 1].copy_(k_blk)
                self._n_blocks[lid] = nb + 1
            pc = 0
        self._pending_cnt[lid] = pc

        q_pos_buf = inputs.query_positions[0, -1:].to(torch.int64)
        k_tokens = self.budgets.k_per_layer[lid]
        k_blocks = max(1, k_tokens // r)

        if lid in self.leader_pool_bufs:
            c_tokens = self.budgets.c_per_leader[lid]
            c_blocks = max(k_blocks, c_tokens // r)
            if self.superblock_runtime is not None:
                sb_out = self.superblock_runtime.select_for_leader(
                    leader_layer=lid,
                    resolved=self.budgets,
                    q_idx=q_idx[0, :, 0, :].to(torch.float32),
                    w_idx=w_vec,
                    k_blk_buf=self.k_idx_bufs[lid],
                    q_pos_buf=q_pos_buf,
                    mandatory_sink_blocks=self.mandatory_sink_blocks,
                    selection_mode="exact",
                    use_triton=q.is_cuda,
                )
                self.leader_pool_bufs[lid].copy_(sb_out.pool_block_slots)
                self.layer_token_bufs[lid].copy_(sb_out.token_slots.flatten())
            elif lid in self.int8_caches:
                sel_out, _ = fused_int8_tc_indexer_select(
                    q_idx=q_idx[0, :, 0, :].to(torch.float32),
                    w_idx=w_vec,
                    k_i8=None,
                    k_scale=None,
                    q_pos_buf=q_pos_buf,
                    k_blocks=k_blocks,
                    c_blocks=c_blocks,
                    token_budget=k_tokens,
                    block_size=r,
                    mandatory_sink_blocks=self.mandatory_sink_blocks,
                    selection_mode="exact",
                    pre_padded_cache=self.int8_caches[lid],
                    use_triton=q.is_cuda,
                )
                self.leader_pool_bufs[lid].copy_(sel_out.pool_block_slots)
                self.layer_token_bufs[lid].copy_(sel_out.token_slots.flatten())
            else:
                # BF16 Exact Selection (Mode E)
                sel_out = fused_leader_score_select_expand(
                    q_idx=q_idx[:, :, 0:1, :].to(torch.float32),
                    k_idx=self.k_idx_bufs[lid].view(1, 1, self.max_blocks, self.d_idx),
                    w_idx=w_vec.view(1, self.h_idx, 1),
                    q_pos=q_pos_buf,
                    block_size=r,
                    token_budget=k_tokens,
                    candidate_budget=c_tokens,
                    mandatory_sink_blocks=self.mandatory_sink_blocks,
                    enforce_sink_in_sel=True,
                    token_buf=self.layer_token_bufs[lid],
                )
                self.leader_pool_bufs[lid].copy_(sel_out.pool_block_slots)
        else:
            ldr = QWEN35_9B_F2L[lid]
            pool_buf = self.leader_pool_bufs[ldr]
            if lid in QWEN35_9B_RERANK_FOLLOWERS:
                sel_out = fused_follower_rerank_select_expand(
                    q_idx=q_idx[:, :, 0:1, :].to(torch.float32),
                    k_idx=self.k_idx_bufs[lid].view(1, 1, self.max_blocks, self.d_idx),
                    w_idx=w_vec.view(1, self.h_idx, 1),
                    pool_block_slots=pool_buf,
                    q_pos=q_pos_buf,
                    block_size=r,
                    token_budget=k_tokens,
                    mandatory_sink_blocks=self.mandatory_sink_blocks,
                    enforce_sink_in_sel=True,
                    token_buf=self.layer_token_bufs[lid],
                )
            else:
                direct_expand_block_slots_to_tokens(
                    pool_buf.view(-1)[:k_blocks].contiguous(),
                    q_pos_buf,
                    token_budget=k_tokens,
                    block_size=r,
                    out_tokens=self.layer_token_bufs[lid],
                )

        slots_l = self.layer_token_bufs[lid].to(torch.long)
        if q.is_cuda:
            from hhsa.kernels.triton_sparse import triton_available, triton_sparse_attention

            if triton_available():
                out_dec = triton_sparse_attention(
                    q, k, v, slots_l.view(1, 1, -1), scaling=float(inputs.scaling)
                )
                return AttentionOutput(output=out_dec.to(q.dtype), selected_positions=slots_l.view(1, 1, -1))

        n_rep = int(q.shape[1]) // int(k.shape[1])
        valid = slots_l >= 0
        k_sel = k.index_select(2, slots_l.clamp(min=0))
        v_sel = v.index_select(2, slots_l.clamp(min=0))
        if n_rep > 1:
            k_sel = k_sel.repeat_interleave(n_rep, dim=1)
            v_sel = v_sel.repeat_interleave(n_rep, dim=1)
        sc = torch.matmul(q.to(torch.float32), k_sel.to(torch.float32).transpose(-1, -2)) * float(inputs.scaling)
        sc = sc.masked_fill(~valid.view(1, 1, 1, -1), float("-inf"))
        out_dec = torch.matmul(torch.softmax(sc, dim=-1).to(q.dtype), v_sel)
        return AttentionOutput(output=out_dec, selected_positions=slots_l.view(1, 1, -1))


def _build_needle_prompt(tokenizer: Any, seq_len: int, passkey: str = "749281") -> tuple[list[int], str]:
    filler = (
        "In large-scale distributed systems, memory bandwidth governs decode latency "
        "once KV caches exceed tens of megabytes. "
    )
    needle = f"The secret verification passkey for this session is {passkey}. Remember {passkey}. "
    query = "\n\nQuestion: What is the secret verification passkey?\nAnswer: The passkey is"
    q_ids = tokenizer.encode(query, add_special_tokens=False)
    n_ids = tokenizer.encode(needle, add_special_tokens=False)
    f_ids = tokenizer.encode(filler, add_special_tokens=False)
    target_prefix = max(64, int(seq_len) - len(q_ids))
    half = target_prefix // 2
    prefix_ids: list[int] = []
    while len(prefix_ids) < half:
        prefix_ids.extend(f_ids)
    prefix_ids = prefix_ids[:half] + n_ids
    while len(prefix_ids) < target_prefix:
        prefix_ids.extend(f_ids)
    prefix_ids = prefix_ids[:target_prefix]
    return prefix_ids + q_ids, passkey


def evaluate_ablation_suite(args: argparse.Namespace) -> dict[str, Any]:
    """Run the 16K/32K staged ablation suite on GPU with incremental persistence & resume."""
    from transformers import AutoModelForImageTextToText, AutoTokenizer, StaticCache

    from hhsa.adapters.hybrid import Qwen35Adapter
    from hhsa.cache.hybrid_kivi_static_cache import make_hybrid_kivi_static_cache_for_mode
    from hhsa.cache.hybrid_static_graph import StaticFusedSparseBackend
    from hhsa.core.indexer import IndexerBank
    from hhsa.eval.s1_stage_b_optimized import (
        AuditedFullModelGraphRunner,
        StaticDenseTritonGraphBackend,
        _log,
        _measure_static_cache_mib,
    )
    from hhsa.eval.s2_long_quality_eval import load_split_documents
    from hhsa.utils.device import synchronize

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    store = AblationProgressStore(out_dir, checkpoint_path=str(args.checkpoint))
    if args.resume:
        loaded = store.load_existing()
        _log(f"Loaded {loaded} completed (arm, seq_len) records from {out_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path(args.model_root) / "Qwen3.5-9B-Base"
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        device_map="cuda" if device.type == "cuda" else "cpu",
        trust_remote_code=True,
    )
    model.eval()

    bank = IndexerBank.from_pretrained(str(args.checkpoint), map_location=device)
    bank.eval()
    adapter = Qwen35Adapter.from_model(model)
    cache_arg = adapter.cache_argument_name

    lengths = [int(x) for x in args.lengths]
    max_len = max(lengths) + int(args.gen_tokens) + 16
    docs = load_split_documents(
        corpus_dir=Path(args.corpus_dir),
        split="dev",
        tokenizer=tokenizer,
        seq_len=max(lengths),
        n_books=int(args.n_books),
        eval_tokens=int(args.nll_eval_tokens),
    )

    base_arms = build_base_ablation_arms()
    if args.arms:
        wanted = set(args.arms)
        base_arms = [a for a in base_arms if a.arm_id in wanted]

    dense_nll_cache: dict[tuple[int, str], float] = {}

    def _run_arm_for_length(arm: AblationArmSpec, seq_len: int) -> dict[str, Any]:
        torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
        budgets = resolve_qwen35_adaptive_budgets(
            k_avg_tokens=max(256, arm.k_tokens or 1024),
            c_tokens=max(1024, arm.c_tokens or 4096),
            seq_len=seq_len,
            use_adaptive_kc=arm.use_adaptive_kc,
        )

        # Build backend + cache
        if arm.is_dense:
            backend: Any = StaticDenseTritonGraphBackend()
            cache: Any = StaticCache(
                config=model.config, max_batch_size=1, max_cache_len=seq_len + int(args.gen_tokens) + 8,
                device=device, dtype=torch.bfloat16,
            )
        elif arm.kv_quant_mode == "k8v4":
            cache = make_hybrid_kivi_static_cache_for_mode(
                model.config,
                max_cache_len=seq_len + int(args.gen_tokens) + 8,
                quant_mode="k8v4",
                device=device,
                dtype=torch.bfloat16,
            )
            backend = StaticFusedSparseBackend(
                indexer_bank=bank,
                full_attn_layers=list(QWEN35_9B_FULL_ATTN_LAYERS),
                follower_to_leader=dict(QWEN35_9B_F2L),
                rerank_followers=tuple(QWEN35_9B_RERANK_FOLLOWERS),
                k_tokens=arm.k_tokens,
                c_tokens=arm.c_tokens,
                max_cache_len=seq_len + int(args.gen_tokens) + 8,
                device=device,
            )
        else:
            cache = StaticCache(
                config=model.config, max_batch_size=1, max_cache_len=seq_len + int(args.gen_tokens) + 8,
                device=device, dtype=torch.bfloat16,
            )
            backend = Phase8BAblationAttentionBackend(
                arm=arm,
                indexer_bank=bank,
                budgets=budgets,
                max_seq_len=seq_len + int(args.gen_tokens) + 8,
                device=device,
            )

        # 1) PG-19 paired NLL
        book_nlls: list[float] = []
        book_deltas: list[float] = []
        per_book_nll: dict[str, float] = {}
        with adapter.use_backend(backend):
            for sample in docs:
                doc_id = str(sample.metadata["doc_id"])
                prompt_ids = sample.prompt_ids[:seq_len]
                cont_ids = sample.eval_continuation_ids[: int(args.nll_eval_tokens)]
                if hasattr(backend, "reset_state"):
                    backend.reset_state()
                if hasattr(cache, "reset"):
                    cache.reset()
                inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                out = model(input_ids=inp, **{cache_arg: cache}, use_cache=True)
                nll_sum = 0.0
                next_logits = out.logits[:, -1, :]
                for tid in cont_ids:
                    lp = F.log_softmax(next_logits.to(torch.float32), dim=-1)
                    nll_sum += float(-lp[0, int(tid)].item())
                    step_in = torch.tensor([[int(tid)]], dtype=torch.long, device=device)
                    out = model(input_ids=step_in, **{cache_arg: cache}, use_cache=True)
                    next_logits = out.logits[:, -1, :]
                mean_nll = nll_sum / max(1, len(cont_ids))
                book_nlls.append(mean_nll)
                per_book_nll[doc_id] = round(mean_nll, 6)
                if arm.is_dense:
                    dense_nll_cache[(seq_len, doc_id)] = mean_nll
                    book_deltas.append(0.0)
                elif (seq_len, doc_id) in dense_nll_cache:
                    book_deltas.append(mean_nll - dense_nll_cache[(seq_len, doc_id)])

        # 2) Needle Retrieval
        needle_ids, passkey = _build_needle_prompt(tokenizer, seq_len)
        if hasattr(backend, "reset_state"):
            backend.reset_state()
        if hasattr(cache, "reset"):
            cache.reset()
        with adapter.use_backend(backend):
            inp_n = torch.tensor([needle_ids], dtype=torch.long, device=device)
            out_n = model(input_ids=inp_n, **{cache_arg: cache}, use_cache=True)
            gen_ids: list[int] = []
            nxt = int(out_n.logits[:, -1, :].argmax(dim=-1).item())
            for _ in range(16):
                gen_ids.append(nxt)
                step_n = torch.tensor([[nxt]], dtype=torch.long, device=device)
                out_n = model(input_ids=step_n, **{cache_arg: cache}, use_cache=True)
                nxt = int(out_n.logits[:, -1, :].argmax(dim=-1).item())
        needle_ok = passkey in tokenizer.decode(gen_ids, skip_special_tokens=True)

        # 3) TTFT, TPOT (CUDA Graph), Peak VRAM
        ttft_samples: list[float] = []
        tpot_samples: list[float] = []
        runner = AuditedFullModelGraphRunner(model, cache, cache_arg=cache_arg, device=device)
        with adapter.use_backend(backend):
            for _rep in range(int(args.speed_repeats)):
                if hasattr(backend, "reset_state"):
                    backend.reset_state()
                if hasattr(cache, "reset"):
                    cache.reset()
                synchronize(device)
                t_pf0 = time.perf_counter()
                runner.prefill(inp_n)
                synchronize(device)
                ttft_samples.append((time.perf_counter() - t_pf0) * 1000.0)
                runner.capture_if_needed(seq_len)
                synchronize(device)
                t_dec0 = time.perf_counter()
                for _step in range(int(args.gen_tokens)):
                    runner.step_replay()
                synchronize(device)
                tpot_samples.append(((time.perf_counter() - t_dec0) * 1000.0) / max(1, int(args.gen_tokens)))

        peak_vram_mib = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )
        cache_mem = _measure_static_cache_mib(cache)
        mean_nll_val = sum(book_nlls) / max(1, len(book_nlls))
        delta_val = (sum(book_deltas) / len(book_deltas)) if book_deltas else None
        rec = {
            "arm_id": arm.arm_id,
            "label": arm.label,
            "seq_len": seq_len,
            "k_tokens": arm.k_tokens,
            "c_tokens": arm.c_tokens,
            "mean_nll": round(mean_nll_val, 6),
            "per_book_nll": per_book_nll,
            "delta_nll_vs_dense": round(delta_val, 6) if delta_val is not None else None,
            "needle_acc": 1.0 if needle_ok else 0.0,
            "ttft_ms": round(statistics.median(ttft_samples), 3),
            "tpot_ms": round(statistics.median(tpot_samples), 4),
            "peak_vram_mib": round(peak_vram_mib, 2),
            "kv_cache_live_mib": round(float(cache_mem.get("kv_cache_live_mib", 0.0)), 2),
            "prefill_tile_sparsity_pct": (
                round(sum(backend.prefill_sparsity_pcts) / len(backend.prefill_sparsity_pcts), 2)
                if getattr(backend, "prefill_sparsity_pcts", None)
                else 0.0
            ),
        }
        del cache, backend, runner
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return rec

    for seq_len in lengths:
        for arm in base_arms:
            if store.is_completed(arm.arm_id, seq_len):
                if arm.is_dense:
                    prev = store.results[arm.arm_id][str(seq_len)]
                    for did, val in (prev.get("per_book_nll") or {}).items():
                        dense_nll_cache[(seq_len, str(did))] = float(val)
                _log(f"Skip completed {arm.arm_id} @ L={seq_len}")
                continue
            if (time.perf_counter() - t0) >= float(args.max_wall_s):
                _log(f"Stopping before max_wall_s={args.max_wall_s}s; partial progress saved.")
                store.write_summary()
                return json.loads(store.summary_path.read_text(encoding="utf-8"))
            rec = _run_arm_for_length(arm, seq_len)
            store.save_arm_result(arm.arm_id, seq_len, rec)

    # Dynamically select Arm 7 (K1024 & K2048) from Arm 1..6 results
    arm7_specs, rationale = select_arm7_configuration(store.results)
    store.arm7_rationale = rationale
    store.write_summary()
    for seq_len in lengths:
        for arm7 in arm7_specs:
            if store.is_completed(arm7.arm_id, seq_len):
                continue
            if (time.perf_counter() - t0) >= float(args.max_wall_s):
                store.write_summary()
                return json.loads(store.summary_path.read_text(encoding="utf-8"))
            rec = _run_arm_for_length(arm7, seq_len)
            store.save_arm_result(arm7.arm_id, seq_len, rec)

    return json.loads(store.summary_path.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-root", default="/vol/models")
    parser.add_argument("--corpus-dir", default="/vol/data/pg19_long_v1")
    parser.add_argument("--checkpoint", default=DEFAULT_ARM3_STAGE0_CHECKPOINT)
    parser.add_argument("--lengths", nargs="+", type=int, default=[16384, 32768])
    parser.add_argument("--n-books", type=int, default=2)
    parser.add_argument("--nll-eval-tokens", type=int, default=32)
    parser.add_argument("--gen-tokens", type=int, default=32)
    parser.add_argument("--speed-repeats", type=int, default=3)
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--max-wall-s", type=float, default=260.0)
    args = parser.parse_args(argv)
    evaluate_ablation_suite(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
