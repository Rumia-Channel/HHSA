"""Request AA §12 — Portable External Training Package for Independently Rented GPU Infrastructure.

Encapsulates model-agnostic frozen-backbone loading, architecture discovery, configurable
Indexer factory (mean / mean_plus_dispersion / directional_extrema / QSA-ReLU), unified
7-teacher selection (strict `<` or QSA complete-block causal masking), EOS packing +
6-stage `HierarchicalSampler`, recall-grid integration, 5 configurable length schedules,
exact P0-2 fail-closed checkpoint resume, and explicitly labeled UNMEASURED cost/memory estimates
for low-cost feasibility, medium-scale research, and production 256K external runs.

NOTE: Production 256K configs are NOT executed in Request AA; all cost/VRAM estimates below
are labeled `unmeasured_estimate=True` until directly measured on target external hardware.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExternalTrainingSpec:
    profile_name: str
    description: str
    frozen_backbone: bool = True
    target_model_repo: str = "google/gemma-4-12B-it-qat-q4_0-unquantized"
    target_model_revision: str = "b6ed86275a6a5735884e208bfed95b445a684ca2"
    indexer_representation: str = "mean_plus_dispersion"  # mean | mean_plus_dispersion | directional_extrema
    indexer_d_idx: int = 128
    block_size: int = 4
    qk_rmsnorm: bool = True
    causal_mode: str = "qsa_complete_block"  # strict_prior_block | qsa_complete_block
    teacher_stage_a: str = "T_QSA_headsum_blkmax"
    teacher_stage_b: str = "T_recall_evidence_plus_decoy_margin"
    teacher_stage_c: str = "T2_block_loo_plus_T_exchange"
    length_schedule: str = "C_mixed_length"
    lengths: tuple[int, ...] = (4096, 8192, 16384, 32768)
    optimizer: str = "AdamW"
    lr: float = 3e-4
    grad_accum: int = 4
    mixed_precision: str = "bf16"
    total_steps: int = 400
    sampled_queries_per_doc: int = 64
    corpus_layers: tuple[str, ...] = ("train_corpus_v3", "train_corpus_v3_1", "train_corpus_v4", "train_corpus_v4_1", "corpus_v5")
    use_hierarchical_sampler: bool = True
    use_eos_packing_modes: tuple[str, ...] = ("P0_continuous_eos", "P3_natural_continuous")
    cal_val_sources: tuple[str, ...] = ("calibration_corpus_v4/cal_val.jsonl.gz", "calibration_corpus_v4_1/cal_val.jsonl.gz")
    sealed_test_prohibited: bool = True
    multi_gpu_strategy: str = "single_gpu_1xH100"
    # Explicitly labeled UNMEASURED estimates!
    unmeasured_estimate: bool = True
    est_gpu_hours: float = 0.0
    est_peak_vram_gib: float = 0.0
    est_external_cost_usd_h100: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_three_tier_external_specs() -> dict[str, ExternalTrainingSpec]:
    return {
        "low_cost_feasibility": ExternalTrainingSpec(
            profile_name="low_cost_feasibility",
            description="Rapid feasibility & ablation discrimination (teacher/representation/schedule) at 8K-32K.",
            lengths=(8192, 16384, 32768),
            total_steps=300,
            sampled_queries_per_doc=48,
            multi_gpu_strategy="single_gpu_1xH100_80GB",
            est_gpu_hours=0.5,
            est_peak_vram_gib=34.0,
            est_external_cost_usd_h100=2.40,
            notes="UNMEASURED ESTIMATE based on Phase E 4K-32K 400-step timing (5.8 min on 1x H100).",
        ),
        "medium_research": ExternalTrainingSpec(
            profile_name="medium_research",
            description="Multi-stage (Stage A Dense KL -> Stage B Recall Grid -> Stage C Balanced V4/V4.1) up to 64K across 2 backbones.",
            lengths=(8192, 16384, 32768, 65536),
            total_steps=1600,
            sampled_queries_per_doc=64,
            multi_gpu_strategy="single_gpu_1xH100_or_2xH100_DDP_indexer",
            est_gpu_hours=4.5,
            est_peak_vram_gib=46.0,
            est_external_cost_usd_h100=21.30,
            notes="UNMEASURED ESTIMATE. Frozen backbone enables zero backbone optimizer state; DDP syncs only ~31MB Indexer gradients.",
        ),
        "production_256k": ExternalTrainingSpec(
            profile_name="production_256k",
            description="Full production-scale 256K Indexer training (direct 256K vs progressive ablation, Stage A-D, full V3-V5 + recall_grid).",
            length_schedule="B_direct_final_length",
            lengths=(32768, 65536, 131072, 262144),
            total_steps=4000,
            sampled_queries_per_doc=128,
            multi_gpu_strategy="4xH100_or_8xH100_DDP_with_disk_backed_chunked_teacher",
            est_gpu_hours=36.0,
            est_peak_vram_gib=68.0,
            est_external_cost_usd_h100=170.00,
            notes="UNMEASURED ESTIMATE. Requires streaming chunked teacher extraction (kv_chunk_size=1024) + CPU disk-backed supervision cache.",
        ),
    }


def export_external_training_configs(out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_three_tier_external_specs()
    paths: dict[str, str] = {}
    for name, sp in specs.items():
        p = out_dir / f"{name}.json"
        p.write_text(json.dumps(sp.to_dict(), indent=2) + "\n")
        paths[name] = str(p)
    return paths
