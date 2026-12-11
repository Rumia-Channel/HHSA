"""Directive Section 5.1 stage-breakdown profiler for HHSA model-level latency.

``python -m hhsa.eval.profile_stages`` measures the ten-stage latency breakdown
required by the HHSA Directive Section 5.1 and derives the Amdahl upper bound
from the *measured* share of wall time spent inside the HHSA attention path.
It compares three arms through a real host backbone:

* ``dense_sdpa``      - unmodified host model with SDPA attention
* ``hhsa_dense_mask`` - HHSA backend materialised with the dense-mask reference
* ``hhsa_triton``     - HHSA backend with the Triton gather kernel (CUDA only)

``mode`` selects the HHSA backend family (``qsa``, ``hierarchical`` or
``phase5``).  ``--follower-mode`` and ``--reuse-layers`` configure the Phase 5
``p5_selective_reuse_g4`` style follower schedule.

Accounting contract
-------------------
The additive stages are::

    backbone_qkv_o_ms + backbone_ffn_non_attn_ms + main_kv_cache_update_ms
    + hhsa_attention_total_ms + lm_head_and_other_ms == wall_total_ms

They are composed from three measured scopes (decoder layer, attention module,
HHSA backend) plus exclusive HHSA sub-stage timers.  For the Dense arm there is
no HHSA backend, so the host attention core is part of ``backbone_qkv_o_ms``
(that stage is the attention-module total minus the cache update).  For HHSA
arms ``backbone_qkv_o_ms`` is the attention-module total minus the cache update
and the HHSA backend; it therefore contains Q/K/V/O projections, RoPE, mask
construction and other pre/post attention glue.  ``backbone_ffn_non_attn_ms``
is the decoder-layer total minus the attention-module total; on hybrid hosts it
consequently includes GDN / short-conv mixers, norms, residuals and MLP blocks.
``lm_head_and_other_ms`` is the residual model-level time (embedding, final
norm, LM head, sampling, and unobserved launch gaps).

HHSA sub-stages are inclusive high-level timers (Indexer projection + cache,
Indexer scoring + selection, CandidateCache operations, core attention kernel).
They are exclusive of each other and are reported separately from the additive
stages; ``hhsa_backend_other_ms`` is the backend remainder.

GPU timing uses ``torch.cuda.Event`` pairs when ``device.type == "cuda"`` (this
also covers ROCm, where HIP is exposed through ``torch.cuda``).  Wall time is
always measured with ``time.perf_counter`` around a device synchronize, so
``estimated_host_sync_overhead_ms`` is reported separately.  On CPU the GPU
event total is ``null`` and no host/device sync overhead exists.
"""

from __future__ import annotations

import argparse
import functools
import gc
import math
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, DynamicCache

from hhsa.adapters.base import BaseModelAdapter
from hhsa.cache.candidate_cache import CandidateCache
from hhsa.core import hierarchical_indexer as _hierarchical
from hhsa.core import indexer as _indexer
from hhsa.core import phase5_reuse as _phase5
from hhsa.core import sparse_attention as _sparse
from hhsa.core.hierarchical_indexer import (
    HierarchicalConfig,
    HierarchicalSparseAttentionBackend,
)
from hhsa.core.indexer import IndexerBank, IndexerConfig
from hhsa.core.phase5_reuse import Phase5Config, Phase5ReuseBackend
from hhsa.core.sparse_attention import IndexedSparseAttentionBackend
from hhsa.eval.e2e_benchmark import cache_forward_kwargs, language_model_config
from hhsa.eval.phase7_portability import HOSTS
from hhsa.kernels.triton_sparse import triton_available
from hhsa.training.host_loading import load_host_backbone
from hhsa.utils.device import (
    empty_cache,
    get_device,
    get_environment_info,
    set_seed,
    synchronize,
)
from hhsa.utils.run_log import save_json

DEFAULT_LENGTHS = (2048, 4096, 8192, 16384)
DEFAULT_DECODE_STEPS = 1
DEFAULT_WARMUP = 1
DEFAULT_REPEATS = 3
DEFAULT_QUERY_CHUNK_SIZE = 256
DEFAULT_TOKEN_BUDGET = 512
DEFAULT_CANDIDATE_BUDGET = 2048
DEFAULT_BLOCK_SIZE = 4
DEFAULT_GROUP_SIZE = 4
DEFAULT_MANDATORY_SINK_BLOCKS = 1
DEFAULT_MODEL_REPO = "Qwen/Qwen3-0.6B-Base"
# Phase 0 pinned revision; an explicit --revision may override it for other hosts.
DEFAULT_MODEL_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"

SPARSE_MODES = ("qsa", "hierarchical", "phase5")
FOLLOWER_MODES = ("reuse", "reindex")
# Wave 1 Step 1c opt-in hybrid runtime (K-1) and BF16 Indexer inference (J3-BF16).
PREFILL_MODES = ("sparse", "dense_sdpa")
INDEXER_DTYPES = ("float32", "bfloat16")
INDEXER_TORCH_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
DENSE_ARM = "dense_sdpa"
DENSE_MASK_ARM = "hhsa_dense_mask"
TRITON_ARM = "hhsa_triton"

STAGE_KEYS = (
    "backbone_qkv_o_ms",
    "backbone_ffn_non_attn_ms",
    "main_kv_cache_update_ms",
    "hhsa_attention_total_ms",
    "indexer_proj_and_cache_ms",
    "indexer_score_and_select_ms",
    "candidate_cache_ms",
    "core_attention_kernel_ms",
    "lm_head_and_other_ms",
    "wall_total_ms",
    "gpu_event_total_ms",
    "estimated_host_sync_overhead_ms",
    "hhsa_replaceable_fraction",
    "amdahl_max_model_speedup",
)
ADDITIVE_STAGE_KEYS = (
    "backbone_qkv_o_ms",
    "backbone_ffn_non_attn_ms",
    "main_kv_cache_update_ms",
    "hhsa_attention_total_ms",
    "lm_head_and_other_ms",
)
HHSA_SUBSTAGE_KEYS = (
    "indexer_proj_and_cache_ms",
    "indexer_score_and_select_ms",
    "candidate_cache_ms",
    "core_attention_kernel_ms",
)
_SAMPLE_EXTRA_KEYS = (
    "decoder_layer_total_ms",
    "attention_total_ms",
    "measured_qkv_o_projection_ms",
    "measured_ffn_module_ms",
    "hhsa_substage_sum_ms",
    "hhsa_backend_other_ms",
    "stage_sum_ms",
    "stage_sum_rel_error",
)
_AGGREGATE_KEYS = tuple(dict.fromkeys(STAGE_KEYS + _SAMPLE_EXTRA_KEYS))

DenseFactory = Callable[[], tuple[nn.Module, Any | None]]
HhsaFactory = Callable[[], tuple[nn.Module, Any | None, BaseModelAdapter]]

# Bucket names used by the recorder.  Kind names are deliberately explicit so
# the JSON never depends on Python class names.
_BUCKET_LAYER = "decoder_layer"
_BUCKET_ATTENTION = "attention"
_BUCKET_QKV = "qkv_o"
_BUCKET_FFN = "ffn_module"
_BUCKET_CACHE = "main_kv_cache_update"
_BUCKET_HHSA = "hhsa_attention"
_BUCKET_INDEXER_PROJ = "indexer_proj_and_cache"
_BUCKET_INDEXER_SCORE = "indexer_score_and_select"
_BUCKET_CANDIDATE = "candidate_cache"
_BUCKET_CORE_KERNEL = "core_attention_kernel"

# Phase 8A S-2: 15-item separated profiling buckets (additive, non-invasive).
_BUCKET_GDN_LINEAR = "stage15_gdn_linear_attn"
_BUCKET_INDEXER_PROJECTION = "stage15_indexer_projection"
_BUCKET_KEY_COMPRESSION = "stage15_key_compression"
_BUCKET_INDEXER_SCORING = "stage15_indexer_scoring"
_BUCKET_TOPK_SELECTION = "stage15_topk_topc_selection"
_BUCKET_QUANT_DEQUANT = "stage15_quant_dequant"
_BUCKET_MOE_ROUTER = "stage15_moe_router"
_BUCKET_MOE_DISPATCH = "stage15_moe_dispatch_combine"
_BUCKET_MOE_EXPERT_GEMM = "stage15_moe_expert_gemm"
_BUCKET_H2D_D2H = "stage15_h2d_d2h_transfer"

STAGE15_KEYS = (
    "main_attention_ms",
    "indexer_projection_ms",
    "key_compression_ms",
    "indexer_scoring_ms",
    "topk_topc_selection_ms",
    "candidate_cache_ms",
    "kv_cache_update_ms",
    "quantization_dequantization_ms",
    "ffn_ms",
    "moe_router_ms",
    "expert_dispatch_combine_ms",
    "expert_gemm_ms",
    "cpu_gpu_sync_ms",
    "h2d_d2h_transfer_ms",
    "kernel_launch_overhead_ms",
)
_MOE_STAGE15_KEYS = frozenset(
    ("moe_router_ms", "expert_dispatch_combine_ms", "expert_gemm_ms")
)
_HOST_DERIVED_STAGE15_KEYS = frozenset(
    ("cpu_gpu_sync_ms", "h2d_d2h_transfer_ms", "kernel_launch_overhead_ms")
)


# ---------------------------------------------------------------------------
# CLI value parsing and pure metric math
# ---------------------------------------------------------------------------


def parse_lengths(raw: Sequence[int] | None) -> list[int]:
    """Validate and normalize profiled context lengths, preserving order."""
    if raw is None:
        return list(DEFAULT_LENGTHS)
    lengths: list[int] = []
    for value in raw:
        length = int(value)
        if length < 1:
            raise ValueError(f"length must be positive, got {length}")
        if length not in lengths:
            lengths.append(length)
    if not lengths:
        raise ValueError("at least one context length is required")
    return lengths


def parse_reuse_layers(raw: str | Sequence[int] | None) -> list[int] | None:
    """Parse a comma-separated or sequence layer list for Phase 5 direct reuse."""
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        if not parts:
            return None
        try:
            values = [int(part) for part in parts]
        except ValueError as exc:
            raise ValueError(f"invalid layer index list {raw!r}: {exc}") from exc
    else:
        values = [int(value) for value in raw]
    layers: list[int] = []
    for layer in values:
        if layer < 0:
            raise ValueError(f"layer indices must be non-negative, got {layer}")
        if layer not in layers:
            layers.append(layer)
    return layers or None


def parse_follower_to_leader(
    raw: str | Mapping[int, int] | None,
) -> dict[int, int] | None:
    """Parse ``follower:leader,...`` pairs (e.g. ``11:7,19:15,23:15,31:27``)."""
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        parsed = {int(k): int(v) for k, v in raw.items()}
        return parsed or None
    text = str(raw).strip()
    if not text:
        return None
    mapping: dict[int, int] = {}
    for item in text.split(","):
        token = item.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(
                f"invalid follower:leader pair {token!r} in {raw!r}; expected 'follower:leader'"
            )
        f_str, l_str = token.split(":", 1)
        try:
            follower = int(f_str.strip())
            leader = int(l_str.strip())
        except ValueError as exc:
            raise ValueError(
                f"invalid integer in follower:leader pair {token!r}: {exc}"
            ) from exc
        if follower < 0 or leader < 0:
            raise ValueError(f"layer indices must be non-negative, got {follower}:{leader}")
        mapping[follower] = leader
    return mapping or None


def amdahl_max_model_speedup(replaceable_fraction: float) -> float:
    """Amdahl upper bound ``1 / max(1e-6, 1 - f)`` for a non-negative fraction."""
    fraction = float(replaceable_fraction)
    if not math.isfinite(fraction):
        raise ValueError(f"replaceable fraction must be finite, got {replaceable_fraction!r}")
    fraction = min(1.0, max(0.0, fraction))
    return 1.0 / max(1e-6, 1.0 - fraction)


def _non_negative(name: str, value: float) -> float:
    measured = float(value)
    if not math.isfinite(measured) or measured < 0.0:
        raise ValueError(f"{name} must be a finite non-negative duration, got {value!r}")
    return measured


def compose_stage_metrics(
    *,
    wall_total_ms: float,
    gpu_event_total_ms: float | None,
    decoder_layer_total_ms: float,
    attention_total_ms: float,
    cache_update_ms: float,
    hhsa_backend_ms: float,
    substage_ms: Mapping[str, float],
    device_type: str,
) -> dict[str, float | None]:
    """Compose the additive Section 5.1 stages from measured scopes.

    ``decoder_layer_total_ms`` and ``attention_total_ms`` are inclusive scope
    totals.  ``cache_update_ms`` and ``hhsa_backend_ms`` are nested inside the
    attention scope, so the QKV/O stage is the non-overlapping attention
    remainder.  ``lm_head_and_other_ms`` closes the model-level gap, making the
    five additive stages sum exactly to ``wall_total_ms`` for valid measurements.
    """
    wall = _non_negative("wall_total_ms", wall_total_ms)
    layer = _non_negative("decoder_layer_total_ms", decoder_layer_total_ms)
    attention = _non_negative("attention_total_ms", attention_total_ms)
    cache = _non_negative("cache_update_ms", cache_update_ms)
    backend = _non_negative("hhsa_backend_ms", hhsa_backend_ms)
    if device_type != "cuda" and gpu_event_total_ms is not None:
        raise ValueError("gpu_event_total_ms is only valid for CUDA/ROCm device_type='cuda'")

    missing = [key for key in HHSA_SUBSTAGE_KEYS if key not in substage_ms]
    if missing:
        raise ValueError(f"missing HHSA substage keys: {missing}")
    substages = {key: _non_negative(key, substage_ms[key]) for key in HHSA_SUBSTAGE_KEYS}
    substage_sum = float(sum(substages.values()))

    qkv_o = max(0.0, attention - cache - backend)
    ffn_non_attn = max(0.0, layer - attention)
    lm_head_other = max(0.0, wall - layer)

    if gpu_event_total_ms is None:
        gpu_total: float | None = None
        sync_overhead = 0.0
    else:
        gpu_total = _non_negative("gpu_event_total_ms", gpu_event_total_ms)
        sync_overhead = max(0.0, wall - gpu_total)

    fraction = 0.0 if wall <= 0.0 else min(1.0, max(0.0, backend / wall))
    stages: dict[str, float | None] = {
        "backbone_qkv_o_ms": qkv_o,
        "backbone_ffn_non_attn_ms": ffn_non_attn,
        "main_kv_cache_update_ms": cache,
        "hhsa_attention_total_ms": backend,
        "indexer_proj_and_cache_ms": substages["indexer_proj_and_cache_ms"],
        "indexer_score_and_select_ms": substages["indexer_score_and_select_ms"],
        "candidate_cache_ms": substages["candidate_cache_ms"],
        "core_attention_kernel_ms": substages["core_attention_kernel_ms"],
        "lm_head_and_other_ms": lm_head_other,
        "wall_total_ms": wall,
        "gpu_event_total_ms": gpu_total,
        "estimated_host_sync_overhead_ms": sync_overhead,
        "hhsa_replaceable_fraction": fraction,
        "amdahl_max_model_speedup": amdahl_max_model_speedup(fraction),
        "decoder_layer_total_ms": layer,
        "attention_total_ms": attention,
        "hhsa_substage_sum_ms": substage_sum,
        "hhsa_backend_other_ms": max(0.0, backend - substage_sum),
    }
    stage_sum = float(sum(float(stages[key]) for key in ADDITIVE_STAGE_KEYS))  # type: ignore[arg-type]
    stages["stage_sum_ms"] = stage_sum
    stages["stage_sum_rel_error"] = abs(stage_sum - wall) / max(1e-9, wall)
    return stages


def _percentile_95(values: Sequence[float]) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), 95.0))


def aggregate_stage_samples(
    samples: Sequence[Mapping[str, float | None]],
    *,
    device_type: str,
) -> dict[str, Any]:
    """Aggregate per-step samples into median/p95 headline stage values.

    Headline values are per-stage medians.  ``hhsa_replaceable_fraction`` and
    ``amdahl_max_model_speedup`` are recomputed from the headline backend and
    wall medians so the Amdahl identity is exact; ``stage_sum_ms`` is the sum of
    the reported additive medians and ``stage_sum_rel_error`` records any
    residual median-summation mismatch.
    """
    if not samples:
        raise ValueError("cannot aggregate an empty stage sample list")
    record: dict[str, Any] = {}
    p95: dict[str, float | None] = {}
    for key in _AGGREGATE_KEYS:
        values = [float(sample[key]) for sample in samples if sample.get(key) is not None]
        if not values:
            record[key] = None
            p95[key] = None
        else:
            record[key] = float(np.median(np.asarray(values, dtype=np.float64)))
            p95[key] = _percentile_95(values)

    wall = float(record["wall_total_ms"] or 0.0)
    backend = float(record["hhsa_attention_total_ms"] or 0.0)
    fraction = 0.0 if wall <= 0.0 else min(1.0, max(0.0, backend / wall))
    record["hhsa_replaceable_fraction"] = fraction
    record["amdahl_max_model_speedup"] = amdahl_max_model_speedup(fraction)

    substage_sum = float(sum(float(record[key]) for key in HHSA_SUBSTAGE_KEYS))
    record["hhsa_substage_sum_ms"] = substage_sum
    record["hhsa_backend_other_ms"] = max(0.0, backend - substage_sum)
    # "lm_head_and_other_ms" is the model-level residual by definition.  Closing
    # it against the median wall time keeps the reported median stages additive
    # even though medians of independent components are not themselves additive.
    component_sum = float(
        sum(
            float(record[key])
            for key in ADDITIVE_STAGE_KEYS
            if key != "lm_head_and_other_ms"
        )
    )
    record["lm_head_and_other_ms"] = max(0.0, wall - component_sum)
    stage_sum = float(sum(float(record[key]) for key in ADDITIVE_STAGE_KEYS))
    record["stage_sum_ms"] = stage_sum
    record["stage_sum_rel_error"] = abs(stage_sum - wall) / max(1e-9, wall)
    record["p95"] = p95
    record["sample_count"] = len(samples)
    record["device_type"] = device_type
    return record


def compose_stage15_metrics(
    *,
    stages_10: Mapping[str, float | None],
    bucket_ms: Mapping[str, float],
    device_type: str,
    model_has_moe: bool,
    measurement_mode: str = "auto",
) -> dict[str, Any]:
    """Compose the 15-item Phase 8A S-2 breakdown without double-counting async overlap.

    GPU device kernel scopes (items 1-12) and host-derived overhead scopes (items 13-15)
    are annotated with explicit ``time_basis``, ``scope_type`` and ``applicability`` so
    async overlap is never naively summed into a single total.
    """
    is_cuda = device_type == "cuda"
    mode = (
        ("cuda_event" if is_cuda else "host_wall_clock")
        if measurement_mode == "auto"
        else str(measurement_mode)
    )
    device_basis = "gpu_device_event" if is_cuda else "host_wall_clock"

    # Item 1: Main Attention (HHSA core kernel if active, else dense attention core exclusive of QKV/O & KV cache)
    core_kernel = float(bucket_ms.get(_BUCKET_CORE_KERNEL, 0.0))
    if core_kernel > 0.0 or float(stages_10.get("hhsa_attention_total_ms") or 0.0) > 0.0:
        main_attn_ms = core_kernel
    else:
        attn_total = float(stages_10.get("attention_total_ms") or 0.0)
        qkv_o = float(stages_10.get("measured_qkv_o_projection_ms") or 0.0)
        kv_upd = float(stages_10.get("main_kv_cache_update_ms") or 0.0)
        main_attn_ms = max(0.0, attn_total - qkv_o - kv_upd)

    # Items 2-3: Indexer Projection vs Key Compression (separated from combined indexer_proj_and_cache)
    idx_proj_ms = float(bucket_ms.get(_BUCKET_INDEXER_PROJECTION, 0.0))
    key_comp_ms = float(bucket_ms.get(_BUCKET_KEY_COMPRESSION, 0.0))

    # Items 4-5: Indexer Scoring vs Top-K / Top-C Selection (separated from combined indexer_score_and_select)
    idx_score_ms = float(bucket_ms.get(_BUCKET_INDEXER_SCORING, 0.0))
    topk_sel_ms = float(bucket_ms.get(_BUCKET_TOPK_SELECTION, 0.0))

    # Items 6-9: Candidate Cache, KV Cache Update, Quant/Dequant, FFN
    cand_cache_ms = float(stages_10.get("candidate_cache_ms") or 0.0)
    kv_cache_ms = float(stages_10.get("main_kv_cache_update_ms") or 0.0)
    quant_dequant_ms = float(bucket_ms.get(_BUCKET_QUANT_DEQUANT, 0.0))
    ffn_raw_ms = float(stages_10.get("measured_ffn_module_ms") or 0.0)

    # Items 10-12: MoE (explicitly not_applicable on non-MoE hosts)
    if model_has_moe:
        moe_router_ms: float | None = float(bucket_ms.get(_BUCKET_MOE_ROUTER, 0.0))
        moe_dispatch_ms: float | None = float(bucket_ms.get(_BUCKET_MOE_DISPATCH, 0.0))
        moe_gemm_ms: float | None = float(bucket_ms.get(_BUCKET_MOE_EXPERT_GEMM, 0.0))
        ffn_ms = max(0.0, ffn_raw_ms - (moe_router_ms + moe_dispatch_ms + moe_gemm_ms))
    else:
        moe_router_ms = None
        moe_dispatch_ms = None
        moe_gemm_ms = None
        ffn_ms = ffn_raw_ms

    # Items 13-15: Host-side sync, H2D/D2H transfer, Kernel launch overhead
    h2d_d2h_ms = float(bucket_ms.get(_BUCKET_H2D_D2H, 0.0))
    host_gap = stages_10.get("estimated_host_sync_overhead_ms")
    if is_cuda and host_gap is not None:
        wall = float(stages_10.get("wall_total_ms") or 0.0)
        gpu_total = float(stages_10.get("gpu_event_total_ms") or 0.0)
        # Host wall minus GPU device time captures sync waits + launch overhead + H2D/D2H.
        # Avoid double counting by separating observed H2D/D2H first, then exposing residual
        # host-device gap without fabricating a synthetic split when no explicit sync hook fired.
        residual_gap = max(0.0, (wall - gpu_total) - h2d_d2h_ms)
        cpu_gpu_sync_ms: float | None = residual_gap
        # Kernel launch overhead is reported as non-additive upper-bound residual when
        # CUDA Graph is inactive; 0.0 when GPU event spans the full wall time.
        kernel_launch_ms: float | None = max(0.0, float(host_gap) - h2d_d2h_ms)
    else:
        cpu_gpu_sync_ms = None
        kernel_launch_ms = None

    def _entry(
        val: float | None,
        *,
        applicability: str,
        time_basis: str,
        scope_type: str,
    ) -> dict[str, Any]:
        return {
            "ms": None if val is None else float(val),
            "applicability": applicability,
            "time_basis": time_basis,
            "scope_type": scope_type,
        }

    moe_app = "measured" if model_has_moe else "not_applicable"
    cuda_host_app = "measured" if is_cuda else "cpu_only_na"

    items = {
        "main_attention_ms": _entry(main_attn_ms, applicability="measured", time_basis=device_basis, scope_type="exclusive"),
        "indexer_projection_ms": _entry(idx_proj_ms, applicability="measured", time_basis=device_basis, scope_type="exclusive"),
        "key_compression_ms": _entry(key_comp_ms, applicability="measured", time_basis=device_basis, scope_type="exclusive"),
        "indexer_scoring_ms": _entry(idx_score_ms, applicability="measured", time_basis=device_basis, scope_type="exclusive"),
        "topk_topc_selection_ms": _entry(topk_sel_ms, applicability="measured", time_basis=device_basis, scope_type="exclusive"),
        "candidate_cache_ms": _entry(cand_cache_ms, applicability="measured", time_basis=device_basis, scope_type="exclusive"),
        "kv_cache_update_ms": _entry(kv_cache_ms, applicability="measured", time_basis=device_basis, scope_type="exclusive"),
        "quantization_dequantization_ms": _entry(quant_dequant_ms, applicability="measured", time_basis=device_basis, scope_type="exclusive"),
        "ffn_ms": _entry(ffn_ms, applicability="measured", time_basis=device_basis, scope_type="exclusive"),
        "moe_router_ms": _entry(moe_router_ms, applicability=moe_app, time_basis=device_basis, scope_type="exclusive"),
        "expert_dispatch_combine_ms": _entry(moe_dispatch_ms, applicability=moe_app, time_basis=device_basis, scope_type="exclusive"),
        "expert_gemm_ms": _entry(moe_gemm_ms, applicability=moe_app, time_basis=device_basis, scope_type="exclusive"),
        "cpu_gpu_sync_ms": _entry(cpu_gpu_sync_ms, applicability=cuda_host_app, time_basis="derived_host_minus_device", scope_type="inclusive"),
        "h2d_d2h_transfer_ms": _entry(h2d_d2h_ms, applicability="measured", time_basis="host_wall_clock", scope_type="exclusive"),
        "kernel_launch_overhead_ms": _entry(kernel_launch_ms, applicability=cuda_host_app, time_basis="derived_host_minus_device", scope_type="inclusive"),
    }
    gdn_linear_ms = float(bucket_ms.get(_BUCKET_GDN_LINEAR, 0.0))
    return {
        "schema": "hhsa_stage15_v1",
        "measurement_mode": mode,
        "model_has_moe": bool(model_has_moe),
        "gdn_linear_attn_ms": gdn_linear_ms,
        "overlap_accounting": (
            "Items 1-12 are exclusive device/module scopes (ffn_ms excludes GDN/linear mixers, "
            "which are reported separately in gdn_linear_attn_ms); items 13-15 are host-side or "
            "host-minus-device derived metrics and MUST NOT be naively summed with items 1-12."
        ),
        "items": items,
    }


def aggregate_stage15_samples(
    samples: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate median and p95 across repeated 15-item stage samples."""
    if not samples:
        raise ValueError("at least one stage15 sample is required")
    template = samples[0]
    agg_items: dict[str, Any] = {}
    for key in STAGE15_KEYS:
        first = template["items"][key]
        vals = [s["items"][key]["ms"] for s in samples if s["items"][key]["ms"] is not None]
        if not vals:
            agg_items[key] = {
                "median_ms": None,
                "p95_ms": None,
                "applicability": first["applicability"],
                "time_basis": first["time_basis"],
                "scope_type": first["scope_type"],
            }
        else:
            arr = np.asarray(vals, dtype=np.float64)
            agg_items[key] = {
                "median_ms": float(np.median(arr)),
                "p95_ms": float(np.percentile(arr, 95)),
                "applicability": first["applicability"],
                "time_basis": first["time_basis"],
                "scope_type": first["scope_type"],
            }
    gdn_vals = [float(s.get("gdn_linear_attn_ms", 0.0)) for s in samples]
    gdn_arr = np.asarray(gdn_vals, dtype=np.float64)
    return {
        "schema": template["schema"],
        "measurement_mode": template["measurement_mode"],
        "model_has_moe": template["model_has_moe"],
        "gdn_linear_attn_median_ms": float(np.median(gdn_arr)),
        "gdn_linear_attn_p95_ms": float(np.percentile(gdn_arr, 95)),
        "overlap_accounting": template["overlap_accounting"],
        "sample_count": len(samples),
        "items": agg_items,
    }


# ---------------------------------------------------------------------------
# Low-level event / wall-clock recorder
# ---------------------------------------------------------------------------


class _Trace:
    """One measured forward pass with nested scope timers."""

    def __init__(self, recorder: "StageTimer", *, use_cuda: bool) -> None:
        self._recorder = recorder
        self._use_cuda = bool(use_cuda)
        self._totals: dict[str, float] = defaultdict(float)
        self._open_counts: dict[str, int] = defaultdict(int)
        self._segments: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self._closed = False
        self.wall_total_ms = 0.0
        self.gpu_event_total_ms: float | None = None

    @property
    def use_cuda(self) -> bool:
        return self._use_cuda

    @property
    def device_type(self) -> str:
        return self._recorder.device.type

    def open_scope(self, name: str) -> Any:
        """Open a timed scope and return a token for :meth:`close_scope`."""
        if self._closed or self._recorder.current is not self:
            return None
        self._open_counts[name] += 1
        if self._use_cuda:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            return (name, start, end)
        return (name, time.perf_counter())

    def close_scope(self, token: Any) -> None:
        """Close a scope token; safe for ``None`` (warmup/inactive path)."""
        if token is None:
            return
        name = token[0]
        self._open_counts[name] = max(0, self._open_counts[name] - 1)
        if self._use_cuda:
            _, start, end = token
            end.record()
            self._segments.append((name, start, end))
        else:
            _, started = token
            self._totals[name] += (time.perf_counter() - started) * 1000.0

    def is_open(self, name: str) -> bool:
        return self._open_counts.get(name, 0) > 0

    def total(self, name: str) -> float:
        return float(self._totals.get(name, 0.0))

    def finalize(self) -> None:
        """Resolve deferred CUDA event elapsed times; call after synchronize."""
        if self._closed:
            return
        if self._use_cuda:
            for name, start, end in self._segments:
                self._totals[name] += float(start.elapsed_time(end))
        self._segments.clear()
        self._closed = True

    def abort(self) -> None:
        self._segments.clear()
        self._closed = True


class StageTimer:
    """Dispatches scope begin/end calls to the trace of the active forward pass."""

    def __init__(self, device: torch.device) -> None:
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.current: _Trace | None = None

    def new_trace(self) -> _Trace:
        return _Trace(self, use_cuda=self.use_cuda)

    def begin(self, name: str) -> Any:
        trace = self.current
        return None if trace is None else trace.open_scope(name)

    def end(self, token: Any) -> None:
        trace = self.current
        if trace is not None:
            trace.close_scope(token)


# ---------------------------------------------------------------------------
# Instrumentation: module hooks + lightweight timing wrappers
# ---------------------------------------------------------------------------


def _resolve_decoder_layers(model: nn.Module) -> nn.ModuleList:
    inner = getattr(model, "model", None)
    if inner is not None:
        layers = getattr(inner, "layers", None)
        if layers is not None:
            return layers
        language_model = getattr(inner, "language_model", None)
        if language_model is not None and getattr(language_model, "layers", None) is not None:
            return language_model.layers
    layers = getattr(model, "layers", None)
    if layers is not None:
        return layers
    raise ValueError(f"Cannot locate decoder layers on model of type {type(model).__name__}")


def _decoder_config(model: nn.Module) -> Any:
    """Resolve the decoder config for hybrid hosts (e.g. model.model.language_model)."""
    inner = getattr(model, "model", None)
    if inner is not None:
        language_model = getattr(inner, "language_model", None)
        if language_model is not None and getattr(language_model, "config", None) is not None:
            return language_model.config
        if getattr(inner, "config", None) is not None:
            return inner.config
    return model.config


def _full_attention_layer_indices(
    model: nn.Module, adapter: BaseModelAdapter | None
) -> tuple[int, ...]:
    if adapter is not None:
        try:
            return tuple(int(idx) for idx in adapter.full_attention_layers(model))
        except Exception:
            pass
    layer_types = getattr(_decoder_config(model), "layer_types", None)
    if layer_types:
        return tuple(
            idx for idx, layer_type in enumerate(layer_types)
            if str(layer_type) == "full_attention"
        )
    return tuple(range(len(_resolve_decoder_layers(model))))


def _is_gdn_or_linear_mixer(name: str, module: nn.Module) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    if leaf in ("linear_attn", "conv"):
        return True
    class_name = type(module).__name__.lower()
    return any(token in class_name for token in ("gateddeltanet", "gateddelta", "shortconv"))


def _is_ffn_like(name: str, module: nn.Module) -> bool:
    if _is_gdn_or_linear_mixer(name, module):
        return False
    leaf = name.rsplit(".", 1)[-1]
    if leaf == "mlp":
        return True
    class_name = type(module).__name__.lower()
    return "mlp" in class_name


def _register_scope_hooks(
    recorder: StageTimer, module: nn.Module, bucket: str
) -> list[Any]:
    starts: list[Any] = []

    def pre_hook(_module: nn.Module, _args: tuple[Any, ...]) -> None:
        starts.append(recorder.begin(bucket))

    def post_hook(_module: nn.Module, _args: tuple[Any, ...], _output: Any) -> None:
        token = starts.pop() if starts else None
        recorder.end(token)

    return [
        module.register_forward_pre_hook(pre_hook),
        module.register_forward_hook(post_hook),
    ]


def _detect_moe_modules(model: nn.Module) -> dict[str, list[nn.Module]]:
    """Detect MoE router, dispatch/combine, and expert GEMM modules if present."""
    routers: list[nn.Module] = []
    dispatchers: list[nn.Module] = []
    experts: list[nn.Module] = []
    for name, module in model.named_modules():
        if not name:
            continue
        leaf = name.rsplit(".", 1)[-1].lower()
        cls_name = type(module).__name__.lower()
        if leaf in ("router", "gate") and ("moe" in name.lower() or "expert" in name.lower() or "router" in cls_name):
            routers.append(module)
        elif "dispatch" in leaf or "combine" in leaf or "dispatcher" in cls_name:
            dispatchers.append(module)
        elif leaf == "experts" or "moeexperts" in cls_name or "sparsemoe" in cls_name:
            experts.append(module)
    return {"router": routers, "dispatch": dispatchers, "experts": experts}


@contextmanager
def instrument_model(
    model: nn.Module,
    adapter: BaseModelAdapter | None,
    recorder: StageTimer,
) -> Iterator[None]:
    """Attach lightweight pre/post hooks to layers, attention, FFN/conv, and MoE blocks."""
    layers = _resolve_decoder_layers(model)
    full_layers = set(_full_attention_layer_indices(model, adapter))
    moe_mods = _detect_moe_modules(model)
    handles: list[Any] = []
    try:
        for mod in moe_mods["router"]:
            handles.extend(_register_scope_hooks(recorder, mod, _BUCKET_MOE_ROUTER))
        for mod in moe_mods["dispatch"]:
            handles.extend(_register_scope_hooks(recorder, mod, _BUCKET_MOE_DISPATCH))
        for mod in moe_mods["experts"]:
            handles.extend(_register_scope_hooks(recorder, mod, _BUCKET_MOE_EXPERT_GEMM))
        for layer_idx, layer in enumerate(layers):
            handles.extend(_register_scope_hooks(recorder, layer, _BUCKET_LAYER))
            if layer_idx in full_layers:
                attention = getattr(layer, "self_attn", None)
                if isinstance(attention, nn.Module):
                    handles.extend(
                        _register_scope_hooks(recorder, attention, _BUCKET_ATTENTION)
                    )
                    for name, module in attention.named_modules():
                        leaf = name.rsplit(".", 1)[-1]
                        if leaf in ("q_proj", "k_proj", "v_proj", "o_proj") and isinstance(
                            module, nn.Module
                        ):
                            handles.extend(
                                _register_scope_hooks(recorder, module, _BUCKET_QKV)
                            )
            selected_ffn: list[str] = []
            selected_gdn: list[str] = []
            for name, module in layer.named_modules():
                if not name:
                    continue
                if _is_gdn_or_linear_mixer(name, module):
                    if any(
                        name == parent or name.startswith(parent + ".")
                        for parent in selected_gdn
                    ):
                        continue
                    selected_gdn.append(name)
                    handles.extend(_register_scope_hooks(recorder, module, _BUCKET_GDN_LINEAR))
                elif _is_ffn_like(name, module):
                    if any(
                        name == parent or name.startswith(parent + ".")
                        for parent in selected_ffn
                    ):
                        continue
                    selected_ffn.append(name)
                    handles.extend(_register_scope_hooks(recorder, module, _BUCKET_FFN))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _timed_callable(
    recorder: StageTimer, bucket: str, original: Callable[..., Any]
) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        trace = recorder.current
        if trace is None or trace.is_open(bucket):
            return original(*args, **kwargs)
        token = recorder.begin(bucket)
        try:
            return original(*args, **kwargs)
        finally:
            recorder.end(token)

    return wrapped


@contextmanager
def _patched_attr(target: Any, name: str, replacement: Any) -> Iterator[None]:
    original = getattr(target, name)
    setattr(target, name, replacement)
    try:
        yield
    finally:
        setattr(target, name, original)


# Targets imported by value elsewhere must be patched at each call site.
_PATCH_SPECS: tuple[tuple[Any, str, str], ...] = (
    (_sparse, "prepare_indexer_block_state", _BUCKET_INDEXER_PROJ),
    (_sparse, "run_sparse_core_chunk", _BUCKET_CORE_KERNEL),
    (_sparse, "select_topk_blocks_from_scores", _BUCKET_INDEXER_SCORE),
    (_sparse, "select_topk_tokens_from_scores", _BUCKET_INDEXER_SCORE),
    (_hierarchical, "prepare_indexer_block_state", _BUCKET_INDEXER_PROJ),
    (_hierarchical, "run_sparse_core_chunk", _BUCKET_CORE_KERNEL),
    (_hierarchical, "select_topk_blocks_from_scores", _BUCKET_INDEXER_SCORE),
    (_hierarchical, "select_topk_blocks_from_candidates", _BUCKET_INDEXER_SCORE),
    (_hierarchical, "extract_candidate_pool_from_mask", _BUCKET_INDEXER_SCORE),
    (_hierarchical, "map_candidate_pool_to_block_slots", _BUCKET_INDEXER_SCORE),
    (_phase5, "prepare_indexer_block_state", _BUCKET_INDEXER_PROJ),
    (_phase5, "run_sparse_core_chunk", _BUCKET_CORE_KERNEL),
    (_phase5, "select_topk_blocks_from_scores", _BUCKET_INDEXER_SCORE),
    (_phase5, "select_topk_blocks_from_candidates", _BUCKET_INDEXER_SCORE),
    (_phase5, "extract_candidate_pool_from_mask", _BUCKET_INDEXER_SCORE),
    (_phase5, "map_candidate_pool_to_block_slots", _BUCKET_INDEXER_SCORE),
    (_phase5, "_expand_selected_blocks_to_mask", _BUCKET_INDEXER_SCORE),
    (_phase5, "_fast_select_block_mask", _BUCKET_INDEXER_SCORE),
    (_phase5, "_fast_select_candidate_slots", _BUCKET_INDEXER_SCORE),
    (_phase5, "_fast_slots_from_mask", _BUCKET_INDEXER_SCORE),
    (_phase5, "_fast_sink_priority_scores", _BUCKET_INDEXER_SCORE),
    (_phase5, "expand_block_slots_to_token_slots", _BUCKET_INDEXER_SCORE),
    (_phase5, "expand_unique_block_slots_decode", _BUCKET_INDEXER_SCORE),
)
_CLASS_PATCH_SPECS: tuple[tuple[Any, str, str], ...] = (
    (_indexer.TokenIndexer, "project_k_raw", _BUCKET_INDEXER_PROJ),
    (_indexer.IndexerKVCache, "update_blocks", _BUCKET_INDEXER_PROJ),
    (_indexer.TokenIndexer, "score_chunk", _BUCKET_INDEXER_SCORE),
    (_indexer.TokenIndexer, "score_candidates", _BUCKET_INDEXER_SCORE),
    (_phase5.Phase5ReuseBackend, "_forward_dense_prefill", _BUCKET_CORE_KERNEL),
    (CandidateCache, "put_chunk", _BUCKET_CANDIDATE),
    (CandidateCache, "get_chunk", _BUCKET_CANDIDATE),
    (CandidateCache, "release_group", _BUCKET_CANDIDATE),
    (CandidateCache, "clear", _BUCKET_CANDIDATE),
)

# Additive Stage-15 fine-grained patches (separating Projection vs Compression,
# Scoring vs Top-K/Top-C Selection) without altering existing 10-stage buckets.
_STAGE15_PATCH_SPECS: tuple[tuple[Any, str, str], ...] = (
    (_sparse, "select_topk_blocks_from_scores", _BUCKET_TOPK_SELECTION),
    (_sparse, "select_topk_tokens_from_scores", _BUCKET_TOPK_SELECTION),
    (_hierarchical, "select_topk_blocks_from_scores", _BUCKET_TOPK_SELECTION),
    (_hierarchical, "select_topk_blocks_from_candidates", _BUCKET_TOPK_SELECTION),
    (_hierarchical, "extract_candidate_pool_from_mask", _BUCKET_TOPK_SELECTION),
    (_hierarchical, "map_candidate_pool_to_block_slots", _BUCKET_TOPK_SELECTION),
    (_phase5, "select_topk_blocks_from_scores", _BUCKET_TOPK_SELECTION),
    (_phase5, "select_topk_blocks_from_candidates", _BUCKET_TOPK_SELECTION),
    (_phase5, "extract_candidate_pool_from_mask", _BUCKET_TOPK_SELECTION),
    (_phase5, "map_candidate_pool_to_block_slots", _BUCKET_TOPK_SELECTION),
    (_phase5, "_expand_selected_blocks_to_mask", _BUCKET_TOPK_SELECTION),
    (_phase5, "_fast_select_block_mask", _BUCKET_TOPK_SELECTION),
    (_phase5, "_fast_select_candidate_slots", _BUCKET_TOPK_SELECTION),
    (_phase5, "_fast_slots_from_mask", _BUCKET_TOPK_SELECTION),
    (_phase5, "_fast_sink_priority_scores", _BUCKET_TOPK_SELECTION),
    (_phase5, "expand_block_slots_to_token_slots", _BUCKET_TOPK_SELECTION),
    (_phase5, "expand_unique_block_slots_decode", _BUCKET_TOPK_SELECTION),
)
_STAGE15_CLASS_PATCH_SPECS: tuple[tuple[Any, str, str], ...] = (
    (_indexer.TokenIndexer, "project_k_raw", _BUCKET_INDEXER_PROJECTION),
    (_indexer.TokenIndexer, "project_q", _BUCKET_INDEXER_PROJECTION),
    (_indexer.IndexerKVCache, "update_blocks", _BUCKET_KEY_COMPRESSION),
    (_indexer.TokenIndexer, "score_chunk", _BUCKET_INDEXER_SCORING),
    (_indexer.TokenIndexer, "score_candidates", _BUCKET_INDEXER_SCORING),
)


@contextmanager
def instrument_hhsa_calls(recorder: StageTimer) -> Iterator[None]:
    """Time KV-cache updates and HHSA core calls without editing core modules."""
    with ExitStack() as stack:
        if hasattr(DynamicCache, "update"):
            original_update = DynamicCache.update

            @functools.wraps(original_update)
            def timed_update(self: Any, *args: Any, **kwargs: Any) -> Any:
                trace = recorder.current
                if trace is None or not trace.is_open(_BUCKET_ATTENTION):
                    return original_update(self, *args, **kwargs)
                token = recorder.begin(_BUCKET_CACHE)
                try:
                    return original_update(self, *args, **kwargs)
                finally:
                    recorder.end(token)

            stack.enter_context(
                _patched_attr(DynamicCache, "update", timed_update)
            )
        for module, name, bucket in _PATCH_SPECS:
            original = getattr(module, name)
            stack.enter_context(
                _patched_attr(module, name, _timed_callable(recorder, bucket, original))
            )
        for target, name, bucket in _CLASS_PATCH_SPECS:
            original = getattr(target, name)
            stack.enter_context(
                _patched_attr(target, name, _timed_callable(recorder, bucket, original))
            )
        for module, name, bucket in _STAGE15_PATCH_SPECS:
            if hasattr(module, name):
                original = getattr(module, name)
                stack.enter_context(
                    _patched_attr(module, name, _timed_callable(recorder, bucket, original))
                )
        for target, name, bucket in _STAGE15_CLASS_PATCH_SPECS:
            if hasattr(target, name):
                original = getattr(target, name)
                stack.enter_context(
                    _patched_attr(target, name, _timed_callable(recorder, bucket, original))
                )
        yield


@contextmanager
def _timed_backend(
    adapter: BaseModelAdapter | None, recorder: StageTimer
) -> Iterator[None]:
    if adapter is None:
        yield
        return
    original = adapter.attention_backend

    def wrapped(
        inputs: Any, query_chunk_size: int | None = None, observer: Any = None
    ) -> Any:
        token = recorder.begin(_BUCKET_HHSA)
        try:
            return original(inputs, query_chunk_size, observer)
        finally:
            recorder.end(token)

    adapter.set_attention_backend(wrapped)
    try:
        yield
    finally:
        adapter.set_attention_backend(original)


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def synthesize_prompt(
    length: int, *, vocab_size: int, seed: int, device: torch.device
) -> torch.LongTensor:
    """Deterministic synthetic prompt (no dataset download or quality claim)."""
    if length < 1:
        raise ValueError(f"length must be positive, got {length}")
    if vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    ids = torch.randint(
        2, int(vocab_size), (1, int(length)), generator=generator, dtype=torch.long
    )
    return ids.to(device)


def _effective_length(length: int, max_positions: int | None, decode_steps: int) -> int:
    if max_positions is None:
        return int(length)
    limit = int(max_positions) - max(1, int(decode_steps))
    if limit < 1:
        raise ValueError(
            f"max_position_embeddings={max_positions} leaves no room for "
            f"decode_steps={decode_steps}"
        )
    return min(int(length), limit)


def _model_max_positions(model: nn.Module) -> int | None:
    text_config = language_model_config(model.config)
    value = getattr(text_config, "max_position_embeddings", None)
    return None if value is None else int(value)


@torch.inference_mode()
def _measure_step(
    recorder: StageTimer,
    device: torch.device,
    fn: Callable[[], Any],
) -> tuple[_Trace, Any]:
    """Run one measured forward pass with wall, GPU event, and scope timings."""
    synchronize(device)
    trace = recorder.new_trace()
    start_event: torch.cuda.Event | None = None
    end_event: torch.cuda.Event | None = None
    if trace.use_cuda:
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
    recorder.current = trace
    started = time.perf_counter()
    try:
        if start_event is not None:
            start_event.record()
        result = fn()
        if end_event is not None:
            end_event.record()
        synchronize(device)
        finished = time.perf_counter()
    except BaseException:
        recorder.current = None
        trace.abort()
        synchronize(device)
        raise
    finally:
        recorder.current = None
    trace.finalize()
    trace.wall_total_ms = (finished - started) * 1000.0
    if start_event is not None and end_event is not None:
        trace.gpu_event_total_ms = float(start_event.elapsed_time(end_event))
    return trace, result


def _stage_sample(
    trace: _Trace, *, model_has_moe: bool = False
) -> tuple[dict[str, float | None], dict[str, Any]]:
    substage_buckets = {
        "indexer_proj_and_cache_ms": _BUCKET_INDEXER_PROJ,
        "indexer_score_and_select_ms": _BUCKET_INDEXER_SCORE,
        "candidate_cache_ms": _BUCKET_CANDIDATE,
        "core_attention_kernel_ms": _BUCKET_CORE_KERNEL,
    }
    substages = {key: trace.total(bucket) for key, bucket in substage_buckets.items()}
    stages = compose_stage_metrics(
        wall_total_ms=trace.wall_total_ms,
        gpu_event_total_ms=trace.gpu_event_total_ms,
        decoder_layer_total_ms=trace.total(_BUCKET_LAYER),
        attention_total_ms=trace.total(_BUCKET_ATTENTION),
        cache_update_ms=trace.total(_BUCKET_CACHE),
        hhsa_backend_ms=trace.total(_BUCKET_HHSA),
        substage_ms=substages,
        device_type=trace.device_type,
    )
    stages["measured_qkv_o_projection_ms"] = trace.total(_BUCKET_QKV)
    stages["measured_ffn_module_ms"] = trace.total(_BUCKET_FFN)
    stages["measured_gdn_linear_attn_ms"] = trace.total(_BUCKET_GDN_LINEAR)
    bucket_ms = {
        _BUCKET_CORE_KERNEL: trace.total(_BUCKET_CORE_KERNEL),
        _BUCKET_GDN_LINEAR: trace.total(_BUCKET_GDN_LINEAR),
        _BUCKET_INDEXER_PROJECTION: trace.total(_BUCKET_INDEXER_PROJECTION),
        _BUCKET_KEY_COMPRESSION: trace.total(_BUCKET_KEY_COMPRESSION),
        _BUCKET_INDEXER_SCORING: trace.total(_BUCKET_INDEXER_SCORING),
        _BUCKET_TOPK_SELECTION: trace.total(_BUCKET_TOPK_SELECTION),
        _BUCKET_QUANT_DEQUANT: trace.total(_BUCKET_QUANT_DEQUANT),
        _BUCKET_MOE_ROUTER: trace.total(_BUCKET_MOE_ROUTER),
        _BUCKET_MOE_DISPATCH: trace.total(_BUCKET_MOE_DISPATCH),
        _BUCKET_MOE_EXPERT_GEMM: trace.total(_BUCKET_MOE_EXPERT_GEMM),
        _BUCKET_H2D_D2H: trace.total(_BUCKET_H2D_D2H),
    }
    stage15 = compose_stage15_metrics(
        stages_10=stages,
        bucket_ms=bucket_ms,
        device_type=trace.device_type,
        model_has_moe=model_has_moe,
    )
    return stages, stage15


def _decode_step(
    model: nn.Module,
    input_ids: torch.LongTensor,
    cache: DynamicCache,
    *,
    cache_argument: str = "cache",
) -> tuple[torch.LongTensor, Any]:
    output = model(
        input_ids=input_ids,
        use_cache=True,
        logits_to_keep=1,
        **cache_forward_kwargs(cache_argument, cache),
    )
    returned_cache = getattr(output, cache_argument, None)
    next_cache = returned_cache if returned_cache is not None else cache
    return output.logits[:, -1, :].argmax(dim=-1, keepdim=True), next_cache


def _run_warmup_cycle(
    model: nn.Module,
    prompt: torch.LongTensor,
    *,
    decode_steps: int,
    cache_argument: str = "cache",
) -> None:
    cache = DynamicCache(config=model.config)
    output = model(
        input_ids=prompt,
        use_cache=True,
        logits_to_keep=1,
        **cache_forward_kwargs(cache_argument, cache),
    )
    returned_cache = getattr(output, cache_argument, None)
    if returned_cache is not None:
        cache = returned_cache
    next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    for _ in range(int(decode_steps)):
        next_token, cache = _decode_step(
            model, next_token, cache, cache_argument=cache_argument
        )
    del cache, output, next_token


@torch.inference_mode()
def _measure_prefill_samples(
    model: nn.Module,
    prompt: torch.LongTensor,
    *,
    repeats: int,
    recorder: StageTimer,
    device: torch.device,
    cache_argument: str = "cache",
    model_has_moe: bool = False,
) -> tuple[list[dict[str, float | None]], list[dict[str, Any]]]:
    samples: list[dict[str, float | None]] = []
    samples15: list[dict[str, Any]] = []
    for _ in range(int(repeats)):
        cache = DynamicCache(config=model.config)
        trace, _output = _measure_step(
            recorder,
            device,
            lambda active_cache=cache: model(
                input_ids=prompt,
                use_cache=True,
                logits_to_keep=1,
                **cache_forward_kwargs(cache_argument, active_cache),
            ),
        )
        s10, s15 = _stage_sample(trace, model_has_moe=model_has_moe)
        samples.append(s10)
        samples15.append(s15)
        del cache, _output, trace
    return samples, samples15


@torch.inference_mode()
def _measure_decode_samples(
    model: nn.Module,
    prompt: torch.LongTensor,
    *,
    repeats: int,
    decode_steps: int,
    recorder: StageTimer,
    device: torch.device,
    cache_argument: str = "cache",
    model_has_moe: bool = False,
) -> tuple[list[dict[str, float | None]], list[dict[str, Any]]]:
    samples: list[dict[str, float | None]] = []
    samples15: list[dict[str, Any]] = []
    for _ in range(int(repeats)):
        cache = DynamicCache(config=model.config)
        output = model(
            input_ids=prompt,
            use_cache=True,
            logits_to_keep=1,
            **cache_forward_kwargs(cache_argument, cache),
        )
        returned_cache = getattr(output, cache_argument, None)
        if returned_cache is not None:
            cache = returned_cache
        next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        del output
        for _ in range(int(decode_steps)):
            trace, (next_token, cache) = _measure_step(
                recorder,
                device,
                lambda active_token=next_token, active_cache=cache: _decode_step(
                    model, active_token, active_cache, cache_argument=cache_argument
                ),
            )
            s10, s15 = _stage_sample(trace, model_has_moe=model_has_moe)
            samples.append(s10)
            samples15.append(s15)
            del trace
        del cache, next_token
    return samples, samples15


@torch.inference_mode()
def _profile_model(
    model: nn.Module,
    *,
    arm: str,
    lengths: Sequence[int],
    decode_steps: int,
    warmup: int,
    repeats: int,
    device: torch.device,
    seed: int,
    adapter: BaseModelAdapter | None = None,
    cache_argument: str = "cache",
) -> dict[str, Any]:
    """Profile one arm across lengths, recording per-length failures."""
    text_config = language_model_config(model.config)
    max_positions = _model_max_positions(model)
    vocab_size = int(text_config.vocab_size)
    moe_mods = _detect_moe_modules(model)
    model_has_moe = any(bool(v) for v in moe_mods.values())
    recorder = StageTimer(device)
    rows: dict[str, Any] = {}
    with instrument_hhsa_calls(recorder), instrument_model(model, adapter, recorder):
        with _timed_backend(adapter, recorder):
            for length in lengths:
                key = str(int(length))
                try:
                    effective = _effective_length(length, max_positions, decode_steps)
                    prompt = synthesize_prompt(
                        effective,
                        vocab_size=vocab_size,
                        seed=seed + int(length),
                        device=device,
                    )
                    for _ in range(int(warmup)):
                        _run_warmup_cycle(
                            model,
                            prompt,
                            decode_steps=decode_steps,
                            cache_argument=cache_argument,
                        )

                    prefill_samples, prefill_samples15 = _measure_prefill_samples(
                        model,
                        prompt,
                        repeats=repeats,
                        recorder=recorder,
                        device=device,
                        cache_argument=cache_argument,
                        model_has_moe=model_has_moe,
                    )
                    decode_samples, decode_samples15 = _measure_decode_samples(
                        model,
                        prompt,
                        repeats=repeats,
                        decode_steps=decode_steps,
                        recorder=recorder,
                        device=device,
                        cache_argument=cache_argument,
                        model_has_moe=model_has_moe,
                    )
                    prefill = aggregate_stage_samples(
                        prefill_samples, device_type=device.type
                    )
                    prefill["stages_15"] = aggregate_stage15_samples(prefill_samples15)
                    decode = aggregate_stage_samples(
                        decode_samples, device_type=device.type
                    )
                    decode["stages_15"] = aggregate_stage15_samples(decode_samples15)
                    for record, phase in ((prefill, "prefill"), (decode, "decode")):
                        record["status"] = "ok"
                        record["phase"] = phase
                        record["arm"] = arm
                        record["requested_seq_len"] = int(length)
                        record["effective_seq_len"] = int(effective)
                        record["decode_steps"] = (
                            int(decode_steps) if phase == "decode" else 0
                        )
                        record["warmup"] = int(warmup)
                        record["repeats"] = int(repeats)
                        record["gpu_event_available"] = device.type == "cuda"
                    rows[key] = {
                        "status": "ok",
                        "requested_seq_len": int(length),
                        "effective_seq_len": int(effective),
                        "prefill": prefill,
                        "decode": decode,
                    }
                except Exception as exc:
                    message = str(exc)
                    lowered = message.lower()
                    status = (
                        "oom"
                        if isinstance(exc, torch.OutOfMemoryError)
                        or "out of memory" in lowered
                        else "error"
                    )
                    rows[key] = {
                        "status": status,
                        "requested_seq_len": int(length),
                        "reason": f"{type(exc).__name__}: {message}",
                        "prefill": None,
                        "decode": None,
                    }
                finally:
                    empty_cache(device)
    succeeded = any(row.get("status") == "ok" for row in rows.values())
    return {
        "status": "ok" if succeeded else "error",
        "arm": arm,
        "lengths": rows,
    }


# ---------------------------------------------------------------------------
# Backend and model plumbing
# ---------------------------------------------------------------------------


def build_sparse_backend(
    mode: str,
    bank: IndexerBank,
    *,
    core_kernel: str,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
    group_size: int = DEFAULT_GROUP_SIZE,
    follower_mode: str = "reuse",
    layer_mode_overrides: Mapping[int, str] | None = None,
    follower_to_leader: Mapping[int, int] | None = None,
    mandatory_sink_blocks: int = DEFAULT_MANDATORY_SINK_BLOCKS,
    fast_runtime: bool = False,
    strict_validation: bool = True,
    prefill_mode: str = "sparse",
) -> Any:
    """Instantiate the requested HHSA backend family around a shared bank."""
    if prefill_mode not in PREFILL_MODES:
        raise ValueError(f"prefill_mode must be one of {PREFILL_MODES}, got {prefill_mode!r}")
    if prefill_mode != "sparse" and mode != "phase5":
        raise ValueError(
            f"prefill_mode={prefill_mode!r} is only supported with mode='phase5', got {mode!r}"
        )
    if mode == "qsa":
        return IndexedSparseAttentionBackend(
            bank, int(token_budget), core_kernel=core_kernel
        )
    normalized_f2l = (
        {int(k): int(v) for k, v in follower_to_leader.items()}
        if follower_to_leader
        else None
    )
    if mode == "hierarchical":
        config = HierarchicalConfig(
            group_size=int(group_size),
            candidate_budget=int(candidate_budget),
            token_budget=int(token_budget),
            mandatory_sink_blocks=int(mandatory_sink_blocks),
            follower_to_leader=normalized_f2l,
        )
        return HierarchicalSparseAttentionBackend(bank, config, core_kernel=core_kernel)
    if mode == "phase5":
        config = Phase5Config(
            group_size=int(group_size),
            candidate_budget=int(candidate_budget),
            token_budget=int(token_budget),
            mandatory_sink_blocks=int(mandatory_sink_blocks),
            default_follower_mode=str(follower_mode),
            layer_mode_overrides=(
                {int(k): str(v) for k, v in layer_mode_overrides.items()}
                if layer_mode_overrides
                else None
            ),
            follower_to_leader=normalized_f2l,
            fast_runtime=bool(fast_runtime),
            strict_validation=bool(strict_validation),
            prefill_mode=str(prefill_mode),
        )
        return Phase5ReuseBackend(bank, config, core_kernel=core_kernel)
    raise ValueError(f"Unknown sparse mode {mode!r}; expected one of {SPARSE_MODES}")


def _random_indexer_bank(
    adapter: BaseModelAdapter,
    model: nn.Module,
    *,
    device: torch.device,
    block_size: int,
    seed: int,
    indexer_dtype: torch.dtype = torch.float32,
) -> IndexerBank:
    set_seed(seed)
    spec = adapter.get_model_spec(model)
    head_dim = min(64, int(spec.head_dim))
    if head_dim % 2 != 0:
        head_dim -= 1
    config = IndexerConfig(
        num_q_heads=4,
        num_k_heads=1,
        head_dim=max(2, head_dim),
        use_head_weights=True,
        positive_head_weights=True,
        use_qk_norm=True,
        rope_theta=(
            float(spec.rope_theta) if spec.rope_theta is not None else 1_000_000.0
        ),
        block_size=int(block_size),
        teacher_pool="sum",
    )
    bank = IndexerBank.from_model_spec(
        spec, config, sparse_layers=adapter.full_attention_layers(model)
    )
    bank.eval().to(device=device, dtype=indexer_dtype)
    return bank


def _load_indexer_bank(
    checkpoint: Path | None,
    adapter: BaseModelAdapter,
    model: nn.Module,
    *,
    device: torch.device,
    block_size: int,
    seed: int,
    indexer_dtype: torch.dtype = torch.float32,
) -> tuple[IndexerBank, dict[str, Any]]:
    if checkpoint is not None:
        if not Path(checkpoint).is_file():
            raise ValueError(f"Indexer checkpoint missing at {checkpoint}")
        bank, metadata = IndexerBank.load_checkpoint(Path(checkpoint), map_location=device)
        bank.eval().to(device=device, dtype=indexer_dtype)
        return bank, dict(metadata)
    bank = _random_indexer_bank(
        adapter,
        model,
        device=device,
        block_size=block_size,
        seed=seed,
        indexer_dtype=indexer_dtype,
    )
    return bank, {"source": "random_init", "quality": "not_evaluated"}


def _triton_runtime(device: torch.device) -> tuple[bool, str | None]:
    if not triton_available():
        return False, "Triton or CUDA is unavailable"
    if device.type != "cuda":
        return False, f"Triton fast path requires a CUDA device, got {device.type}"
    return True, None


def _default_dense_factory(
    *,
    host: str | None,
    model_repo: str,
    model_revision: str | None,
    model_root: Path | None,
    device: torch.device,
    dtype: torch.dtype,
) -> DenseFactory:
    def factory() -> tuple[nn.Module, Any | None]:
        if host is None:
            local_dir = (
                model_root / model_repo / model_revision
                if model_root is not None and model_revision is not None
                else None
            )
            if local_dir is not None and local_dir.is_dir():
                model = AutoModelForCausalLM.from_pretrained(
                    local_dir,
                    local_files_only=True,
                    dtype=dtype,
                    attn_implementation="sdpa",
                )
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    model_repo,
                    revision=model_revision,
                    dtype=dtype,
                    attn_implementation="sdpa",
                )
        else:
            if model_root is None:
                raise ValueError(f"host {host!r} requires --model-root")
            pinned = HOSTS[host]
            model_dir = model_root / pinned.repo / pinned.revision
            if not model_dir.is_dir():
                raise ValueError(f"Pinned weights missing at {model_dir}")
            loader = (
                AutoModelForCausalLM if pinned.remote_code else AutoModelForImageTextToText
            )
            model = loader.from_pretrained(
                model_dir,
                local_files_only=True,
                trust_remote_code=pinned.remote_code,
                dtype=dtype,
                attn_implementation="sdpa",
            )
        return model.to(device).eval(), None

    return factory


def _default_hhsa_factory(
    *,
    host: str | None,
    model_repo: str,
    model_revision: str | None,
    model_root: Path | None,
    device: torch.device,
    dtype: torch.dtype,
    query_chunk_size: int | None,
    attn_implementation: str = "eager",
) -> HhsaFactory:
    def factory() -> tuple[nn.Module, Any | None, BaseModelAdapter]:
        backbone = load_host_backbone(
            host_key=host,
            model_repo=model_repo,
            model_rev=model_revision,
            model_root=model_root,
            device=device,
            dtype=dtype,
            query_chunk_size=query_chunk_size,
            attn_implementation=attn_implementation,
        )
        return backbone.model.eval(), backbone.tokenizer, backbone.adapter

    return factory


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


# ---------------------------------------------------------------------------
# Public runner
# ---------------------------------------------------------------------------


def run_profile(
    *,
    out: Path,
    lengths: Sequence[int] | None = None,
    decode_steps: int = DEFAULT_DECODE_STEPS,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_REPEATS,
    mode: str = "phase5",
    checkpoint: Path | None = None,
    host: str | None = None,
    model_repo: str = DEFAULT_MODEL_REPO,
    model_revision: str | None = DEFAULT_MODEL_REVISION,
    model_root: Path | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    seed: int = 42,
    query_chunk_size: int | None = DEFAULT_QUERY_CHUNK_SIZE,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    candidate_budget: int = DEFAULT_CANDIDATE_BUDGET,
    block_size: int = DEFAULT_BLOCK_SIZE,
    group_size: int = DEFAULT_GROUP_SIZE,
    follower_mode: str = "reuse",
    reuse_layers: Sequence[int] | None = None,
    follower_to_leader: Mapping[int, int] | None = None,
    mandatory_sink_blocks: int = DEFAULT_MANDATORY_SINK_BLOCKS,
    fast_runtime: bool = False,
    strict_validation: bool = True,
    prefill_mode: str = "sparse",
    indexer_dtype: str = "float32",
    dense_factory: DenseFactory | None = None,
    hhsa_factory: HhsaFactory | None = None,
    indexer_bank: IndexerBank | None = None,
) -> dict[str, Any]:
    """Run the Section 5.1 profiler and write its JSON report to ``out``."""
    if mode not in SPARSE_MODES:
        raise ValueError(f"mode must be one of {SPARSE_MODES}, got {mode!r}")
    if follower_mode not in FOLLOWER_MODES:
        raise ValueError(
            f"follower_mode must be one of {FOLLOWER_MODES}, got {follower_mode!r}"
        )
    if prefill_mode not in PREFILL_MODES:
        raise ValueError(
            f"prefill_mode must be one of {PREFILL_MODES}, got {prefill_mode!r}"
        )
    if prefill_mode != "sparse" and mode != "phase5":
        raise ValueError(
            f"prefill_mode={prefill_mode!r} is only supported with mode='phase5', got {mode!r}"
        )
    if indexer_dtype not in INDEXER_DTYPES:
        raise ValueError(
            f"indexer_dtype must be one of {INDEXER_DTYPES}, got {indexer_dtype!r}"
        )
    bank_dtype = INDEXER_TORCH_DTYPES[str(indexer_dtype)]
    if int(decode_steps) < 1:
        raise ValueError(f"decode_steps must be >= 1, got {decode_steps}")
    if int(warmup) < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if int(repeats) < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if int(token_budget) < 0:
        raise ValueError(f"token_budget must be >= 0, got {token_budget}")
    if int(candidate_budget) < int(token_budget):
        raise ValueError("candidate_budget must be >= token_budget")
    if int(block_size) < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if int(group_size) < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if query_chunk_size is not None and int(query_chunk_size) <= 0:
        raise ValueError("query_chunk_size must be positive or None")
    normalized_lengths = parse_lengths(lengths)
    reuse = parse_reuse_layers(reuse_layers)
    parsed_follower_to_leader = parse_follower_to_leader(follower_to_leader)
    if reuse and mode != "phase5":
        raise ValueError("reuse_layers is only valid with mode='phase5'")
    if parsed_follower_to_leader and mode not in ("hierarchical", "phase5"):
        raise ValueError("follower_to_leader is only valid with mode='hierarchical' or 'phase5'")
    layer_mode_overrides = (
        {int(layer): "reuse" for layer in reuse} if reuse else None
    )

    set_seed(seed)
    device = torch.device(device) if device is not None else get_device()
    if dtype is None:
        dtype = torch.bfloat16 if device.type in ("cuda", "xpu") else torch.float32
    if host is not None:
        if host not in HOSTS:
            raise ValueError(f"Unknown host {host!r}; registered hosts: {sorted(HOSTS)}")
        pinned = HOSTS[host]
        model_repo, model_revision = pinned.repo, pinned.revision
        if model_root is None:
            raise ValueError(f"host {host!r} requires --model-root with pinned weights")
        model_dir = Path(model_root) / pinned.repo / pinned.revision
        if not model_dir.is_dir():
            raise ValueError(f"Pinned weights missing at {model_dir}")
    if checkpoint is not None and not Path(checkpoint).is_file():
        raise ValueError(f"Indexer checkpoint missing at {checkpoint}")
    if host is None and model_root is not None:
        if model_revision is None:
            raise ValueError("--model-root requires an explicit --revision")
        local_dir = Path(model_root) / model_repo / model_revision
        if not local_dir.is_dir():
            raise ValueError(f"Local pinned weights missing at {local_dir}")

    dense_factory = dense_factory or _default_dense_factory(
        host=host,
        model_repo=model_repo,
        model_revision=model_revision,
        model_root=model_root,
        device=device,
        dtype=dtype,
    )
    hhsa_attn_impl = "sdpa" if host is None else "eager"
    hhsa_factory = hhsa_factory or _default_hhsa_factory(
        host=host,
        model_repo=model_repo,
        model_revision=model_revision,
        model_root=model_root,
        device=device,
        dtype=dtype,
        query_chunk_size=query_chunk_size,
        attn_implementation=hhsa_attn_impl,
    )

    report: dict[str, Any] = {
        "harness": "section_5_1_stage_breakdown_profiler",
        "directive_section": "5.1",
        "phase": 7,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Full host-model prefill and 1-token decode stage breakdown; "
            "synthetic prompt tokens, not a quality evaluation. Dense SDPA is "
            "the unmodified host; HHSA arms use the same host + IndexerBank."
        ),
        "profiler_note": (
            "CUDA/ROCm stage values use event pairs; CPU stage values include "
            "the Python hook/wrapper overhead of the profiler itself. Values "
            "are measurements, never achieved speedups."
        ),
        "environment": get_environment_info(device),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "seed": int(seed),
        "host": host,
        "model_repo": model_repo,
        "model_revision": model_revision,
        "mode": mode,
        "follower_mode": follower_mode,
        "reuse_layers": list(reuse) if reuse else [],
        "lengths": normalized_lengths,
        "decode_steps": int(decode_steps),
        "warmup": int(warmup),
        "repeats": int(repeats),
        "query_chunk_size": query_chunk_size,
        "token_budget": int(token_budget),
        "candidate_budget": int(candidate_budget),
        "block_size": int(block_size),
        "group_size": int(group_size),
        "mandatory_sink_blocks": int(mandatory_sink_blocks),
        "prefill_mode": str(prefill_mode),
        "indexer_dtype": str(indexer_dtype),
        "fast_runtime": bool(fast_runtime),
        "strict_validation": bool(strict_validation),
        "triton_available": bool(triton_available()),
        "stage_keys": list(STAGE_KEYS),
        "hhsa_substage_keys": list(HHSA_SUBSTAGE_KEYS),
        "additive_stage_keys": list(ADDITIVE_STAGE_KEYS),
        "stage_definitions": {
            "backbone_qkv_o_ms": (
                "Attention-module total minus KV-cache update and HHSA backend; "
                "Q/K/V/O projections, RoPE, masks and pre/post attention glue "
                "(for dense_sdpa it also contains the host attention core)."
            ),
            "backbone_ffn_non_attn_ms": (
                "Decoder-layer total minus attention-module total; on hybrid hosts "
                "this includes GDN/short-conv mixers, MLP, norms and residuals."
            ),
            "main_kv_cache_update_ms": "Timed DynamicCache.update calls inside attention.",
            "hhsa_attention_total_ms": "Measured HHSA attention backend call (0 for dense_sdpa).",
            "indexer_proj_and_cache_ms": (
                "prepare_indexer_block_state: Indexer K projection, block compression "
                "and IndexerKVCache update."
            ),
            "indexer_score_and_select_ms": (
                "TokenIndexer score_chunk/score_candidates plus Top-K block/token "
                "selection and candidate-slot mapping."
            ),
            "candidate_cache_ms": "CandidateCache put/get/release/clear operations.",
            "core_attention_kernel_ms": "run_sparse_core_chunk core dense-mask or Triton kernel.",
            "lm_head_and_other_ms": (
                "Wall total minus decoder-layer total; embedding, final norm, LM head, "
                "sampling, launch gaps and unobserved host work."
            ),
            "hhsa_replaceable_fraction": "hhsa_attention_total_ms / wall_total_ms.",
            "amdahl_max_model_speedup": (
                "1 / max(1e-6, 1 - hhsa_replaceable_fraction); upper bound from "
                "removing the measured HHSA path, not an achieved speedup."
            ),
        },
        "amdahl_formula": "1 / max(1e-6, 1 - hhsa_replaceable_fraction)",
        "stage15_keys": list(STAGE15_KEYS),
        "cache_argument": "cache" if host is None else HOSTS[host].cache_argument,
        "arms": {},
    }

    cache_argument = str(report["cache_argument"])
    dense_model: nn.Module | None = None
    try:
        dense_model, _dense_tokenizer = dense_factory()
        dense_model = dense_model.to(device).eval()
        dense_rows = _profile_model(
            dense_model,
            arm=DENSE_ARM,
            lengths=normalized_lengths,
            decode_steps=decode_steps,
            warmup=warmup,
            repeats=repeats,
            device=device,
            seed=seed,
            cache_argument=cache_argument,
        )
        dense_rows["attn_implementation"] = str(
            getattr(dense_model.config, "_attn_implementation", "sdpa")
        )
        report["arms"][DENSE_ARM] = dense_rows
    except Exception as exc:
        report["arms"][DENSE_ARM] = {
            "status": "error",
            "reason": f"{type(exc).__name__}: {exc}",
            "lengths": {},
        }
    finally:
        del dense_model
        gc.collect()
        empty_cache(device)
    save_json(out, report)

    triton_ok, triton_reason = _triton_runtime(device)
    report["triton_runtime"] = triton_reason
    hhsa_model: nn.Module | None = None
    adapter: BaseModelAdapter | None = None
    try:
        hhsa_model, _tokenizer, adapter = hhsa_factory()
        if hasattr(adapter, "set_strict_validation"):
            adapter.set_strict_validation(strict_validation)
        hhsa_model = hhsa_model.to(device).eval()
        if query_chunk_size is not None:
            adapter.set_query_chunk_size(int(query_chunk_size))
        adapter.install(hhsa_model)
        try:
            bank = indexer_bank
            if bank is None:
                bank, bank_metadata = _load_indexer_bank(
                    checkpoint,
                    adapter,
                    hhsa_model,
                    device=device,
                    block_size=block_size,
                    seed=seed,
                    indexer_dtype=bank_dtype,
                )
            else:
                bank = bank.to(device=device, dtype=bank_dtype)
                bank_metadata = {"source": "injected"}
            actual_block_size = int(bank.config.block_size)
            report["indexer"] = {
                "checkpoint": str(checkpoint) if checkpoint is not None else None,
                "layers": list(bank.layer_indices),
                "block_size": actual_block_size,
                "head_dim": int(bank.config.head_dim),
                "dtype": str(indexer_dtype),
                "parameter_count": int(bank.parameter_count()),
                "metadata": _json_safe(bank_metadata),
            }
            report["block_size"] = actual_block_size

            for arm, kernel in ((DENSE_MASK_ARM, "dense_mask"), (TRITON_ARM, "triton")):
                if kernel == "triton" and not triton_ok:
                    report["arms"][arm] = {
                        "status": "unavailable",
                        "reason": triton_reason,
                        "lengths": {},
                    }
                    continue
                backend = build_sparse_backend(
                    mode,
                    bank,
                    core_kernel=kernel,
                    token_budget=token_budget,
                    candidate_budget=candidate_budget,
                    group_size=group_size,
                    follower_mode=follower_mode,
                    layer_mode_overrides=layer_mode_overrides,
                    follower_to_leader=parsed_follower_to_leader,
                    mandatory_sink_blocks=mandatory_sink_blocks,
                    fast_runtime=fast_runtime,
                    strict_validation=strict_validation,
                    prefill_mode=prefill_mode,
                )
                adapter.set_attention_backend(backend)
                arm_rows = _profile_model(
                    hhsa_model,
                    arm=arm,
                    lengths=normalized_lengths,
                    decode_steps=decode_steps,
                    warmup=warmup,
                    repeats=repeats,
                    device=device,
                    seed=seed,
                    adapter=adapter,
                    cache_argument=cache_argument,
                )
                arm_rows["core_kernel"] = kernel
                arm_rows["backend"] = type(backend).__name__
                arm_rows["attn_implementation"] = str(
                    getattr(hhsa_model.config, "_attn_implementation", "unknown")
                )
                if hasattr(backend, "runtime_stats"):
                    arm_rows["runtime_stats"] = dict(backend.runtime_stats)
                report["arms"][arm] = arm_rows
                save_json(out, report)
                del backend
        finally:
            adapter.uninstall(hhsa_model)
    except Exception as exc:
        if DENSE_MASK_ARM not in report["arms"]:
            report["arms"][DENSE_MASK_ARM] = {
                "status": "error",
                "reason": f"{type(exc).__name__}: {exc}",
                "lengths": {},
            }
        else:
            report["arms"][DENSE_MASK_ARM]["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        del hhsa_model
        gc.collect()
        empty_cache(device)

    required_arms = [DENSE_ARM, DENSE_MASK_ARM]
    if triton_ok:
        required_arms.append(TRITON_ARM)
    report["status"] = (
        "ok"
        if all(
            report["arms"].get(arm, {}).get("status") == "ok"
            for arm in required_arms
        )
        else "error"
    )
    save_json(out, report)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for ``python -m hhsa.eval.profile_stages``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--length",
        dest="lengths",
        type=int,
        action="append",
        default=None,
        help="Context length to profile (repeatable). Default: 2048 4096 8192 16384.",
    )
    parser.add_argument("--decode-steps", type=int, default=DEFAULT_DECODE_STEPS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--mode", choices=SPARSE_MODES, default="phase5")
    parser.add_argument(
        "--follower-mode", choices=FOLLOWER_MODES, default="reuse"
    )
    parser.add_argument(
        "--reuse-layers",
        type=str,
        default=None,
        help=(
            "Comma-separated layer indices forced to Phase 5 'reuse' follower mode "
            "(e.g. the p5_selective_reuse_g4 14-layer set)."
        ),
    )
    parser.add_argument(
        "--follower-to-leader",
        type=str,
        default=None,
        help=(
            "Comma-separated follower:leader layer pairs for explicit cross-layer "
            "sharing schedules (e.g. '11:7,19:15,23:15,31:27' for Qwen3.5-9B)."
        ),
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--host", choices=tuple(HOSTS), default=None)
    parser.add_argument("--model", dest="model_repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--revision", dest="model_revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=None,
        help="Offline root containing <repo>/<revision> pinned weights.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "xpu"), default=None)
    parser.add_argument(
        "--dtype", choices=("auto", "bfloat16", "float32"), default="auto"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--query-chunk-size", type=int, default=DEFAULT_QUERY_CHUNK_SIZE)
    parser.add_argument("--token-budget", type=int, default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument(
        "--candidate-budget", type=int, default=DEFAULT_CANDIDATE_BUDGET
    )
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE)
    parser.add_argument(
        "--mandatory-sink-blocks",
        type=int,
        default=DEFAULT_MANDATORY_SINK_BLOCKS,
    )
    parser.add_argument(
        "--prefill-mode",
        choices=PREFILL_MODES,
        default="sparse",
        help=(
            "Wave 1 Step 1c (K-1) opt-in hybrid Prefill: 'sparse' (accepted default) or "
            "'dense_sdpa' (exact causal Dense SDPA Prefill with an identically populated "
            "IndexerKVCache, Decode still sparse). 'dense_sdpa' requires --mode phase5 and "
            "takes effect together with --fast-runtime."
        ),
    )
    parser.add_argument(
        "--indexer-dtype",
        choices=INDEXER_DTYPES,
        default="float32",
        help=(
            "Wave 1 Step 1c (J3-BF16) opt-in Indexer inference dtype: 'float32' (accepted "
            "default) or 'bfloat16' (halves IndexerKVCache bytes; RoPE/norm/score math stays "
            "FP32)."
        ),
    )
    parser.add_argument(
        "--fast-runtime",
        action="store_true",
        default=False,
        help=(
            "Opt in to the Wave 1 B1/A2 Phase 5 fast runtime (compact block slots, no "
            "[B, Tq, Tk] masks, no scalar syncs). Defaults to off; automatically falls back "
            "to the general path for padded/packed inputs, batch > 1, block-size 1, or "
            "adaptive sharing."
        ),
    )
    parser.add_argument(
        "--no-strict-validation",
        action="store_true",
        default=False,
        help=(
            "Skip the per-step CandidateCache GPU-CPU torch.equal value checks and the "
            "position-contiguity probe (shape/request/chunk checks stay enforced). "
            "Opt-in only; defaults to strict validation."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        lengths = parse_lengths(args.lengths)
        reuse_layers = parse_reuse_layers(args.reuse_layers)
        follower_to_leader = parse_follower_to_leader(args.follower_to_leader)
    except ValueError as exc:
        parser.error(str(exc))
    if reuse_layers is not None and args.mode != "phase5":
        parser.error("--reuse-layers requires --mode phase5")
    if follower_to_leader is not None and args.mode not in ("hierarchical", "phase5"):
        parser.error("--follower-to-leader requires --mode hierarchical or --mode phase5")
    if args.fast_runtime and args.mode != "phase5":
        parser.error("--fast-runtime requires --mode phase5")
    if args.prefill_mode != "sparse" and args.mode != "phase5":
        parser.error(f"--prefill-mode {args.prefill_mode} requires --mode phase5")
    if args.decode_steps < 1:
        parser.error("--decode-steps must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.token_budget < 0:
        parser.error("--token-budget must be >= 0")
    if args.candidate_budget < args.token_budget:
        parser.error("--candidate-budget must be >= --token-budget")
    if args.block_size < 1:
        parser.error("--block-size must be >= 1")
    if args.group_size < 1:
        parser.error("--group-size must be >= 1")
    if args.query_chunk_size <= 0:
        parser.error("--query-chunk-size must be positive")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"--checkpoint does not exist: {args.checkpoint}")
    if args.host is not None:
        if args.model_root is None:
            parser.error(f"--host {args.host} requires --model-root")
        pinned = HOSTS[args.host]
        model_dir = args.model_root / pinned.repo / pinned.revision
        if not model_dir.is_dir():
            parser.error(f"Pinned weights missing at {model_dir}")
    try:
        device = get_device(args.device)
    except RuntimeError as exc:
        parser.error(str(exc))
    dtype: torch.dtype | None = None
    if args.dtype == "bfloat16":
        dtype = torch.bfloat16
    elif args.dtype == "float32":
        dtype = torch.float32

    report = run_profile(
        out=args.out,
        lengths=lengths,
        decode_steps=args.decode_steps,
        warmup=args.warmup,
        repeats=args.repeats,
        mode=args.mode,
        checkpoint=args.checkpoint,
        host=args.host,
        model_repo=args.model_repo,
        model_revision=args.model_revision,
        model_root=args.model_root,
        device=device,
        dtype=dtype,
        seed=args.seed,
        query_chunk_size=args.query_chunk_size,
        token_budget=args.token_budget,
        candidate_budget=args.candidate_budget,
        block_size=args.block_size,
        group_size=args.group_size,
        follower_mode=args.follower_mode,
        reuse_layers=reuse_layers,
        follower_to_leader=follower_to_leader,
        mandatory_sink_blocks=args.mandatory_sink_blocks,
        fast_runtime=bool(args.fast_runtime),
        strict_validation=not bool(args.no_strict_validation),
        prefill_mode=str(args.prefill_mode),
        indexer_dtype=str(args.indexer_dtype),
    )
    for arm, data in report["arms"].items():
        print(f"[Directive 5.1] {arm}: {data['status']}")
    print(f"[Directive 5.1] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
