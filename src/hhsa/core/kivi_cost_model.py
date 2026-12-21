"""Analytical KIVI K8V4 / K4V4 + Split-K + INT8 cost model (no measurements).

All outputs are **estimates**, `measured=False`; quantization savings alone imply
no speedup.  Compare against caller-supplied measured runs separately.  GDN,
sliding-attention, full-model projections, quantization overhead, CPU overhead,
retrieval accuracy, and prefill are excluded unless explicitly added.  KIVI key
payload is per-channel INT8/INT4; value payload is per-token INT4; actual KIVI
scale/zero-point metadata layout must be read from `KiviStaticCacheLayer`, not
assumed from a scalar.  The configurable `kivi_metadata_bytes_per_kv_token`
allows callers to supply measured or derived per-KV-token metadata bytes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

DENSE = "dense_bf16"
HHSA = "hhsa_bf16"
KIVI_K8V4 = "hhsa_kivi_k8v4"
KIVI_K4V4 = "hhsa_kivi_k4v4"
KIVI_K8V4_INT8 = "hhsa_kivi_k8v4_int8"
KIVI_K4V4_INT8 = "hhsa_kivi_k4v4_int8"
KIVI_K8V4_INT8_ADAPTIVE = "hhsa_kivi_k8v4_int8_adaptive"
KIVI_K4V4_INT8_ADAPTIVE = "hhsa_kivi_k4v4_int8_adaptive"

SCENARIOS = (
    DENSE, HHSA, KIVI_K8V4, KIVI_K4V4, KIVI_K8V4_INT8, KIVI_K4V4_INT8,
    KIVI_K8V4_INT8_ADAPTIVE, KIVI_K4V4_INT8_ADAPTIVE,
)
_KIVI_SCENARIOS = frozenset(SCENARIOS[2:])
_INT8_SCENARIOS = frozenset({KIVI_K8V4_INT8, KIVI_K4V4_INT8, KIVI_K8V4_INT8_ADAPTIVE, KIVI_K4V4_INT8_ADAPTIVE})


@dataclass(frozen=True)
class CostConfig:
    context_len: int
    k_tokens: int
    c_candidates: int | None = None
    block_size: int = 4
    num_q_heads: int = 16
    num_kv_heads: int = 1
    head_dim: int = 512
    dtype_bytes: int = 2
    splitk_num_splits: int = 16
    kivi_metadata_bytes_per_kv_token: float = 0.0
    kivi_sink_residual_tokens: int = 0
    indexer_heads: int | None = None
    indexer_head_dim: int | None = None
    int8_indexer: bool | None = None
    scaling_flops_per_token: float = 0.0  # supplied estimate, not invented
    peak_flops_per_s: float | None = None
    memory_bandwidth_bytes_per_s: float | None = None


@dataclass(frozen=True)
class CostBreakdown:
    scenario: str
    context_len: int
    k_tokens: int
    c_candidates: int
    block_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    splitk_num_splits: int
    attention_flops: float
    selection_flops_estimate: float
    dequantization_flops_estimate: float
    scaling_flops_estimate: float
    total_flops_estimate: float
    attention_kv_bytes_transfer: float
    kivi_quant_metadata_bytes_transfer: float
    kivi_sink_residual_bytes_transfer: float
    indexer_bf16_bytes_transfer: float
    indexer_int8_bytes_transfer: float
    splitk_workspace_bytes_transfer: float
    total_memory_bytes_transfer_estimate: float
    kv_splitk_workspace_bytes: int  # per layer, reserved not necessarily transferred in full
    kivi_splitk_workspace_bytes: int
    splitk_workspace_bytes: int
    indexer_cache_bytes_estimate: float
    kivi_quant_metadata_reserved_estimate: float | None = None
    compute_time_ms_estimate: float | None = None
    memory_time_ms_estimate: float | None = None
    roofline_time_ms_estimate: float | None = None
    compute_bound_estimate: bool | None = None
    memory_bound_estimate: bool | None = None
    measured: bool = False
    latency_source: str = "analytical_estimate_not_measured"

    def to_dict(self) -> dict[str, object]:
        from dataclasses import asdict
        return asdict(self)


def kivi_splitk_workspace_bytes(num_q_heads: int, head_dim: int, num_splits: int) -> int:
    """`[Hq,R,D] + [Hq,R] + [Hq,R]`, all FP32."""
    R = max(1, int(num_splits))
    return int(4 * int(num_q_heads) * R * (int(head_dim) + 2))


def kivi_key_value_bits(scenario: str, dtype_bytes: int = 2) -> tuple[float, float]:
    """Return K/V payload bits per scalar, excluding scales/zero-points."""
    if scenario in (KIVI_K8V4, KIVI_K8V4_INT8, KIVI_K8V4_INT8_ADAPTIVE):
        return 8.0, 4.0
    if scenario in (KIVI_K4V4, KIVI_K4V4_INT8, KIVI_K4V4_INT8_ADAPTIVE):
        return 4.0, 4.0
    bits = float(dtype_bytes * 8)
    return bits, bits


def _is_kivi(scenario: str) -> bool:
    return scenario in _KIVI_SCENARIOS


def _is_int8(scenario: str, override: bool | None = None) -> bool:
    return scenario in _INT8_SCENARIOS if override is None else bool(override)


def estimate_layer_decode_cost(scenario: str, cfg: CostConfig) -> CostBreakdown:
    """Per-token per-full-attention-layer analytical cost; no Dense comparison claim."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose {SCENARIOS}")
    if cfg.context_len <= 0 or cfg.k_tokens <= 0:
        raise ValueError("context_len and k_tokens must be positive")
    S = int(cfg.context_len)
    K = min(int(cfg.k_tokens), S)
    C = max(K, int(cfg.c_candidates if cfg.c_candidates is not None else K))
    D = int(cfg.head_dim); Hq = int(cfg.num_q_heads); Hkv = int(cfg.num_kv_heads)
    B = max(1, int(cfg.block_size)); R = max(1, int(cfg.splitk_num_splits)); dt = int(cfg.dtype_bytes)
    if D <= 0 or Hq <= 0 or Hkv <= 0:
        raise ValueError("heads and head_dim must be positive")
    kivi = _is_kivi(scenario)
    int8 = scenario in _INT8_SCENARIOS if cfg.int8_indexer is None else bool(cfg.int8_indexer)
    read_len = S if scenario == DENSE else K
    attention_flops = float(4 * read_len * D * Hq)  # QK^T + PV; two FMA per scalar = 2 FLOPs per FMA
    selection_flops = 0.0
    dequantization_flops = 0.0
    indexer_bf16_bytes = 0.0
    indexer_int8_bytes = 0.0
    if scenario != DENSE:
        D_idx = int(cfg.indexer_head_dim or D); H_idx = int(cfg.indexer_heads or Hq)
        C_blocks = max(1, (C + B - 1) // B); S_blocks = max(1, (S + B - 1) // B)
        # Actual leader scoring scans S blocks; rerank followers only scan C.
        # Without per-arm leader/follower ratios, use leader scans as estimate;
        # actual FLOPs, mandatory sinks/current blocks require measurement.
        scan_blocks = S_blocks
        # Selection D·Q MACs per query head per scanned block; count two FLOPs per FMA.
        selection_flops = float(2 * scan_blocks * D_idx * H_idx)
        if int8:
            # INT8 tensor-core acceleration is not claimed; only byte savings.
            indexer_int8_bytes = float(scan_blocks * D_idx + 4 * scan_blocks)
        else:
            indexer_bf16_bytes = float(scan_blocks * D_idx * dt)
        # Retained leader pool reads + top-k output separately need measurement; C
        # affects pool restriction + possible reranking, not leader initial scan.
        _ = C_blocks
    if kivi:
        key_bits, value_bits = kivi_key_value_bits(scenario, dt)
        kv_bytes_per_token = float(((key_bits + value_bits) / 8.0) * D * Hkv)
        attention_kv_bytes = float(K * kv_bytes_per_token)
        # Dequantization FLOPs are an estimate (unpack + scale + zero-point); no
        # measured kernel efficiency or tensor-core speedup is inferred.
        dequantization_flops = float(2 * K * D * Hkv)
    elif scenario == DENSE:
        attention_kv_bytes = float(2 * S * D * dt * Hkv)
    else:
        attention_kv_bytes = float(2 * K * D * dt * Hkv)
    kivi_metadata_bytes = float(K * cfg.kivi_metadata_bytes_per_kv_token * Hkv) if kivi else 0.0
    sink_residual_bytes = 0.0
    if kivi and cfg.kivi_sink_residual_tokens > 0:
        # Current KIVI sink + recent-window retention is BF16; per-token streaming
        # contribution is an explicitly configurable estimate, not a reserved total.
        sink_residual_bytes = float(2 * dt * D * Hkv * max(0, cfg.kivi_sink_residual_tokens))
    splitk_workspace = kivi_splitk_workspace_bytes(Hq, D, R) if R > 1 and (kivi or scenario != DENSE) else 0
    splitk_workspace_bytes_transfer = float(splitk_workspace * 2) if splitk_workspace else 0.0
    total_memory_bytes = (
        attention_kv_bytes + kivi_metadata_bytes + sink_residual_bytes
        + indexer_bf16_bytes + indexer_int8_bytes + splitk_workspace_bytes_transfer
    )
    scaling = float(cfg.scaling_flops_per_token if scenario != DENSE else 0.0)
    total_flops = attention_flops + selection_flops + dequantization_flops + scaling
    compute_ms = None; memory_ms = None; roofline_ms = None
    if cfg.peak_flops_per_s is not None and cfg.peak_flops_per_s > 0:
        compute_ms = total_flops / float(cfg.peak_flops_per_s) * 1000.0
    if cfg.memory_bandwidth_bytes_per_s is not None and cfg.memory_bandwidth_bytes_per_s > 0:
        memory_ms = total_memory_bytes / float(cfg.memory_bandwidth_bytes_per_s) * 1000.0
    if compute_ms is not None and memory_ms is not None:
        roofline_ms = max(compute_ms, memory_ms)
    return CostBreakdown(
        scenario=scenario, context_len=S, k_tokens=K, c_candidates=C, block_size=B,
        num_q_heads=Hq, num_kv_heads=Hkv, head_dim=D, splitk_num_splits=R,
        attention_flops=attention_flops, selection_flops_estimate=selection_flops,
        dequantization_flops_estimate=dequantization_flops, scaling_flops_estimate=scaling,
        total_flops_estimate=total_flops, attention_kv_bytes_transfer=attention_kv_bytes,
        kivi_quant_metadata_bytes_transfer=kivi_metadata_bytes,
        kivi_sink_residual_bytes_transfer=sink_residual_bytes,
        indexer_bf16_bytes_transfer=indexer_bf16_bytes, indexer_int8_bytes_transfer=indexer_int8_bytes,
        splitk_workspace_bytes_transfer=splitk_workspace_bytes_transfer,
        total_memory_bytes_transfer_estimate=total_memory_bytes,
        kv_splitk_workspace_bytes=int(splitk_workspace), kivi_splitk_workspace_bytes=int(splitk_workspace if kivi else 0),
        splitk_workspace_bytes=int(splitk_workspace), indexer_cache_bytes_estimate=indexer_bf16_bytes + indexer_int8_bytes,
        kivi_quant_metadata_reserved_estimate=None,
        compute_time_ms_estimate=compute_ms, memory_time_ms_estimate=memory_ms,
        roofline_time_ms_estimate=roofline_ms,
        compute_bound_estimate=None if roofline_ms is None else bool(compute_ms is not None and compute_ms >= (memory_ms or 0.0)),
        memory_bound_estimate=None if roofline_ms is None else bool(memory_ms is not None and memory_ms >= (compute_ms or 0.0)),
    )


def break_even_context_len(
    *, scenario: str, k_tokens: int, num_q_heads: int, head_dim: int,
    num_kv_heads: int = 1, dtype_bytes: int = 2,
    kivi_metadata_bytes_per_kv_token: float = 0.0,
    selection_bytes_per_token: float = 0.0,
    sink_residual_bytes_per_token: float = 0.0,
    splitk_workspace_bytes_per_token: float = 0.0,
    splitk_num_splits: int = 16,
) -> float:
    """Memory-payload break-even `S*`, solving `A*S = F(A,K,...)` per layer.

    `A`=Dense K/V bytes read per context token. `F`=scenario per-token K/V +
    scenario metadata + measured/supplied selection + Split-K streaming +
    sink/residual. `S*=F/A`, *not* `F/A - K`. `S* >= 1` iff `F >= A`;
    returns 0 only if `F<=0`, otherwise finite `S*=F/A`. Roofline FLOPs +
    scheduling require separate measured checks. `splitk_num_splits` does not enter `F` unless caller passes
    a measured/derived `splitk_workspace_bytes_per_token`; workspace presence
    alone need not slow memory when compute hides it.
    """
    if scenario == DENSE:
        raise ValueError("choose sparse scenario")
    D = int(head_dim); Hkv = int(num_kv_heads); K = int(k_tokens); dt = int(dtype_bytes)
    A = float(2 * D * dt * Hkv)
    if A <= 0:
        raise ValueError("Dense bytes per context token must be positive")
    if _is_kivi(scenario):
        key_bits, value_bits = kivi_key_value_bits(scenario, dt)
        kv_per_kv_token = float(((key_bits + value_bits) / 8.0) * D * Hkv)
        kv_metadata = float(kivi_metadata_bytes_per_kv_token * Hkv)
    else:
        kv_per_kv_token = float(2 * D * dt * Hkv); kv_metadata = 0.0
    F = (
        K * (kv_per_kv_token + kv_metadata) + float(selection_bytes_per_token)
        + float(sink_residual_bytes_per_token) + float(splitk_workspace_bytes_per_token)
    )
    _ = splitk_num_splits
    if F <= 0:
        return 0.0
    return F / A


def roofline_speedup_vs_dense(scenario: str, cfg: CostConfig) -> dict[str, object]:
    """Estimated Roofline speedup only, `measured=False`; same K/S/FLOPs caveats."""
    sparse = estimate_layer_decode_cost(scenario, cfg)
    dense_cfg = CostConfig(**(cfg.__dict__ | {"k_tokens": cfg.context_len}))
    dense = estimate_layer_decode_cost(DENSE, dense_cfg)
    speedup = None
    if dense.roofline_time_ms_estimate is not None and sparse.roofline_time_ms_estimate and sparse.roofline_time_ms_estimate > 0:
        speedup = dense.roofline_time_ms_estimate / sparse.roofline_time_ms_estimate
    return {"measured": False, "source": "roofline_estimate_not_measured", "speedup_vs_dense_estimate": speedup, "dense": dense.to_dict(), "sparse": sparse.to_dict()}


def check_against_historical(
    estimated: Mapping[str, float], historical_measured: Sequence[Mapping[str, float]],
    *, tolerance_rel: float = 0.25,
) -> dict[str, object]:
    """Check overlapping finite numeric fields; never relabel estimates measured."""
    comparisons: list[dict[str, object]] = []
    for row in historical_measured:
        rel_diffs: dict[str, float | None] = {}; within: dict[str, bool | None] = {}
        for key, e_raw in estimated.items():
            if key not in row or row[key] is None: continue
            try:
                e = float(e_raw); h = float(row[key])  # type: ignore[arg-type]
            except (TypeError, ValueError):
                rel_diffs[key] = None; within[key] = None; continue
            if not isfinite(e) or not isfinite(h):
                rel_diffs[key] = None; within[key] = None; continue
            rel = (e - h) / max(abs(h), 1e-12)
            rel_diffs[key] = rel; within[key] = abs(rel) <= float(tolerance_rel)
        comparisons.append({"historical_measured": dict(row), "relative_difference_estimated_vs_measured": rel_diffs, "within_tolerance": within})
    return {"checked": bool(comparisons), "measured_output": False, "tolerance_rel": float(tolerance_rel), "comparisons": comparisons}


# Break-even formula correction note: A*S* = F. `F/A`, no `-K` subtraction:
# K is already inside F; if F=K*A_kv (A_kv=A_dense for BF16 uniform KIVI K8V4?
# for KIVI F per KV-token lower than A) S*=K only in uniform-K BF16 case.
