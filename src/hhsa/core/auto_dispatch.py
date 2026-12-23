"""Request W Phase D7 — Model-Independent Automatic Runtime Dispatch Policy.

Selects among:
  - `native_dense_bf16`
  - `flat_hhsa_int8` / `flat_hhsa_int4`
  - `hierarchical_hhsa_int8` / `hierarchical_hhsa_int4`

Purely from measurable physical & workload quantities:
  - `available_vram_bytes` & `backbone_weight_bytes`
  - `prompt_len` & `expected_gen_len`
  - `ArchitectureProfile` layer geometry (`num_full_layers`, `num_kv_heads`, `head_dim`, `k_eq_v_shared_proj`, sliding layers)
  - Measured (or calibrated) prefill & decode latency parameters (`dense_tpot_slope_ms_per_1k`, `hhsa_dispatch_overhead_ms`, `prefill_ratio`)
  - Explicit quality-safety requirement (`require_high_precision_rerank`)

STRICT GUARANTEES:
  - ZERO hardcoded model names or model-type string switches!
  - NEVER silently replaces an explicitly requested HHSA scientific benchmark with Dense (`explicit_route_override`)!
  - Always returns the selected route, predicted VRAM, predicted TTFT & E2E latency, and exact human-readable reason!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from hhsa.core.architecture_discovery import ArchitectureProfile

DispatchRoute = Literal[
    "native_dense_bf16",
    "flat_hhsa_int8",
    "flat_hhsa_int4",
    "hierarchical_hhsa_int8",
    "hierarchical_hhsa_int4",
]


@dataclass(frozen=True)
class MeasuredLatencyModel:
    """Hardware-calibrated latency parameters (no model names — purely empirical timing coefficients)."""

    dense_base_tpot_ms: float = 67.0
    dense_tpot_slope_ms_per_1k: float = 0.286
    dense_prefill_ms_per_1k: float = 175.0
    hhsa_flat_dispatch_overhead_ms: float = 6.5
    hhsa_h3_dispatch_overhead_ms: float = 10.5
    hhsa_prefill_overhead_factor: float = 1.12  # Phase D2 streaming prefill target (~1.10-1.15x Dense)


@dataclass
class AutoDispatchDecision:
    selected_route: DispatchRoute
    explicit_override_honored: bool
    reason: str
    estimated_dense_kv_bytes: int
    estimated_selected_kv_bytes: int
    estimated_dense_e2e_ms: float
    estimated_selected_e2e_ms: float
    estimated_dense_ttft_ms: float
    estimated_selected_ttft_ms: float
    vram_headroom_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _estimate_kv_bytes_from_geometry(
    profile: ArchitectureProfile,
    *,
    total_seq_len: int,
    kv_bits: int,
    include_indexer: bool,
    block_size: int = 4,
    d_idx: int = 128,
) -> int:
    """Purely geometry-driven physical KV + Indexer byte estimator (ZERO model-name conditionals!)."""
    tot = 0
    for lp in profile.layers:
        if lp.is_native_kv_shared:
            continue
        if lp.mixer_kind == "sliding_attention":
            w = int(getattr(lp, "sliding_window_size", None) or min(total_seq_len, 1024))
            eff = min(total_seq_len, w)
            tot += 2 * int(lp.num_kv_heads or 1) * eff * int(lp.head_dim or 128) * 2
        elif lp.mixer_kind == "full_attention":
            hkv = int(lp.num_kv_heads or 1)
            hd = int(lp.head_dim or 128)
            n_tensors = 1 if (lp.k_eq_v_shared_proj and kv_bits < 16) else (1 if lp.k_eq_v_shared_proj else 2)
            bytes_per_el = 2.0 if kv_bits == 16 else (1.0625 if kv_bits == 8 else 0.5625)  # includes FP32 group scales!
            tot += int(n_tensors * hkv * total_seq_len * hd * bytes_per_el)
            if include_indexer:
                n_blk = (total_seq_len + block_size - 1) // block_size
                tot += int(n_blk * (d_idx + 4))  # INT8 block key + FP32 scale
    return tot


def select_automatic_runtime_route(
    profile: ArchitectureProfile,
    *,
    prompt_len: int,
    expected_gen_len: int,
    available_vram_bytes: int,
    backbone_weight_bytes: int,
    latency_model: MeasuredLatencyModel | None = None,
    require_high_precision_rerank: bool = True,
    explicit_route_override: DispatchRoute | None = None,
    safety_margin_bytes: int = 2 * 1024 ** 3,
) -> AutoDispatchDecision:
    """Choose the optimal runtime route from VRAM feasibility + TTFT/E2E latency (ZERO silent override!)."""
    lm = latency_model or MeasuredLatencyModel()
    total_len = int(prompt_len) + int(expected_gen_len)
    s_k = float(prompt_len) / 1000.0

    dense_kv = _estimate_kv_bytes_from_geometry(profile, total_seq_len=total_len, kv_bits=16, include_indexer=False)
    int8_kv = _estimate_kv_bytes_from_geometry(profile, total_seq_len=total_len, kv_bits=8, include_indexer=True)
    int4_kv = _estimate_kv_bytes_from_geometry(profile, total_seq_len=total_len, kv_bits=4, include_indexer=True)

    dense_ttft = lm.dense_prefill_ms_per_1k * s_k
    dense_tpot = lm.dense_base_tpot_ms + lm.dense_tpot_slope_ms_per_1k * s_k
    dense_e2e = dense_ttft + dense_tpot * expected_gen_len

    hhsa_ttft = dense_ttft * lm.hhsa_prefill_overhead_factor
    flat_tpot = lm.dense_base_tpot_ms + lm.hhsa_flat_dispatch_overhead_ms
    h3_tpot = lm.dense_base_tpot_ms + lm.hhsa_h3_dispatch_overhead_ms
    flat_e2e = hhsa_ttft + flat_tpot * expected_gen_len
    h3_e2e = hhsa_ttft + h3_tpot * expected_gen_len

    free_for_kv = int(available_vram_bytes) - int(backbone_weight_bytes) - int(safety_margin_bytes)

    def _pack(route: DispatchRoute, explicit: bool, reason: str) -> AutoDispatchDecision:
        kv_b = dense_kv if route == "native_dense_bf16" else (int4_kv if "int4" in route else int8_kv)
        ttft = dense_ttft if route == "native_dense_bf16" else hhsa_ttft
        e2e = dense_e2e if route == "native_dense_bf16" else (flat_e2e if "flat" in route else h3_e2e)
        return AutoDispatchDecision(
            selected_route=route,
            explicit_override_honored=explicit,
            reason=reason,
            estimated_dense_kv_bytes=dense_kv,
            estimated_selected_kv_bytes=kv_b,
            estimated_dense_e2e_ms=round(dense_e2e, 2),
            estimated_selected_e2e_ms=round(e2e, 2),
            estimated_dense_ttft_ms=round(dense_ttft, 2),
            estimated_selected_ttft_ms=round(ttft, 2),
            vram_headroom_bytes=free_for_kv - kv_b,
        )

    # Strict rule: NEVER silently replace an explicitly requested HHSA benchmark route!
    if explicit_route_override is not None:
        return _pack(explicit_route_override, True, f"Honoring explicit caller override `{explicit_route_override}` (no silent substitution).")

    # 1. VRAM capacity constraint: if Dense KV exceeds available VRAM budget, select compressed HHSA!
    if dense_kv > free_for_kv:
        if int8_kv <= free_for_kv:
            r: DispatchRoute = "hierarchical_hhsa_int8" if require_high_precision_rerank else "flat_hhsa_int8"
            return _pack(r, False, f"Dense KV ({dense_kv/1e9:.2f} GB) exceeds available KV VRAM ({free_for_kv/1e9:.2f} GB); INT8 HHSA fits ({int8_kv/1e9:.2f} GB).")
        r = "hierarchical_hhsa_int4" if require_high_precision_rerank else "flat_hhsa_int4"
        return _pack(r, False, f"Both Dense ({dense_kv/1e9:.2f} GB) & INT8 ({int8_kv/1e9:.2f} GB) exceed KV VRAM ({free_for_kv/1e9:.2f} GB); routing to packed INT4 HHSA ({int4_kv/1e9:.2f} GB).")

    # 2. E2E Latency (TTFT + Decode) optimization when VRAM allows both Dense & HHSA:
    cand_route: DispatchRoute = "hierarchical_hhsa_int8" if require_high_precision_rerank else "flat_hhsa_int8"
    cand_e2e = h3_e2e if require_high_precision_rerank else flat_e2e
    if cand_e2e < dense_e2e:
        return _pack(cand_route, False, f"Predicted {cand_route} E2E ({cand_e2e:.0f} ms) < Dense E2E ({dense_e2e:.0f} ms) at S={prompt_len}, gen={expected_gen_len}.")
    return _pack("native_dense_bf16", False, f"VRAM sufficient and Dense E2E ({dense_e2e:.0f} ms) <= HHSA E2E ({cand_e2e:.0f} ms) at S={prompt_len}, gen={expected_gen_len}.")
