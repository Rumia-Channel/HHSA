"""Request AB Track F (§9) — Hardware-Aware Latency, Memory & Break-Even Cost Model.

Calibrated directly to real H100 80GB measurements from Request AA Priority 2:
  - Gemma 4 12B Unified (`H_kv=1, D=512, n_global=10`, HBM3 3.35 TB/s):
      * Split-KV BF16 Dense (`B=1`): 17.849 ms @ 32K, 18.147 ms @ 64K
        -> empirical slope = +0.298 ms per +32K tokens (effective KV HBM efficiency ~64% of 3.35 TB/s!)
        -> T_fixed_model ≈ 17.55 ms (12B BF16 weights ≈ 24 GB streamed + 38 SWA layers + MLP!)
      * HHSA Stage-4 `K=4096` (`B=1`): 23.432 ms @ 32K, 23.692 ms @ 64K
        -> empirical overhead above Split-KV Dense = +5.58 ms @ 32K, +5.55 ms @ 64K!

Explicitly separates:
  T_HHSA = T_fixed_model + T_indexer + T_candidate + T_rerank + T_sparse_attention + T_reconstruction
  T_Dense = T_fixed_model + T_optimized_dense_attention

Determines break-even context length `S_breakeven` across:
  - Context length `S` (8K .. 1M)
  - Batch size `B` (1, 4, 8, 16, 32)
  - KV heads `H_kv` (1, 2, 4, 8)
  - Head dim `D` (128, 256, 512)
  - Global full-attention layers `n_global` (8, 10, 32)
  - KV precision (BF16 vs INT8 vs K8V4)
  - Hardware HBM bandwidth (A100 2.0 TB/s, H100 3.35 TB/s, B200 8.0 TB/s)
  - HHSA routing overhead scenarios (Current 5.5 ms vs Optimized Fused 1.5 ms)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelArchCostSpec:
    name: str
    params_gb_bf16: float
    n_global_layers: int
    n_kv_heads: int
    head_dim: int
    dense_kv_bytes_per_elem: float = 2.0   # BF16
    sparse_kv_bytes_per_elem: float = 1.0  # INT8 or K8V4 (~0.75B)
    indexer_bytes_per_block: int = 80
    block_size: int = 4


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    hbm_bw_tb_s: float
    hbm_eff_weights: float = 0.68
    hbm_eff_kv_splitkv: float = 0.64
    hbm_eff_sparse_gather: float = 0.35
    kernel_launch_overhead_ms: float = 0.012


GEMMA4_12B_SPEC = ModelArchCostSpec("Gemma4_12B_MQA_Hkv1", params_gb_bf16=24.0, n_global_layers=10, n_kv_heads=1, head_dim=512, sparse_kv_bytes_per_elem=1.0)
QWEN35_9B_SPEC = ModelArchCostSpec("Qwen35_9B_GQA_Hkv4", params_gb_bf16=18.0, n_global_layers=8, n_kv_heads=4, head_dim=256, sparse_kv_bytes_per_elem=0.75)
LLAMA_70B_FULL_SPEC = ModelArchCostSpec("DenseFull_70B_GQA_Hkv8", params_gb_bf16=140.0, n_global_layers=80, n_kv_heads=8, head_dim=128, sparse_kv_bytes_per_elem=1.0)
MID_12B_GQA8_SPEC = ModelArchCostSpec("FullAttn_12B_GQA_Hkv8", params_gb_bf16=24.0, n_global_layers=32, n_kv_heads=8, head_dim=128, sparse_kv_bytes_per_elem=1.0)

H100_SPEC = HardwareSpec("H100_80GB_SXM", hbm_bw_tb_s=3.35)
A100_SPEC = HardwareSpec("A100_80GB_SXM", hbm_bw_tb_s=2.00)
B200_SPEC = HardwareSpec("B200_192GB", hbm_bw_tb_s=8.00)


def estimate_decode_step_ms(
    *,
    arch: ModelArchCostSpec,
    hw: HardwareSpec,
    seq_len: int,
    batch_size: int = 1,
    k_budget: int = 4096,
    c_budget: int = 8192,
    include_oc2_summary_level: int | None = None,
    hhsa_fixed_routing_overhead_ms_per_layer: float = 0.42,
    dense_fixed_overhead_ms: float = 7.0,
) -> dict[str, Any]:
    """Estimate single decode step TPOT (ms) for Split-KV Dense vs HHSA (+ optional OC2 summary read)."""
    bw_gb_ms = hw.hbm_bw_tb_s  # 1 TB/s == 1 GB/ms!

    # Fixed model weight streaming (amortized across batch B, plus non-global layers & MLP)
    t_weights_ms = (arch.params_gb_bf16 / (bw_gb_ms * hw.hbm_eff_weights))
    # Empirical small-batch fixed overhead (SWA/GDN + layernorm + graph launch): calibrated to Gemma4 12B H100 = 17.55 ms
    t_fixed_model = t_weights_ms + dense_fixed_overhead_ms * (1.0 + 0.08 * (batch_size - 1))

    # Optimized Split-KV Dense BF16 KV streaming: 2 (K+V) * n_global * B * S * H_kv * D * bytes_per_elem
    dense_kv_gb = (
        2.0 * arch.n_global_layers * batch_size * seq_len * arch.n_kv_heads * arch.head_dim * arch.dense_kv_bytes_per_elem
    ) / 1e9
    t_dense_attn = dense_kv_gb / (bw_gb_ms * hw.hbm_eff_kv_splitkv)
    t_dense_total = t_fixed_model + t_dense_attn

    # HHSA component breakdown:
    n_blk = (seq_len + arch.block_size - 1) // arch.block_size
    # 1. Indexer Q/K projection + block scoring (streaming 80B/block per batch item per global layer)
    idx_bytes_gb = (arch.n_global_layers * batch_size * n_blk * arch.indexer_bytes_per_block) / 1e9
    t_indexer = idx_bytes_gb / (bw_gb_ms * hw.hbm_eff_kv_splitkv) + arch.n_global_layers * (0.28 * hhsa_fixed_routing_overhead_ms_per_layer)
    # 2. Candidate Top-C selection + scatter/gather indexing
    t_candidate = arch.n_global_layers * (0.22 * hhsa_fixed_routing_overhead_ms_per_layer) * (1.0 + 0.15 * (batch_size - 1))
    # 3. R1 reranking over C candidates (compressed K read + score + Top-K)
    r1_gb = (arch.n_global_layers * batch_size * min(seq_len, c_budget) * arch.n_kv_heads * arch.head_dim * arch.sparse_kv_bytes_per_elem) / 1e9
    t_rerank = r1_gb / (bw_gb_ms * hw.hbm_eff_sparse_gather) + arch.n_global_layers * (0.30 * hhsa_fixed_routing_overhead_ms_per_layer)
    # 4. Sparse attention over final K tokens (K+V compressed read)
    sp_gb = (2.0 * arch.n_global_layers * batch_size * min(seq_len, k_budget) * arch.n_kv_heads * arch.head_dim * arch.sparse_kv_bytes_per_elem) / 1e9
    t_sparse_attn = sp_gb / (bw_gb_ms * hw.hbm_eff_sparse_gather) + arch.n_global_layers * (0.20 * hhsa_fixed_routing_overhead_ms_per_layer)
    # 5. Optional OC2 / Multi-resolution omitted summary read (INT8 K+V centroids at stride r)
    if include_oc2_summary_level is not None and include_oc2_summary_level > 0:
        n_sum = (seq_len + include_oc2_summary_level - 1) // include_oc2_summary_level
        oc2_gb = (2.0 * arch.n_global_layers * batch_size * n_sum * arch.n_kv_heads * arch.head_dim * 1.0) / 1e9
        t_recon = oc2_gb / (bw_gb_ms * hw.hbm_eff_kv_splitkv) + arch.n_global_layers * 0.03
    else:
        t_recon = 0.0

    t_hhsa_total = t_fixed_model + t_indexer + t_candidate + t_rerank + t_sparse_attn + t_recon
    speedup = t_dense_total / max(1e-9, t_hhsa_total)
    dense_kv_gib = (
        2.0 * arch.n_global_layers * batch_size * seq_len * arch.n_kv_heads * arch.head_dim * arch.dense_kv_bytes_per_elem
    ) / (1024**3)
    hhsa_kv_gib = (
        2.0 * arch.n_global_layers * batch_size * seq_len * arch.n_kv_heads * arch.head_dim * arch.sparse_kv_bytes_per_elem
        + arch.n_global_layers * batch_size * n_blk * arch.indexer_bytes_per_block
    ) / (1024**3)
    if include_oc2_summary_level:
        n_sum = (seq_len + include_oc2_summary_level - 1) // include_oc2_summary_level
        hhsa_kv_gib += (2.0 * arch.n_global_layers * batch_size * n_sum * arch.n_kv_heads * arch.head_dim) / (1024**3)

    return {
        "arch": arch.name,
        "hw": hw.name,
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "k_budget": int(k_budget),
        "oc2_level": include_oc2_summary_level,
        "T_fixed_model_ms": round(t_fixed_model, 3),
        "T_dense_attn_ms": round(t_dense_attn, 3),
        "T_dense_total_ms": round(t_dense_total, 3),
        "T_indexer_ms": round(t_indexer, 3),
        "T_candidate_ms": round(t_candidate, 3),
        "T_rerank_ms": round(t_rerank, 3),
        "T_sparse_attn_ms": round(t_sparse_attn, 3),
        "T_recon_ms": round(t_recon, 3),
        "T_hhsa_total_ms": round(t_hhsa_total, 3),
        "speedup_vs_splitkv_dense": round(speedup, 4),
        "hhsa_wins_latency": bool(speedup > 1.0),
        "dense_kv_gib": round(dense_kv_gib, 3),
        "hhsa_kv_gib": round(hhsa_kv_gib, 3),
        "dense_fits_80gb_hbm": bool((arch.params_gb_bf16 / 1.07374 + dense_kv_gib) < 76.0),
    }


def run_breakeven_regime_sweep() -> dict[str, Any]:
    """Sweep architectures, batch sizes, context lengths, hardware, and fused-routing optimization."""
    rows: list[dict[str, Any]] = []
    for arch in (GEMMA4_12B_SPEC, QWEN35_9B_SPEC, MID_12B_GQA8_SPEC):
        for hw in (H100_SPEC, B200_SPEC):
            for bsz in (1, 8, 32):
                for routing_label, ovh in [("current_5.5ms", 0.42), ("fused_1.5ms", 0.11)]:
                    be_s = None
                    sample_64k = None
                    sample_256k = None
                    for sl in (16384, 32768, 65536, 131072, 262144, 524288, 1048576):
                        r = estimate_decode_step_ms(
                            arch=arch, hw=hw, seq_len=sl, batch_size=bsz, k_budget=4096, c_budget=8192,
                            include_oc2_summary_level=16, hhsa_fixed_routing_overhead_ms_per_layer=ovh,
                        )
                        if sl == 65536:
                            sample_64k = r
                        if sl == 262144:
                            sample_256k = r
                        if be_s is None and r["hhsa_wins_latency"]:
                            be_s = sl
                    rows.append({
                        "arch": arch.name,
                        "hw": hw.name,
                        "batch_size": bsz,
                        "routing_scenario": routing_label,
                        "breakeven_seq_len": be_s,
                        "speedup_64k": sample_64k["speedup_vs_splitkv_dense"] if sample_64k else None,
                        "speedup_256k": sample_256k["speedup_vs_splitkv_dense"] if sample_256k else None,
                        "dense_kv_gib_256k": sample_256k["dense_kv_gib"] if sample_256k else None,
                        "hhsa_kv_gib_256k": sample_256k["hhsa_kv_gib"] if sample_256k else None,
                        "dense_fits_80gb_256k": sample_256k["dense_fits_80gb_hbm"] if sample_256k else None,
                    })
    # Calibration check against measured H100 Gemma 4 12B Request AA P2 (32K & 64K)!
    cal_32k = estimate_decode_step_ms(arch=GEMMA4_12B_SPEC, hw=H100_SPEC, seq_len=32768, batch_size=1, k_budget=4096, c_budget=8192)
    cal_64k = estimate_decode_step_ms(arch=GEMMA4_12B_SPEC, hw=H100_SPEC, seq_len=65536, batch_size=1, k_budget=4096, c_budget=8192)
    return {
        "schema": "hhsa_request_ab_hardware_cost_model_v1",
        "h100_gemma4_calibration": {
            "measured_dense_32k_ms": 17.849, "model_dense_32k_ms": cal_32k["T_dense_total_ms"],
            "measured_dense_64k_ms": 18.147, "model_dense_64k_ms": cal_64k["T_dense_total_ms"],
            "measured_hhsa_32k_ms": 23.432,  "model_hhsa_32k_ms": cal_32k["T_hhsa_total_ms"],
            "measured_hhsa_64k_ms": 23.692,  "model_hhsa_64k_ms": cal_64k["T_hhsa_total_ms"],
        },
        "regime_sweep": rows,
    }
