from __future__ import annotations

import pytest

from hhsa.core.kivi_cost_model import (
    DENSE,
    HHSA,
    KIVI_K4V4,
    KIVI_K8V4,
    KIVI_K8V4_INT8,
    KIVI_K8V4_INT8_ADAPTIVE,
    CostConfig,
    break_even_context_len,
    check_against_historical,
    estimate_layer_decode_cost,
    kivi_key_value_bits,
    kivi_splitk_workspace_bytes,
    roofline_speedup_vs_dense,
)


def cfg(scenario_len: int = 4096, k: int = 256) -> CostConfig:
    return CostConfig(context_len=scenario_len, k_tokens=k, num_q_heads=16, num_kv_heads=1, head_dim=512)


def test_kivi_k8v4_and_k4v4_exact_key_value_payload_bits_and_payload_bytes():
    assert kivi_key_value_bits(KIVI_K8V4) == (8.0, 4.0)
    assert kivi_key_value_bits(KIVI_K4V4) == (4.0, 4.0)
    assert kivi_key_value_bits(KIVI_K8V4_INT8_ADAPTIVE) == (8.0, 4.0)
    base = cfg(k=256)
    k8 = estimate_layer_decode_cost(KIVI_K8V4, base)
    k4 = estimate_layer_decode_cost(KIVI_K4V4, base)
    D = base.head_dim
    K = base.k_tokens
    kv_heads = base.num_kv_heads
    assert k8.attention_kv_bytes_transfer == pytest.approx(K * D * (8 + 4) / 8 * kv_heads)
    assert k4.attention_kv_bytes_transfer == pytest.approx(K * D * (4 + 4) / 8 * kv_heads)
    assert k4.attention_kv_bytes_transfer < k8.attention_kv_bytes_transfer < K * 2 * D * kv_heads * base.dtype_bytes


def test_dense_hhsa_and_kivi_operation_counts_memory_transfers_and_workspace():
    base = cfg(k=256)
    S = base.context_len; K = base.k_tokens; D = base.head_dim; Hq = base.num_q_heads; Hkv = base.num_kv_heads
    dense = estimate_layer_decode_cost(DENSE, base)
    sparse = estimate_layer_decode_cost(HHSA, base)
    kivi = estimate_layer_decode_cost(KIVI_K8V4, base)
    assert dense.attention_flops == pytest.approx(4 * S * D * Hq)
    assert sparse.attention_flops == pytest.approx(4 * K * D * Hq)
    assert kivi.attention_flops == pytest.approx(4 * K * D * Hq)
    assert dense.attention_kv_bytes_transfer == pytest.approx(2 * S * D * Hkv * base.dtype_bytes)
    assert sparse.attention_kv_bytes_transfer == pytest.approx(2 * K * D * Hkv * base.dtype_bytes)
    assert kivi.total_memory_bytes_transfer_estimate >= kivi.attention_kv_bytes_transfer
    assert sparse.splitk_workspace_bytes_transfer > 0
    assert sparse.splitk_workspace_bytes == kivi_splitk_workspace_bytes(Hq, D, base.splitk_num_splits)
    assert kivi.splitk_workspace_bytes == kivi_splitk_workspace_bytes(Hq, D, base.splitk_num_splits)
    assert kivi_splitk_workspace_bytes(Hq, D, 4) == int(4 * Hq * 4 * (D + 2))
    assert kivi_splitk_workspace_bytes(Hq, D, 32) == int(4 * Hq * 32 * (D + 2))


def test_int8_indexer_and_adaptive_do_not_claim_int8_compute_speedup_or_output_quality():
    base = cfg(k=256)
    normal = estimate_layer_decode_cost(KIVI_K8V4, base)
    int8 = estimate_layer_decode_cost(KIVI_K8V4_INT8, base)
    adaptive = estimate_layer_decode_cost(KIVI_K8V4_INT8_ADAPTIVE, base)
    assert int8.indexer_int8_bytes_transfer > 0
    assert int8.indexer_bf16_bytes_transfer == 0
    assert normal.indexer_bf16_bytes_transfer > 0
    assert adaptive.measured is False
    assert int8.attention_flops == normal.attention_flops
    assert int8.total_memory_bytes_transfer_estimate < normal.total_memory_bytes_transfer_estimate
    # INT8 Indexer reduces indexer payload but is not proof of tensor-core speedup.
    assert int8.scenario != normal.scenario
    assert int8.measured is False


def test_roofline_compute_memory_bound_and_speedup_all_unmeasured_estimates():
    params = {"context_len": 4096, "k_tokens": 256, "num_q_heads": 16, "head_dim": 512, "num_kv_heads": 1}
    low_bw = CostConfig(**params, peak_flops_per_s=100e12, memory_bandwidth_bytes_per_s=100e9)  # type: ignore[arg-type]
    high_bw = CostConfig(**params, peak_flops_per_s=100e12, memory_bandwidth_bytes_per_s=100e12)  # type: ignore[arg-type]
    c_low = estimate_layer_decode_cost(KIVI_K8V4, low_bw)
    c_high = estimate_layer_decode_cost(KIVI_K8V4, high_bw)
    assert c_low.roofline_time_ms_estimate is not None
    assert c_low.memory_bound_estimate or c_low.compute_bound_estimate
    assert c_high.memory_time_ms_estimate is not None
    speedup = roofline_speedup_vs_dense(KIVI_K8V4, high_bw)
    assert speedup["measured"] is False
    assert speedup["speedup_vs_dense_estimate"] is not None


def test_break_even_context_length_formula_and_boundary_conditions():
    # BF16 uniform K/S, no extra overhead: Dense S*KV = K*KV -> S*=K.
    S_star = break_even_context_len(scenario=HHSA, k_tokens=1024, num_q_heads=16, head_dim=512, num_kv_heads=1)
    assert S_star == pytest.approx(1024)
    kivi_star = break_even_context_len(scenario=KIVI_K8V4, k_tokens=1024, num_q_heads=16, head_dim=512, num_kv_heads=1)
    assert kivi_star == pytest.approx(1024 * 12 / 32)  # key 1 + value .5 vs BF16 K/V key+value 4 bytes
    k4_star = break_even_context_len(scenario=KIVI_K4V4, k_tokens=1024, num_q_heads=16, head_dim=512, num_kv_heads=1)
    assert k4_star == pytest.approx(1024 * 8 / 32)   # key .5 + value .5 vs BF16 K/V key+value 4 bytes
    overhead_star = break_even_context_len(scenario=HHSA, k_tokens=1, num_q_heads=1, head_dim=1, num_kv_heads=1, dtype_bytes=1, selection_bytes_per_token=4.0)
    assert overhead_star == pytest.approx(3.0)  # F/A=S*, A=2, F=K*KV2 + overhead4 = 6
    with pytest.raises(ValueError):
        break_even_context_len(scenario=DENSE, k_tokens=1, num_q_heads=1, head_dim=1)


def test_leader_scans_full_context_s_blocks_not_only_c_pool_and_splitk_r1_has_no_workspace():
    base = CostConfig(context_len=128 * 1024, k_tokens=16 * 1024, c_candidates=16 * 1024, block_size=4, num_q_heads=16, head_dim=512, num_kv_heads=1, splitk_num_splits=1)
    cost = estimate_layer_decode_cost(KIVI_K8V4, base); B = base.block_size; S_blocks = base.context_len // B; D_idx = base.head_dim; H_idx = base.num_q_heads
    assert cost.selection_flops_estimate == pytest.approx(2 * S_blocks * D_idx * H_idx)
    assert cost.selection_flops_estimate != pytest.approx(2 * ((base.c_candidates + B - 1) // B) * D_idx * H_idx)
    assert cost.splitk_workspace_bytes == 0 and cost.splitk_workspace_bytes_transfer == 0
    sink = estimate_layer_decode_cost(KIVI_K8V4, CostConfig(context_len=128 * 1024, k_tokens=256, kivi_sink_residual_tokens=132, num_q_heads=1, head_dim=512))
    per_token = 2 * sink.num_kv_heads * sink.head_dim * 2; assert sink.kivi_sink_residual_bytes_transfer == pytest.approx(132 * per_token); assert sink.kivi_sink_residual_bytes_transfer != pytest.approx(132 * per_token / base.context_len)


def test_synthetic_break_even_condition_matches_bytes():
    A = 32.0; F = 8.0; S_star = F / A
    assert S_star == pytest.approx(0.25)
    assert A * S_star == pytest.approx(F)


def test_historical_consistency_never_upgrades_measured_and_reports_mismatch():
    check = check_against_historical(
        {"tpot_ms": 10.0, "peak_vram_mib": 100.0, "extra": 1.0},
        [{"tpot_ms": 11.0, "peak_vram_mib": 50.0, "source": "historical"}],
        tolerance_rel=0.25,
    )
    assert check["checked"] is True and check["measured_output"] is False
    comp = check["comparisons"][0]  # type: ignore[index]
    assert comp["within_tolerance"]["tpot_ms"] is True  # type: ignore[index]
    assert comp["within_tolerance"]["peak_vram_mib"] is False  # type: ignore[index]
    assert check_against_historical({"tpot_ms": 1.0}, [], )["checked"] is False
