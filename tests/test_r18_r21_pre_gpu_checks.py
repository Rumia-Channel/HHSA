"""Pre-GPU regression checks for R18–R21 (strict explicit budgets, R20 memory decomposition, R21 2x2 cells)."""

from __future__ import annotations

import pytest
import torch

from hhsa.cache.static_candidate_cache import StaticCandidateBuffer
from hhsa.eval.p8b_formal_gate import build_arg_parser
from hhsa.eval.r20_isolated_memory_bench import (
    ARM_SPECS,
    R16_GRAD_128K_C,
    R16_GRAD_128K_K,
    STAGE3_128K_C,
    STAGE3_128K_K,
    decompose_memory_components,
)

QWEN_LEADERS = (3, 7, 15, 27)
QWEN_F2L = {11: 7, 19: 15, 23: 15, 31: 27}


def test_r21_strict_explicit_budgets_blocks_implicit_follower_inheritance() -> None:
    """R15 regression: omitting L11 MUST fail-fast when strict_explicit_layer_budgets=True."""
    partial_k = {3: 16384, 7: 16384}  # missing L11 and rest
    stage4_c = {3: 16384, 7: 16384, 15: 8192, 27: 8192}
    with pytest.raises(ValueError, match="missing="):
        StaticCandidateBuffer(
            leader_layers=QWEN_LEADERS,
            follower_to_leader=QWEN_F2L,
            token_budget=8192,
            candidate_budget=32768,
            block_size=4,
            max_blocks=16384,
            device=torch.device("cpu"),
            token_budget_per_layer=partial_k,
            candidate_budget_per_leader=stage4_c,
            strict_explicit_layer_budgets=True,
        )

    # Legacy non-strict mode must explicitly audit the inherited follower
    legacy = StaticCandidateBuffer(
        leader_layers=QWEN_LEADERS,
        follower_to_leader=QWEN_F2L,
        token_budget=8192,
        candidate_budget=32768,
        block_size=4,
        max_blocks=16384,
        device=torch.device("cpu"),
        token_budget_per_layer=partial_k,
        candidate_budget_per_leader=stage4_c,
        strict_explicit_layer_budgets=False,
    )
    assert legacy.layer_token_budget(11) == 16384
    assert legacy.inherited_follower_budgets[11] == 16384


def test_r21_all_four_repaired_cells_have_exact_81920_k_and_zero_inheritance() -> None:
    """All 4 R21 2x2 cells must have exact sum(K)=81,920, C>=K, and zero inherited followers."""
    k_A = {3: 16384, 7: 16384, 11: 8192, 15: 8192, 19: 8192, 23: 8192, 27: 8192, 31: 8192}
    k_B = {3: 8192, 7: 16384, 11: 16384, 15: 8192, 19: 8192, 23: 8192, 27: 8192, 31: 8192}
    c_st4 = {3: 16384, 7: 16384, 15: 8192, 27: 8192}
    c_32k = {3: 32768, 7: 32768, 15: 32768, 27: 32768}

    for k_map, c_map in [(k_A, c_st4), (k_B, c_st4), (k_A, c_32k), (k_B, c_32k)]:
        buf = StaticCandidateBuffer(
            leader_layers=QWEN_LEADERS,
            follower_to_leader=QWEN_F2L,
            token_budget=8192,
            candidate_budget=32768,
            block_size=4,
            max_blocks=16384,
            device=torch.device("cpu"),
            token_budget_per_layer=k_map,
            candidate_budget_per_leader=c_map,
            strict_explicit_layer_budgets=True,
        )
        applied_k = {lid: buf.layer_token_budget(lid) for lid in sorted(k_map)}
        applied_c = {lid: buf.leader_c_blks(lid) * 4 for lid in QWEN_LEADERS}
        assert applied_k == k_map
        assert applied_c == c_map
        assert sum(applied_k.values()) == 81920
        assert buf.inherited_follower_budgets == {}


def test_r18_r20_arm_specs_and_memory_decomposition() -> None:
    """Verify Arm D vs Arm E exact K/C totals, C>=K, and R20 11-component memory breakdown."""
    assert sum(STAGE3_128K_K.values()) == 196608
    assert sum(R16_GRAD_128K_K.values()) == 196608
    assert sum(STAGE3_128K_C.values()) == 114688
    assert sum(R16_GRAD_128K_C.values()) == 114688
    # Documented C shift between Arm D and Arm E
    assert STAGE3_128K_C[15] == 32768 and R16_GRAD_128K_C[15] == 16384
    assert STAGE3_128K_C[27] == 16384 and R16_GRAD_128K_C[27] == 32768
    for k_map, c_map in [(STAGE3_128K_K, STAGE3_128K_C), (R16_GRAD_128K_K, R16_GRAD_128K_C)]:
        for lid in QWEN_LEADERS:
            assert c_map[lid] >= k_map[lid]
        for fid, lid in QWEN_F2L.items():
            assert c_map[lid] >= k_map[fid]
    assert len(ARM_SPECS) == 7

    mib = 1024.0**2
    comp = decompose_memory_components(
        peak_allocated_mib=35501.2,
        peak_reserved_mib=37012.0,
        nvml_summary={
            "peak_nvml_process_mib": 37400.0,
            "peak_nvml_device_mib": 37410.0,
            "steady_nvml_process_mib": 22360.0,
            "steady_nvml_device_mib": 22368.8,
            "nvml_samples_collected": 420,
        },
        model_weights_mib=17400.0,
        speed_rec={
            "kv_cache_mib": 1722.1,
            "graph_mem_delta_mib": {"median": 42.5},
            "memory_breakdown": {
                "reserved_payload_bytes": int(1538.25 * mib),
                "reserved_metadata_bytes": int(128.19 * mib),
                "reserved_sink_ring_bytes": int(6.12 * mib),
                "gdn_state_bytes": int(49.50 * mib),
                "indexer_cache_bytes": int(18.09 * mib),
                "split_k_workspace_bytes": int(0.76 * mib),
            },
        },
    )
    # Peak NVML must remain strictly distinct from steady NVML
    assert comp["peak_nvml_process_mib"] > comp["steady_nvml_process_mib"]
    assert comp["kv_payload_mib"] == pytest.approx(1538.25, abs=0.05)
    assert comp["quantization_metadata_mib"] == pytest.approx(128.19, abs=0.05)
    assert comp["temporary_allocations_mib"] > 15000.0


def test_p8b_cli_accepts_strict_explicit_and_seed_dense_flags() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(
        ["--out-dir", "/tmp/x", "--strict-explicit-budgets", "--seed-dense-from-dir", "/tmp/seed"]
    )
    assert args.strict_explicit_budgets is True
    assert str(args.seed_dense_from_dir) == "/tmp/seed"
