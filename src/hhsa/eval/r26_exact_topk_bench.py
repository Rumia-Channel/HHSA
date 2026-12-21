"""R26 — GPU Exact Top-K Verification (All 10 Criteria) & Latency Benchmark Suite.

Compares on live GPU (and CPU unit mode):
  1. torch_topk                (b8834d1 frozen baseline: sorted=True)
  2. torch_topk_unsorted       (sorted=False when K==C; sorted pool only when K<C)
  3. exact_triton_radix_hist   (2048-bin Triton exact radix-histogram Top-K, CUDA-Graph safe)
  4. exact_hierarchical_2stage (2-stage chunked exact lower-bound Top-K)
  5. approx_blockwise_topm     (explicitly segregated approximate arm: is_exact=False)
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from hhsa.kernels.triton_exact_topk import (
    allocate_exact_topk_workspace,
    r26_select_from_packed,
)
from hhsa.kernels.triton_fused_selection import pack_scores_and_ids


def _make_packed(scores: torch.Tensor, *, valid_len: int, sink_blocks: int = 1) -> torch.Tensor:
    n = int(scores.numel())
    device = scores.device
    ids = torch.arange(n, dtype=torch.int32, device=device)
    valid = ids < int(valid_len)
    s = torch.where(valid, scores.to(torch.float32), torch.full_like(scores, float("-inf")))
    v_ids = torch.where(valid, ids, torch.full_like(ids, -1))
    return pack_scores_and_ids(s, v_ids, mandatory_sink_blocks=sink_blocks)


def run_ten_correctness_checks(device: torch.device) -> dict[str, Any]:
    """Verify all 10 R26 correctness requirements across exact modes (never conflates CPU with GPU)."""
    g = torch.Generator(device="cpu").manual_seed(2026)
    exact_modes = ("torch_topk_unsorted", "exact_triton_radix_hist", "exact_hierarchical_2stage")
    checks: dict[str, Any] = {}
    all_passed = True

    test_cases = [
        ("1_standard_gaussian_N16384_C4096_K4096", torch.randn(16384, generator=g), 16000, 4096, 4096),
        ("2_tie_breaking_all_equal_N4096_C512_K512", torch.ones(4096), 4000, 512, 512),
        ("3_heavy_duplicate_quantized_N16384_C4096_K2048", torch.randint(-8, 8, (16384,), generator=g).float(), 16384, 4096, 2048),
        ("4_all_negative_scores_N8192_C2048_K2048", -torch.abs(torch.randn(8192, generator=g)) - 1.0, 8000, 2048, 2048),
        ("5_boundary_valid_lt_C_N4096_C2048_K1024", torch.randn(4096, generator=g), 777, 2048, 1024),
        ("6_variable_C_gt_K_leader_follower_N32768_C8192_K4096", torch.randn(32768, generator=g), 32768, 8192, 4096),
        ("7_invalid_and_padded_slots_N8192_C2048_K2048", torch.randn(8192, generator=g), 3111, 2048, 2048),
    ]

    for cname, raw_scores, valid_len, c_b, k_b in test_cases:
        packed = _make_packed(raw_scores.to(device), valid_len=valid_len, sink_blocks=1)
        q_pos = torch.tensor([valid_len * 4 - 1], dtype=torch.int64, device=device)
        ref = r26_select_from_packed(
            packed, q_pos, k_blks=k_b, c_blks=c_b, token_budget=k_b * 4, block_size=4, topk_mode="torch_topk"
        )
        ref_pool_set = set(ref.pool_block_slots.reshape(-1).tolist())
        ref_sel_set = set(ref.sel_block_slots.reshape(-1).tolist())
        ref_tok_set = set(ref.token_slots.reshape(-1).tolist())

        c_res: dict[str, Any] = {"passed": True, "modes": {}}
        for mode in exact_modes:
            ws = allocate_exact_topk_workspace(packed.numel(), c_b, device) if mode == "exact_triton_radix_hist" else None
            out = r26_select_from_packed(
                packed, q_pos, k_blks=k_b, c_blks=c_b, token_budget=k_b * 4, block_size=4, topk_mode=mode, radix_workspace=ws  # type: ignore[arg-type]
            )
            pool_ok = set(out.pool_block_slots.reshape(-1).tolist()) == ref_pool_set
            sel_ok = set(out.sel_block_slots.reshape(-1).tolist()) == ref_sel_set
            tok_ok = set(out.token_slots.reshape(-1).tolist()) == ref_tok_set
            # Leader/follower slice check: pool[:k_b] must equal ref_sel_set when k_b < c_b!
            lf_ok = set(out.pool_block_slots.reshape(-1)[:k_b].tolist()) == ref_sel_set
            ok = pool_ok and sel_ok and tok_ok and lf_ok
            if not ok:
                c_res["passed"] = False
                all_passed = False
            c_res["modes"][mode] = {
                "passed": ok,
                "pool_set_exact": pool_ok,
                "sel_set_exact": sel_ok,
                "tok_set_exact": tok_ok,
                "leader_follower_slice_exact": lf_ok,
                "workspace_bytes": ws.allocated_bytes() if ws is not None else 0,
            }
        checks[cname] = c_res

    # Check 8: Approx arm explicitly reports recall vs exact (never claimed exact!)
    packed_big = _make_packed(torch.randn(32768, generator=g).to(device), valid_len=32768, sink_blocks=1)
    q_pos_big = torch.tensor([131071], dtype=torch.int64, device=device)
    ref_big = r26_select_from_packed(packed_big, q_pos_big, k_blks=4096, c_blks=8192, token_budget=16384, block_size=4, topk_mode="torch_topk")
    approx_big = r26_select_from_packed(packed_big, q_pos_big, k_blks=4096, c_blks=8192, token_budget=16384, block_size=4, topk_mode="approx_blockwise_topm")
    ref_s = set(ref_big.sel_block_slots.reshape(-1).tolist())
    app_s = set(approx_big.sel_block_slots.reshape(-1).tolist())
    checks["8_segregated_approx_recall_audit"] = {
        "is_exact": False,
        "recall_vs_exact": round(len(ref_s & app_s) / max(1, len(ref_s)), 5),
    }

    # Check 9 & 10: CUDA Graph capture + replay parity (GPU only)
    if device.type == "cuda":
        cg_res: dict[str, Any] = {}
        for mode in ("torch_topk", "torch_topk_unsorted", "exact_triton_radix_hist"):
            ws = allocate_exact_topk_workspace(32768, 8192, device) if mode == "exact_triton_radix_hist" else None
            tok_buf = torch.empty((16384,), dtype=torch.int32, device=device)
            # Warmup
            for _ in range(3):
                _ = r26_select_from_packed(packed_big, q_pos_big, k_blks=4096, c_blks=8192, token_budget=16384, block_size=4, topk_mode=mode, radix_workspace=ws, token_buf=tok_buf)  # type: ignore[arg-type]
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_out = r26_select_from_packed(packed_big, q_pos_big, k_blks=4096, c_blks=8192, token_budget=16384, block_size=4, topk_mode=mode, radix_workspace=ws, token_buf=tok_buf)  # type: ignore[arg-type]
            graph.replay()
            torch.cuda.synchronize()
            cg_ok = set(g_out.sel_block_slots.reshape(-1).tolist()) == ref_s
            if not cg_ok:
                all_passed = False
            cg_res[mode] = {"cuda_graph_captured": True, "replay_exact_match": cg_ok}
        checks["9_10_cuda_graph_capture_and_replay_parity"] = cg_res

    return {"all_exact_passed": all_passed, "device": str(device), "checks": checks}


def run_gpu_latency_bench(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {}
    g = torch.Generator(device="cpu").manual_seed(777)
    shapes = [
        ("64K_K16K_C16K_eq", 16384, 4096, 4096),
        ("64K_K8K_C8K_eq", 16384, 2048, 2048),
        ("64K_K8K_C32K_lt", 16384, 2048, 8192),
        ("128K_K32K_C32K_eq", 32768, 8192, 8192),
        ("128K_K16K_C16K_eq", 32768, 4096, 4096),
        ("128K_K16K_C32K_lt", 32768, 4096, 8192),
    ]
    modes = ("torch_topk", "torch_topk_unsorted", "exact_triton_radix_hist", "approx_blockwise_topm")
    bench: dict[str, Any] = {}
    for sname, n_b, k_b, c_b in shapes:
        packed = _make_packed(torch.randn(n_b, generator=g).to(device), valid_len=n_b, sink_blocks=1)
        q_pos = torch.tensor([n_b * 4 - 1], dtype=torch.int64, device=device)
        row: dict[str, Any] = {}
        for mode in modes:
            ws = allocate_exact_topk_workspace(n_b, c_b, device) if mode == "exact_triton_radix_hist" else None
            tok_buf = torch.empty((k_b * 4,), dtype=torch.int32, device=device)
            for _ in range(15):
                _ = r26_select_from_packed(packed, q_pos, k_blks=k_b, c_blks=c_b, token_budget=k_b * 4, block_size=4, topk_mode=mode, radix_workspace=ws, token_buf=tok_buf)  # type: ignore[arg-type]
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _ = r26_select_from_packed(packed, q_pos, k_blks=k_b, c_blks=c_b, token_budget=k_b * 4, block_size=4, topk_mode=mode, radix_workspace=ws, token_buf=tok_buf)  # type: ignore[arg-type]
            torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            us: list[float] = []
            for _ in range(100):
                ev0.record()
                graph.replay()
                ev1.record()
                torch.cuda.synchronize()
                us.append(float(ev0.elapsed_time(ev1)) * 1000.0)
            row[mode] = {
                "median_us": round(statistics.median(us), 2),
                "mean_us": round(statistics.mean(us), 2),
                "std_us": round(statistics.pstdev(us), 2),
                "workspace_bytes": ws.allocated_bytes() if ws is not None else 0,
            }
        base_us = row["torch_topk"]["median_us"]
        for mode in modes:
            row[mode]["speedup_vs_torch_topk_x"] = round(base_us / max(1e-6, row[mode]["median_us"]), 3)
        bench[sname] = row
    return bench


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="R26 Exact Top-K GPU Correctness & Latency Benchmark")
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    checks = run_ten_correctness_checks(device)
    lat = run_gpu_latency_bench(device)
    payload = {
        "schema": "hhsa_r26_exact_topk_bench_v1",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "correctness_checks": checks,
        "gpu_latency_benchmarks": lat,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"R26 COMPLETE: all_exact_passed={checks['all_exact_passed']} elapsed={payload['elapsed_s']}s out={args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
