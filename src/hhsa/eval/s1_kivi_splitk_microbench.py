"""Phase 1 GPU Microbenchmark: Split-K=1/2/4/8 evaluation for KIVI K8V4 & K4V4 Sparse Decode.

Measures on the target GPU (Qwen3.5-9B-Base geometry: Hq=16, Hkv=4, D=256, Ksel=512, 8 full-attn layers):
  - Latency (per-layer & 8-layer projected, median/std under CUDA Graph replay)
  - Stage 1 vs Stage 2 (Reduction overhead)
  - Occupancy / Grid blocks, Register count & Register Spilling (via Triton compiled metadata)
  - Static Workspace bytes
  - Multi-boundary (140-step, 3x G=64) CUDA Graph vs Eager numerical parity & Split-K vs Non-Split-K parity
  - Selects optimal `num_splits` for K8V4 and K4V4 (retains non-Split-K=1 if no real speedup).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from hhsa.cache.hybrid_kivi_static_cache import KiviStaticCacheLayer
from hhsa.cache.quantized_kv_cache import QuantizedKVConfig
from hhsa.kernels.triton_kivi_static_graph import (
    _static_kivi_sparse_attn_decode_kernel,
    _static_kivi_sparse_attn_splitk_reduce_kernel,
    _static_kivi_sparse_attn_splitk_stage1_kernel,
    allocate_kivi_splitk_workspace,
    static_kivi_decode_append_and_flush,
    triton_kivi_static_sparse_attention,
)
from hhsa.kernels.triton_sparse import triton_sparse_attention


def _extract_triton_compile_stats(jit_fn: Any) -> dict[str, Any]:
    """Read register count, spill count, and shared memory from the last compiled Triton kernel."""
    cache = getattr(jit_fn, "cache", None)
    if not isinstance(cache, dict) or not cache:
        return {}
    # Find the most recently compiled kernel in the device cache
    last_compiled = None
    for dev_cache in cache.values():
        if isinstance(dev_cache, dict) and dev_cache:
            last_compiled = list(dev_cache.values())[-1]
    if last_compiled is None:
        return {}
    md = getattr(last_compiled, "metadata", None)
    return {
        "n_regs": getattr(last_compiled, "n_regs", None),
        "n_spills": getattr(last_compiled, "n_spills", None),
        "shared_bytes": getattr(md, "shared", None) if md is not None else None,
        "num_warps": getattr(md, "num_warps", None) if md is not None else None,
        "num_stages": getattr(md, "num_stages", None) if md is not None else None,
    }


def _time_cuda_graph_fn(fn, *, warmup: int = 15, iters: int = 80, repeats: int = 7) -> dict[str, float]:
    """Capture `fn()` in a CUDA Graph and time `iters` replays across `repeats` trials."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    samples_us: list[float] = []
    for _ in range(repeats):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(iters):
            g.replay()
        ev1.record()
        torch.cuda.synchronize()
        samples_us.append((ev0.elapsed_time(ev1) * 1000.0) / iters)

    med = statistics.median(samples_us)
    std = statistics.stdev(samples_us) if len(samples_us) > 1 else 0.0
    return {
        "median_us": round(med, 3),
        "std_us": round(std, 3),
        "min_us": round(min(samples_us), 3),
        "max_us": round(max(samples_us), 3),
        "projected_8layer_ms": round((med * 8.0) / 1000.0, 4),
    }


def _build_layer(
    key_bits: int,
    value_bits: int,
    *,
    seq_len: int,
    max_cache_len: int,
    hkv: int,
    d: int,
    device: torch.device,
) -> KiviStaticCacheLayer:
    cfg = QuantizedKVConfig(
        bits=8,
        group_size=64,
        key_bits=key_bits,
        value_bits=value_bits,
        key_quant_axis="per_channel",
        value_quant_axis="per_token",
        quantize_recent_window=128,
        sink_tokens=4,
    )
    layer = KiviStaticCacheLayer(kivi_config=cfg, layer_idx=3, max_cache_len=max_cache_len)
    g = torch.Generator(device=device).manual_seed(1234)
    k_pre = torch.randn((1, hkv, seq_len, d), dtype=torch.bfloat16, device=device, generator=g) * 0.2
    v_pre = torch.randn((1, hkv, seq_len, d), dtype=torch.bfloat16, device=device, generator=g) * 0.2
    layer.update(k_pre, v_pre)
    return layer


def _verify_multiboundary_graph_parity(
    key_bits: int,
    value_bits: int,
    num_splits: int,
    *,
    seq_len: int,
    steps: int,
    hq: int,
    hkv: int,
    d: int,
    ksel: int,
    device: torch.device,
) -> dict[str, Any]:
    """Verify 140-step continuous decode across >=2 quantization boundaries: Graph vs Eager & vs Split-K=1."""
    max_cache_len = seq_len + steps + 16
    layer_eager = _build_layer(key_bits, value_bits, seq_len=seq_len, max_cache_len=max_cache_len, hkv=hkv, d=d, device=device)
    layer_graph = _build_layer(key_bits, value_bits, seq_len=seq_len, max_cache_len=max_cache_len, hkv=hkv, d=d, device=device)
    layer_ref1 = _build_layer(key_bits, value_bits, seq_len=seq_len, max_cache_len=max_cache_len, hkv=hkv, d=d, device=device)

    scaling = 1.0 / math.sqrt(d)
    gen = torch.Generator(device=device).manual_seed(999)
    q_seq = torch.randn((steps, 1, hq, 1, d), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
    k_seq = torch.randn((steps, 1, hkv, 1, d), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
    v_seq = torch.randn((steps, 1, hkv, 1, d), dtype=torch.bfloat16, device=device, generator=gen) * 0.2

    # Build deterministic slots covering sink + quantized + recent window
    base_slots = torch.linspace(0, seq_len - 1, steps=ksel, device=device).long().view(1, 1, ksel)

    ws_eager = allocate_kivi_splitk_workspace(hq, d, num_splits, device) if num_splits > 1 else None
    ws_graph = allocate_kivi_splitk_workspace(hq, d, num_splits, device) if num_splits > 1 else None

    # Static buffers for graph capture
    q_in = torch.empty((1, hq, 1, d), dtype=torch.bfloat16, device=device)
    k_in = torch.empty((1, hkv, 1, d), dtype=torch.bfloat16, device=device)
    v_in = torch.empty((1, hkv, 1, d), dtype=torch.bfloat16, device=device)
    slots_in = base_slots.clone()
    out_g = torch.empty((1, hq, 1, d), dtype=torch.bfloat16, device=device)

    # Warmup & rollback before capture
    snap = layer_graph.snapshot_state()
    q_in.copy_(q_seq[0])
    k_in.copy_(k_seq[0])
    v_in.copy_(v_seq[0])
    for _ in range(3):
        layer_graph.update(k_in, v_in)
        triton_kivi_static_sparse_attention(
            q_in, layer_graph, slots_in, scaling=scaling, num_splits=num_splits, splitk_workspace=ws_graph, out=out_g
        )
    torch.cuda.synchronize()
    layer_graph.restore_state_inplace(snap)

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        layer_graph.update(k_in, v_in)
        triton_kivi_static_sparse_attention(
            q_in, layer_graph, slots_in, scaling=scaling, num_splits=num_splits, splitk_workspace=ws_graph, out=out_g
        )
    torch.cuda.synchronize()
    layer_graph.restore_state_inplace(snap)

    q_start_groups = int(layer_graph.quant_len_buf.item()) // layer_graph.group_size
    max_graph_vs_eager = 0.0
    max_vs_split1 = 0.0

    for t in range(steps):
        # Eager split-K
        layer_eager.update(k_seq[t], v_seq[t])
        out_e = triton_kivi_static_sparse_attention(
            q_seq[t], layer_eager, base_slots, scaling=scaling, num_splits=num_splits, splitk_workspace=ws_eager
        )
        # Reference non-split-K (num_splits=1)
        layer_ref1.update(k_seq[t], v_seq[t])
        out_r1 = triton_kivi_static_sparse_attention(
            q_seq[t], layer_ref1, base_slots, scaling=scaling, num_splits=1
        )
        # Graph replay
        q_in.copy_(q_seq[t])
        k_in.copy_(k_seq[t])
        v_in.copy_(v_seq[t])
        cg.replay()

        d_ge = float((out_g.float() - out_e.float()).abs().max().item())
        d_r1 = float((out_g.float() - out_r1.float()).abs().max().item())
        if d_ge > max_graph_vs_eager:
            max_graph_vs_eager = d_ge
        if d_r1 > max_vs_split1:
            max_vs_split1 = d_r1

    q_end_groups = int(layer_graph.quant_len_buf.item()) // layer_graph.group_size
    boundaries_crossed = q_end_groups - q_start_groups
    return {
        "steps": steps,
        "boundaries_crossed": boundaries_crossed,
        "graph_vs_eager_max_abs_diff": max_graph_vs_eager,
        "graph_vs_eager_exact": max_graph_vs_eager == 0.0,
        "splitk_vs_non_splitk_max_abs_diff": max_vs_split1,
        "parity_ok": (max_graph_vs_eager == 0.0 and max_vs_split1 <= 2e-2 and boundaries_crossed >= 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="KIVI Split-K=1/2/4/8 GPU Microbenchmark")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 32768])
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8])
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    num_sms = int(props.multi_processor_count)

    hq, hkv, d, ksel = 16, 4, 256, 512
    scaling = 1.0 / math.sqrt(d)

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "gpu_name": props.name,
        "num_sms": num_sms,
        "geometry": {"hq": hq, "hkv": hkv, "head_dim": d, "ksel": ksel, "full_attn_layers": 8},
        "bf16_sparse_baseline": {},
        "modes": {},
        "recommendations": {},
    }

    # Measure BF16 Triton Sparse Attention baseline on the exact same GPU
    q_bf16 = torch.randn((1, hq, 1, d), dtype=torch.bfloat16, device=device) * 0.2
    for seq_len in args.lengths:
        k_bf16 = torch.randn((1, hkv, seq_len + 16, d), dtype=torch.bfloat16, device=device) * 0.2
        v_bf16 = torch.randn((1, hkv, seq_len + 16, d), dtype=torch.bfloat16, device=device) * 0.2
        slots = torch.linspace(0, seq_len - 1, steps=ksel, device=device).to(torch.int32).view(1, 1, ksel)
        bf16_t = _time_cuda_graph_fn(lambda: triton_sparse_attention(q_bf16, k_bf16, v_bf16, slots, scaling=scaling))
        report["bf16_sparse_baseline"][str(seq_len)] = bf16_t
        del k_bf16, v_bf16
    torch.cuda.empty_cache()

    for mode_name, (kb, vb) in (("kivi_k8v4", (8, 4)), ("kivi_k4v4", (4, 4))):
        report["modes"][mode_name] = {"lengths": {}, "multiboundary_parity": {}}
        for seq_len in args.lengths:
            layer = _build_layer(kb, vb, seq_len=seq_len, max_cache_len=seq_len + 256, hkv=hkv, d=d, device=device)
            q = torch.randn((1, hq, 1, d), dtype=torch.bfloat16, device=device) * 0.2
            slots = torch.linspace(0, seq_len - 1, steps=ksel, device=device).to(torch.int32).view(1, 1, ksel)
            out_buf = torch.empty_like(q)

            split_results: dict[str, Any] = {}
            for ns in args.splits:
                ws = allocate_kivi_splitk_workspace(hq, d, ns, device) if ns > 1 else None
                # Warmup compile + measure total attention
                total_t = _time_cuda_graph_fn(
                    lambda: triton_kivi_static_sparse_attention(
                        q, layer, slots, scaling=scaling, num_splits=ns, splitk_workspace=ws, out=out_buf
                    )
                )

                # Separate reduction timing for ns > 1
                reduce_t = None
                stage1_stats = {}
                reduce_stats = {}
                if ns == 1:
                    stage1_stats = _extract_triton_compile_stats(_static_kivi_sparse_attn_decode_kernel)
                else:
                    stage1_stats = _extract_triton_compile_stats(_static_kivi_sparse_attn_splitk_stage1_kernel)
                    reduce_stats = _extract_triton_compile_stats(_static_kivi_sparse_attn_splitk_reduce_kernel)
                    assert ws is not None
                    block_d = 1 << (d - 1).bit_length()
                    reduce_t = _time_cuda_graph_fn(
                        lambda: _static_kivi_sparse_attn_splitk_reduce_kernel[(hq,)](
                            ws.partial_acc, ws.partial_m, ws.partial_l,
                            out_buf,
                            ws.partial_acc.stride(0), ws.partial_acc.stride(1), ws.partial_acc.stride(2),
                            ws.partial_m.stride(0), ws.partial_m.stride(1),
                            ws.partial_l.stride(0), ws.partial_l.stride(1),
                            out_buf.stride(1), out_buf.stride(3),
                            NUM_SPLITS=ns, D=d, BLOCK_D=block_d, num_warps=4,
                        )
                    )

                grid_blocks = hq * ns
                sm_wave_coverage = round(grid_blocks / num_sms, 3)
                entry: dict[str, Any] = {
                    "num_splits": ns,
                    "grid_blocks": grid_blocks,
                    "sm_wave_coverage": sm_wave_coverage,
                    "workspace_bytes": ws.bytes() if ws is not None else 0,
                    "total_timing": total_t,
                    "stage1_compile": stage1_stats,
                }
                if reduce_t is not None:
                    entry["reduce_timing"] = reduce_t
                    entry["reduce_overhead_pct"] = round(
                        100.0 * reduce_t["median_us"] / max(1e-6, total_t["median_us"]), 2
                    )
                    entry["reduce_compile"] = reduce_stats
                split_results[str(ns)] = entry

            # Add speedup vs ns=1
            base_us = split_results["1"]["total_timing"]["median_us"]
            for ns_str, entry in split_results.items():
                cur_us = entry["total_timing"]["median_us"]
                entry["speedup_vs_split1"] = round(base_us / max(1e-6, cur_us), 4)
                entry["delta_8layer_ms_vs_split1"] = round(((cur_us - base_us) * 8.0) / 1000.0, 4)

            report["modes"][mode_name]["lengths"][str(seq_len)] = split_results
            del layer
            torch.cuda.empty_cache()

        # Verify 140-step multi-boundary CUDA Graph parity for each Split-K at L=4096
        for ns in args.splits:
            report["modes"][mode_name]["multiboundary_parity"][str(ns)] = _verify_multiboundary_graph_parity(
                kb, vb, ns, seq_len=4096, steps=140, hq=hq, hkv=hkv, d=d, ksel=ksel, device=device
            )

        # Recommend best num_splits at L=32768 (require >= 2% speedup & parity_ok)
        ref_len = str(max(args.lengths))
        best_ns = 1
        best_us = report["modes"][mode_name]["lengths"][ref_len]["1"]["total_timing"]["median_us"]
        for ns in args.splits:
            if not report["modes"][mode_name]["multiboundary_parity"][str(ns)]["parity_ok"]:
                continue
            cand_us = report["modes"][mode_name]["lengths"][ref_len][str(ns)]["total_timing"]["median_us"]
            if cand_us < best_us * 0.98:
                best_us = cand_us
                best_ns = ns
        base_us_ref = report["modes"][mode_name]["lengths"][ref_len]["1"]["total_timing"]["median_us"]
        report["recommendations"][mode_name] = {
            "selected_num_splits": best_ns,
            "ref_seq_len": int(ref_len),
            "speedup_vs_split1": round(base_us_ref / max(1e-6, best_us), 4),
            "projected_8layer_saving_ms": round(((base_us_ref - best_us) * 8.0) / 1000.0, 4),
        }

    report["process_status"] = "ok"
    all_parity_ok = all(
        report["modes"][m]["multiboundary_parity"][str(ns)]["parity_ok"]
        for m in ("kivi_k8v4", "kivi_k4v4")
        for ns in args.splits
    )
    report["quality_gate"] = {
        "passed": all_parity_ok,
        "checks": {"all_splitk_multiboundary_parity_ok": all_parity_ok},
        "failed_checks": [] if all_parity_ok else ["all_splitk_multiboundary_parity_ok"],
    }

    out_path = args.out_dir / "s1_kivi_splitk_microbench.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"recommendations": report["recommendations"], "quality_gate": report["quality_gate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
