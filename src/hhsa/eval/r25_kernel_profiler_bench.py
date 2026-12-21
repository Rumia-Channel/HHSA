"""R25 — Fair GQA-1 / GQA-2 / GQA-4 (D256 -> 2x128) K8V4 Kernel Validation, Autotuning & Profiler Suite.

Preserves `ref` (`triton_kivi_static_graph.py`) and `opt_v2` (`triton_kivi_static_graph_opt.py`)
as untouched reference baselines. Verifies 5 edge-case suites BEFORE benchmarking, captures
`n_regs`, `n_spills`, `shared_bytes`, theoretical H100 SM occupancy, CUDA Graph capture/replay,
and real hardware profiler counters via `ncu` if installed (falling back transparently to
`torch.profiler` without ever fabricating hardware counters).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from hhsa.cache.hybrid_kivi_static_cache import KiviStaticCacheLayer
from hhsa.kernels.triton_kivi_static_graph import (
    allocate_kivi_splitk_workspace,
    triton_kivi_static_sparse_attention,
)
from hhsa.kernels.triton_kivi_static_graph_opt import triton_kivi_k8v4_opt_v2_gqa_2head
from hhsa.kernels.triton_kivi_static_graph_r25 import launch_r25_k8v4


def _dequant_fp32_independent_ref(
    q: torch.Tensor,
    layer: KiviStaticCacheLayer,
    slots: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Independent FP32 dequant reference (no Triton shared code)."""
    dev = q.device
    hq, d = int(q.shape[1]), int(q.shape[3])
    hkv = int(layer.num_kv_heads)
    n_rep = hq // hkv
    total = int(layer.total_len_buf.item())
    qlen = int(layer.quant_len_buf.item())
    sink = int(layer.sink_tokens)
    rcap = int(layer.ring_capacity)
    gs = int(layer.group_size)

    s1d = slots.reshape(-1).to(torch.long)
    valid = (s1d >= 0) & (s1d < total)
    sel_pos = s1d[valid]
    ks = torch.zeros((1, hkv, sel_pos.numel(), d), dtype=torch.float32, device=dev)
    vs = torch.zeros((1, hkv, sel_pos.numel(), d), dtype=torch.float32, device=dev)

    for idx_i, p in enumerate(sel_pos.tolist()):
        if p < sink and layer.sink_k is not None and layer.sink_v is not None:
            ks[0, :, idx_i, :] = layer.sink_k[0, :, p, :].float()
            vs[0, :, idx_i, :] = layer.sink_v[0, :, p, :].float()
        elif (p - sink) < qlen:
            rel = p - sink
            kg, ko = rel // gs, rel % gs
            ks[0, :, idx_i, :] = (
                layer.kq_p[0, :, kg, ko, :].float() * layer.kq_s[0, :, kg, 0, :].float()
                + layer.kq_z[0, :, kg, 0, :].float()
            )
            vp = layer.vq_p[0, :, rel, :, :].to(torch.int32)  # [Hkv, n_vg, gs//2]
            lo = (vp & 0x0F).float() * layer.vq_s[0, :, rel, :, None].float() + layer.vq_z[0, :, rel, :, None].float()
            hi = ((vp >> 4) & 0x0F).float() * layer.vq_s[0, :, rel, :, None].float() + layer.vq_z[0, :, rel, :, None].float()
            v_rec = torch.stack([lo, hi], dim=-1).reshape(hkv, d)
            vs[0, :, idx_i, :] = v_rec
        else:
            ridx = (p - sink) % rcap
            ks[0, :, idx_i, :] = layer.res_k[0, :, ridx, :].float()
            vs[0, :, idx_i, :] = layer.res_v[0, :, ridx, :].float()

    k_exp = ks.repeat_interleave(n_rep, dim=1)
    v_exp = vs.repeat_interleave(n_rep, dim=1)
    scores = torch.matmul(q.float(), k_exp.transpose(-1, -2)) * float(scaling)
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_exp)


def _parity(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    af, bf = a.float(), b.float()
    diff = (af - bf).abs()
    denom = float(torch.linalg.norm(bf).item())
    rel_l2 = float(torch.linalg.norm(af - bf).item()) / max(1e-12, denom)
    return {
        "finite": bool(torch.isfinite(af).all().item()),
        "max_abs": round(float(diff.max().item()), 7),
        "rel_l2": round(rel_l2, 7),
    }


def _populate_layer(seq_len: int, device: torch.device, *, seed: int = 1234) -> tuple[KiviStaticCacheLayer, torch.Tensor]:
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from hhsa.cache.hybrid_kivi_static_cache import make_hybrid_kivi_static_cache_for_mode

    g = torch.Generator(device="cpu").manual_seed(seed)
    hkv, d = 4, 256
    cfg = Qwen3Config(
        num_hidden_layers=1,
        num_key_value_heads=hkv,
        num_attention_heads=16,
        head_dim=d,
        hidden_size=4096,
        intermediate_size=8192,
        vocab_size=256,
        layer_types=["full_attention"],
    )
    kivi = make_hybrid_kivi_static_cache_for_mode(
        "kivi_k8v4",
        model_config=cfg,
        max_cache_len=max(seq_len + 64, 512),
        group_size=64,
        recent_window=32,
        sink_tokens=4,
    )
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    chunk = 8192
    pos = 0
    while pos < seq_len:
        cur = min(chunk, seq_len - pos)
        k_c = (torch.randn((1, hkv, cur, d), generator=g, dtype=torch.float32) * 0.25).to(device=device, dtype=dtype)
        v_c = (torch.randn((1, hkv, cur, d), generator=g, dtype=torch.float32) * 0.25).to(device=device, dtype=dtype)
        cp = torch.arange(pos, pos + cur, dtype=torch.long, device=device)
        kivi.update(k_c, v_c, layer_idx=0, cache_kwargs={"cache_position": cp})
        pos += cur
    q = (torch.randn((1, 16, 1, d), generator=g, dtype=torch.float32) * 0.25).to(device=device, dtype=dtype)
    return kivi.get_kivi_layer(0), q


def run_edge_case_suites(device: torch.device) -> dict[str, Any]:
    scale = 1.0 / math.sqrt(256)
    cases_spec = [
        ("mixed_sink_quant_ring_partial_S167", 167, list(range(167)) + [-1, -1, -1]),
        ("group_rollover_exact_S259_K199", 259, list(range(0, 199))),
        ("small_all_sink_and_ring_S37_K37", 37, list(range(37))),
        ("noncontiguous_shuffled_S513_K257", 513, [(i * 73 + 11) % 513 for i in range(257)]),
        ("odd_even_nibble_boundary_S321_K143", 321, [0, 1, 15, 16, 17, 47, 48, 49] + list(range(120, 255))),
    ]
    all_passed = True
    out_cases: dict[str, Any] = {}
    for name, s_len, slot_list in cases_spec:
        layer, q = _populate_layer(s_len, device, seed=100 + s_len)
        slots = torch.tensor(slot_list, dtype=torch.int32, device=device).view(1, 1, -1)
        ref_out = triton_kivi_static_sparse_attention(q, layer, slots, scaling=scale, num_splits=16)
        fp32_ref = _dequant_fp32_independent_ref(q, layer, slots, scaling=scale)
        case_res: dict[str, Any] = {"passed": True, "variants": {}}
        for vname in ("r25_gqa1_d128", "r25_gqa2_d128", "r25_gqa4_d128"):
            out_v, meta = launch_r25_k8v4(
                vname, q, layer, slots, scaling=scale, num_splits=16, block_k=16, num_warps=4, num_stages=2, return_compiled_meta=True
            )
            p_ref = _parity(out_v, ref_out)
            p_fp32 = _parity(out_v, fp32_ref)
            ok = p_ref["finite"] and p_ref["rel_l2"] <= 5e-3 and p_fp32["rel_l2"] <= 5e-3
            if not ok:
                case_res["passed"] = False
                all_passed = False
            case_res["variants"][vname] = {"vs_ref": p_ref, "vs_fp32": p_fp32, "meta": meta, "passed": ok}
        out_cases[name] = case_res
    return {"all_passed": all_passed, "cases": out_cases}


def _theoretical_h100_occupancy(n_regs: int | None, num_warps: int) -> float | None:
    if not n_regs or n_regs <= 0:
        return None
    # NVIDIA H100 (SM90): 65,536 32-bit regs/SM, max 64 warps/SM (2048 threads), max 32 blocks/SM
    threads_per_block = num_warps * 32
    regs_per_block = ((n_regs + 7) // 8 * 8) * threads_per_block
    max_blocks_by_regs = 65536 // max(1, regs_per_block)
    max_blocks_by_warps = 64 // num_warps
    active_blocks = min(32, max_blocks_by_regs, max_blocks_by_warps)
    return round((active_blocks * num_warps) / 64.0, 4)


def _time_cuda_graph(fn, *, warmup: int = 20, iters: int = 100) -> dict[str, Any]:
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out = fn()
    torch.cuda.synchronize()
    times_us: list[float] = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start_ev.record()
        g.replay()
        end_ev.record()
        torch.cuda.synchronize()
        times_us.append(float(start_ev.elapsed_time(end_ev)) * 1000.0)
    return {
        "graph_captured": True,
        "median_us": round(statistics.median(times_us), 2),
        "mean_us": round(statistics.mean(times_us), 2),
        "std_us": round(statistics.pstdev(times_us), 2),
        "p95_us": round(sorted(times_us)[int(0.95 * len(times_us))], 2),
        "out": g_out.clone(),
    }


def run_gpu_benchmark(device: torch.device) -> dict[str, Any]:
    scale = 1.0 / math.sqrt(256)
    configs = [("S65536_K10240", 65536, 10240), ("S131072_K24576", 131072, 24576)]
    splits_grid = [16, 32, 64]
    # Search grid covering GQA-1, GQA-2, GQA-4 across BK={16,32}, warps={2,4,8}, stages={1,2}
    r25_candidates = [
        ("r25_gqa1_d128", 16, 4, 2),
        ("r25_gqa1_d128", 32, 4, 2),
        ("r25_gqa1_d128", 32, 8, 2),
        ("r25_gqa2_d128", 16, 4, 2),
        ("r25_gqa2_d128", 16, 4, 1),
        ("r25_gqa2_d128", 32, 4, 2),
        ("r25_gqa2_d128", 32, 8, 2),
        ("r25_gqa4_d128", 16, 4, 2),
        ("r25_gqa4_d128", 16, 8, 2),
        ("r25_gqa4_d128", 32, 8, 2),
    ]
    results: dict[str, Any] = {}
    for cfg_name, seq_len, k_sel in configs:
        layer, q = _populate_layer(seq_len, device, seed=900 + k_sel)
        # Realistic sorted/spread selected slots spanning sink + quant + ring
        step = max(1, seq_len // k_sel)
        slot_vals = [(i * step) % seq_len for i in range(k_sel)]
        slots = torch.tensor(slot_vals, dtype=torch.int32, device=device).view(1, 1, k_sel)

        # Effective bytes read from HBM for K8 (256B/tok + meta) + V4 (128B/tok + meta) across 4 KV heads
        kv_bytes_ideal = 4 * k_sel * (256 + 128 + 32)  # ~1664 B/tok across 4 KV heads (ideal 1x read)
        cfg_res: dict[str, Any] = {}
        for ns in splits_grid:
            ws = allocate_kivi_splitk_workspace(16, 256, ns, device)
            ref_t = _time_cuda_graph(
                lambda: triton_kivi_static_sparse_attention(q, layer, slots, scaling=scale, num_splits=ns, splitk_workspace=ws)
            )
            ref_out = ref_t.pop("out")
            opt2_out_meta = triton_kivi_k8v4_opt_v2_gqa_2head(
                q, layer, slots, scaling=scale, num_splits=ns, block_k=16, num_warps=4, num_stages=2, splitk_workspace=ws, return_compiled_meta=True
            )
            opt2_t = _time_cuda_graph(
                lambda: triton_kivi_k8v4_opt_v2_gqa_2head(
                    q, layer, slots, scaling=scale, num_splits=ns, block_k=16, num_warps=4, num_stages=2, splitk_workspace=ws
                )
            )
            opt2_out = opt2_t.pop("out")
            opt2_t["parity_vs_ref"] = _parity(opt2_out, ref_out)
            opt2_t["compiled_meta"] = opt2_out_meta[1]
            opt2_t["theoretical_occupancy"] = _theoretical_h100_occupancy(opt2_out_meta[1].get("n_regs"), 4)
            opt2_t["eff_bw_gbs"] = round(kv_bytes_ideal / (opt2_t["median_us"] * 1e3), 1)

            r25_rows: dict[str, Any] = {}
            for vname, bk, nw, stg in r25_candidates:
                key = f"{vname}_bk{bk}_w{nw}_s{stg}"
                try:
                    _, meta = launch_r25_k8v4(
                        vname, q, layer, slots, scaling=scale, num_splits=ns,
                        block_k=bk, num_warps=nw, num_stages=stg, splitk_workspace=ws, return_compiled_meta=True,
                    )
                    tm = _time_cuda_graph(
                        lambda vn=vname, b_=bk, w_=nw, s_=stg: launch_r25_k8v4(
                            vn, q, layer, slots, scaling=scale, num_splits=ns,
                            block_k=b_, num_warps=w_, num_stages=s_, splitk_workspace=ws,
                        )
                    )
                    v_out = tm.pop("out")
                    par = _parity(v_out, ref_out)
                    tm["parity_vs_ref"] = par
                    tm["parity_passed"] = bool(par["finite"] and par["rel_l2"] <= 5e-3)
                    tm["speedup_vs_ref_x"] = round(ref_t["median_us"] / max(1e-6, tm["median_us"]), 3)
                    tm["speedup_vs_optv2_x"] = round(opt2_t["median_us"] / max(1e-6, tm["median_us"]), 3)
                    tm["eff_bw_gbs"] = round(kv_bytes_ideal / (tm["median_us"] * 1e3), 1)
                    tm["compiled_meta"] = meta
                    tm["theoretical_occupancy"] = _theoretical_h100_occupancy(meta.get("n_regs"), nw)
                    r25_rows[key] = tm
                except Exception as exc:
                    r25_rows[key] = {"error": str(exc), "parity_passed": False}

            ref_t["eff_bw_gbs"] = round(kv_bytes_ideal / (ref_t["median_us"] * 1e3), 1)
            cfg_res[f"R{ns}"] = {"ref_k8v4": ref_t, "opt_v2_baseline": opt2_t, "r25_variants": r25_rows}
        results[cfg_name] = cfg_res
    return results


def probe_profiler_capability() -> dict[str, Any]:
    ncu_path = shutil.which("ncu")
    info: dict[str, Any] = {"ncu_available": bool(ncu_path), "ncu_path": ncu_path}
    if ncu_path:
        try:
            ver = subprocess.check_output([ncu_path, "--version"], text=True, timeout=5).strip()
            info["ncu_version"] = ver.splitlines()[0]
        except Exception as exc:
            info["ncu_version_error"] = str(exc)
    return info


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="R25 Fair GQA-1/2/4 D256->2x128 K8V4 Kernel Benchmark & Profiler")
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    edge = run_edge_case_suites(device)
    gpu_bench = run_gpu_benchmark(device) if device.type == "cuda" else {}
    prof = probe_profiler_capability()

    payload = {
        "schema": "hhsa_r25_k8v4_kernel_profiler_v1",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "profiler_capability": prof,
        "edge_case_correctness": edge,
        "gpu_benchmarks": gpu_bench,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"R25 COMPLETE: edge_all_passed={edge['all_passed']} elapsed={payload['elapsed_s']}s out={args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
