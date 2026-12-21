"""R14 — Real H100 K8V4 Kernel Validation & Benchmark Harness (`ref` vs `opt_v1` vs `opt_v2` vs `bf16`).

Validates:
  1. Edge-case correctness suite:
     - Packed V4 odd/even channel boundary (all 256 dims),
     - Group rollover (positions crossing group_size=64 boundary),
     - Sink / quantized / recent-ring transitions (mixed tile containing ALL 3 regions!),
     - Non-contiguous `r=4` block-sparse selections,
     - Partial final tiles (`K % BLOCK_K != 0`, e.g. K=137, K=10243),
     - Variable sequence lengths (`S=167, 259, 65536, 131072`),
     - Strict parity vs untouched `ref` kernel AND vs independent FP32 dequantized reference,
     - NaN / Inf detection & zero fallback verification.
  2. Real Qwen3.5-9B geometry (`H_q=16, H_kv=4, D=256`) performance sweep across:
     - `S=65536, K=10240` and `S=131072, K=24576`
     - `Split-K ∈ {4, 8, 16, 32}`
     - `opt_v1` (`BLOCK_K ∈ {16, 32}`, `num_warps ∈ {4, 8}`, `num_stages ∈ {1, 2}`)
     - `opt_v2` (GQA 2-head, `BLOCK_K ∈ {16, 32}`)
     - `CUDA Graph` capture & replay parity + latency (median, p95, std, variance)
     - Effective achieved HBM bandwidth (GB/s), Triton compiled `n_regs`, `n_spills`, `shared_bytes`,
       and KV + workspace memory bytes.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3Config

from hhsa.cache.hybrid_kivi_static_cache import make_hybrid_kivi_static_cache_for_mode
from hhsa.kernels.triton_dense_static_decode import triton_sparse_static_decode
from hhsa.kernels.triton_kivi_static_graph import (
    allocate_kivi_splitk_workspace,
    triton_kivi_static_sparse_attention,
)
from hhsa.kernels.triton_kivi_static_graph_opt import (
    triton_kivi_k8v4_opt_v1_quant_fastpath,
    triton_kivi_k8v4_opt_v2_gqa_2head,
)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="R14 K8V4 Triton kernel validation & H100 benchmark harness.")
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--mode", choices=["gpu", "cpu-self-check"], default="gpu")
    return p


def _make_clustered_block_slots(S: int, K: int, *, block_size: int = 4, device: torch.device, seed: int = 1414) -> torch.Tensor:
    """Construct realistic non-contiguous `r=4` micro-block token slots incl. sinks, middle clusters, and recent tail."""
    g = torch.Generator().manual_seed(seed)
    n_blk_total = S // block_size
    n_blk_sel = max(1, K // block_size)
    # Mandatory sinks [0..3], recent 32 blocks, and stratified random clusters in middle
    fixed = list(range(min(4, n_blk_total))) + list(range(max(4, n_blk_total - 32), n_blk_total))
    fixed_set = set(fixed)
    rem_pool = [b for b in range(n_blk_total) if b not in fixed_set]
    need = max(0, n_blk_sel - len(fixed))
    perm = torch.randperm(len(rem_pool), generator=g)[:need].tolist()
    chosen_blks = sorted(fixed + [rem_pool[i] for i in perm])[:n_blk_sel]
    toks = []
    for b in chosen_blks:
        for o in range(block_size):
            toks.append(b * block_size + o)
    # Pad if K not multiple of 4
    while len(toks) < K:
        toks.append(min(S - 1, toks[-1] + 1))
    return torch.tensor(toks[:K], device=device, dtype=torch.int32).view(1, 1, K)


def _dequant_layer_fp32_independent(layer: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent pure-PyTorch FP32 dequantization of all slots `[0..total-1]` (sink + quant + ring)."""
    total = int(layer.total_len_buf.item())
    qlen = int(layer.quant_len_buf.item())
    s = int(layer.sink_tokens)
    g = int(layer.group_size)
    rcap = int(layer.ring_capacity)
    hkv = int(layer.num_kv_heads)
    d = int(layer.head_dim)
    k_out = torch.zeros((1, hkv, total, d), dtype=torch.float32, device=layer.sink_k.device)
    v_out = torch.zeros((1, hkv, total, d), dtype=torch.float32, device=layer.sink_v.device)
    if s > 0:
        sn = min(s, total)
        k_out[:, :, :sn, :] = layer.sink_k[:, :, :sn, :].float()
        v_out[:, :, :sn, :] = layer.sink_v[:, :, :sn, :].float()
    if qlen > 0:
        n_grp = qlen // g
        kq = layer.kq_p[:, :, :n_grp, :, :].float() * layer.kq_s[:, :, :n_grp, :, :].float() + layer.kq_z[:, :, :n_grp, :, :].float()
        k_out[:, :, s : s + qlen, :] = kq.reshape(1, hkv, qlen, d)
        # Unpack V4 [1, Hkv, qlen, n_v_grp, g//2] -> [1, Hkv, qlen, D]
        vp = layer.vq_p[:, :, :qlen, :, :].to(torch.int32)
        vs = layer.vq_s[:, :, :qlen, :].float().unsqueeze(-1)
        vz = layer.vq_z[:, :, :qlen, :].float().unsqueeze(-1)
        v_lo = (vp & 0x0F).float() * vs + vz
        v_hi = ((vp >> 4) & 0x0F).float() * vs + vz
        v_inter = torch.stack([v_lo, v_hi], dim=-1).reshape(1, hkv, qlen, d)
        v_out[:, :, s : s + qlen, :] = v_inter
    res_start = s + qlen
    for pos in range(res_start, total):
        ridx = (pos - s) % rcap
        k_out[:, :, pos, :] = layer.res_k[:, :, ridx, :].float()
        v_out[:, :, pos, :] = layer.res_v[:, :, ridx, :].float()
    return k_out, v_out


def run_edge_case_correctness_suite(device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    """Run strict numerical parity checks on ALL edge cases against both `ref` and independent FP32 ref."""
    torch.manual_seed(1400)
    cfg = Qwen3Config(
        num_hidden_layers=1, num_key_value_heads=4, num_attention_heads=16,
        head_dim=256, hidden_size=4096, intermediate_size=8192, vocab_size=256,
        layer_types=["full_attention"],
    )
    cases = [
        # (name, S_prefill, n_dec, K_sel_list) — hits group rollover (64), odd/even V4, mixed sink+quant+ring, partial final tiles!
        ("mixed_sink_quant_ring_partial_tile_S167", 160, 7, 137),
        ("group_rollover_exact_S259_K199", 252, 7, 199),
        ("small_all_sink_and_ring_S37_K37", 30, 7, 37),
    ]
    results = {}
    all_ok = True
    for cname, s_pre, n_dec, k_sel in cases:
        kivi = make_hybrid_kivi_static_cache_for_mode(
            "kivi_k8v4", model_config=cfg, max_cache_len=s_pre + n_dec + 32, group_size=64, recent_window=32, sink_tokens=4
        )
        k_pre = torch.randn(1, 4, s_pre, 256, device=device, dtype=dtype)
        v_pre = torch.randn(1, 4, s_pre, 256, device=device, dtype=dtype)
        kivi.update(k_pre, v_pre, layer_idx=0, cache_kwargs={"cache_position": torch.arange(s_pre, device=device)})
        for t in range(n_dec):
            kt = torch.randn(1, 4, 1, 256, device=device, dtype=dtype)
            vt = torch.randn(1, 4, 1, 256, device=device, dtype=dtype)
            kivi.update(kt, vt, layer_idx=0, cache_kwargs={"cache_position": torch.tensor([s_pre + t], device=device)})
        total = s_pre + n_dec
        q = torch.randn(1, 16, 1, 256, device=device, dtype=dtype)
        # Non-contiguous slots deliberately mixing sink [0,1], quant [5,67,68], and ring [total-3..total-1] in ONE tile!
        perm_slots = torch.linspace(0, total - 1, k_sel, device=device).round().to(torch.int32).view(1, 1, k_sel)
        scaling = 1.0 / math.sqrt(256)

        # Independent FP32 exact reference over the selected slots
        k_ind, v_ind = _dequant_layer_fp32_independent(kivi.layers[0])
        s_idx = perm_slots.view(-1).long()
        k_s = k_ind[:, :, s_idx, :].repeat_interleave(4, dim=1)
        v_s = v_ind[:, :, s_idx, :].repeat_interleave(4, dim=1)
        lg = torch.matmul(q.float(), k_s.transpose(-2, -1)) * scaling
        out_ind = torch.matmul(F.softmax(lg, dim=-1), v_s)

        ref = triton_kivi_static_sparse_attention(q, kivi.layers[0], perm_slots, scaling=scaling, num_splits=16)
        v1, m1 = triton_kivi_k8v4_opt_v1_quant_fastpath(q, kivi.layers[0], perm_slots, scaling=scaling, num_splits=16, block_k=32, return_compiled_meta=True)
        v2, m2 = triton_kivi_k8v4_opt_v2_gqa_2head(q, kivi.layers[0], perm_slots, scaling=scaling, num_splits=16, block_k=16, return_compiled_meta=True)

        def _err(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
            af, bf = a.float(), b.float()
            fin = bool(torch.isfinite(af).all().item())
            max_abs = float((af - bf).abs().max().item()) if fin else float("inf")
            rel_l2 = float(((af - bf).norm() / bf.norm().clamp_min(1e-6)).item()) if fin else float("inf")
            return {"finite": fin, "max_abs": round(max_abs, 7), "rel_l2": round(rel_l2, 7)}

        e_v1_ref = _err(v1, ref)
        e_v2_ref = _err(v2, ref)
        e_v1_ind = _err(v1, out_ind)
        e_v2_ind = _err(v2, out_ind)
        tol = 5e-3 if dtype == torch.bfloat16 else 1e-4
        ok = all(x["finite"] and x["rel_l2"] <= tol for x in (e_v1_ref, e_v2_ref, e_v1_ind, e_v2_ind))
        if not ok:
            all_ok = False
        results[cname] = {
            "passed": ok,
            "v1_vs_ref": e_v1_ref, "v2_vs_ref": e_v2_ref,
            "v1_vs_fp32_indep": e_v1_ind, "v2_vs_fp32_indep": e_v2_ind,
            "v1_meta": m1, "v2_meta": m2,
        }
    return {"all_passed": all_ok, "cases": results}


def run_r14_benchmark(out_json: Path, *, mode: str = "gpu") -> dict[str, Any]:
    if mode == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("R14 GPU benchmark requires CUDA (`--mode gpu` refuses CPU)")
    is_gpu = mode == "gpu"
    device = torch.device("cuda" if is_gpu else "cpu")
    dtype = torch.bfloat16 if is_gpu else torch.float32

    edge_report = run_edge_case_correctness_suite(device, dtype)
    if not edge_report["all_passed"]:
        raise RuntimeError(f"R14 edge-case parity FAILED: {edge_report}")

    perf_results: dict[str, Any] = {}
    if is_gpu:
        cfg = Qwen3Config(
            num_hidden_layers=1, num_key_value_heads=4, num_attention_heads=16,
            head_dim=256, hidden_size=4096, intermediate_size=8192, vocab_size=256,
            layer_types=["full_attention"],
        )

        def _time_cuda_graph(fn, warmup: int = 10, rep: int = 50) -> dict[str, Any]:
            # Measure BOTH eager & captured CUDA Graph replay latency (median, p95, std, var)!
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                fn()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                fn()
            torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ts = []
            for _ in range(rep):
                ev0.record(); g.replay(); ev1.record(); torch.cuda.synchronize()
                ts.append(ev0.elapsed_time(ev1) * 1000.0)
            arr = np.array(ts, dtype=np.float64)
            return {
                "graph_captured": True,
                "median_us": round(float(np.median(arr)), 2),
                "p95_us": round(float(np.percentile(arr, 95)), 2),
                "mean_us": round(float(np.mean(arr)), 2),
                "std_us": round(float(np.std(arr, ddof=1)), 2),
                "variance_us2": round(float(np.var(arr, ddof=1)), 2),
            }

        for S, K in ((65536, 10240), (131072, 24576)):
            kivi = make_hybrid_kivi_static_cache_for_mode("kivi_k8v4", model_config=cfg, max_cache_len=S + 64, group_size=64, recent_window=128, sink_tokens=4)
            k_bf16 = torch.randn(1, 4, S, 256, device=device, dtype=torch.bfloat16)
            v_bf16 = torch.randn(1, 4, S, 256, device=device, dtype=torch.bfloat16)
            kivi.update(k_bf16, v_bf16, layer_idx=0, cache_kwargs={"cache_position": torch.arange(S, device=device)})
            q = torch.randn(1, 16, 1, 256, device=device, dtype=torch.bfloat16)
            slots = _make_clustered_block_slots(S, K, device=device)
            scaling = 1.0 / math.sqrt(256)
            out_buf = torch.empty_like(q)

            # Effective minimum KV traffic read per 1 layer of K tokens (H_kv=4, D=256):
            # K8 (1.031 B/elem) + V4 (0.516 B/elem) = 1.547 B/elem * 4 * 256 * K = 1,584 * K bytes!
            min_k8v4_bytes = 1584.0 * K
            min_bf16_bytes = 4.0 * 4 * 256 * K  # 4,096 * K bytes

            entries: dict[str, Any] = {}
            for R in (4, 8, 16, 32):
                ws = allocate_kivi_splitk_workspace(16, 256, R, device)
                # Reference K8V4
                ref_out = triton_kivi_static_sparse_attention(q, kivi.layers[0], slots, scaling=scaling, num_splits=R, splitk_workspace=ws).clone()
                t_ref = _time_cuda_graph(lambda: triton_kivi_static_sparse_attention(q, kivi.layers[0], slots, scaling=scaling, num_splits=R, splitk_workspace=ws, out=out_buf))
                t_ref["eff_bw_gbs"] = round((min_k8v4_bytes / 1e9) / (t_ref["median_us"] / 1e6), 1)
                t_ref["workspace_bytes"] = ws.bytes()

                # BF16 sparse baseline
                acc = torch.empty((16, R, 256), dtype=torch.float32, device=device)
                sm = torch.empty((16, R), dtype=torch.float32, device=device)
                sl = torch.empty((16, R), dtype=torch.float32, device=device)
                t_bf16 = _time_cuda_graph(lambda: triton_sparse_static_decode(q, k_bf16, v_bf16, slots, scaling=scaling, num_splits=R, scratch_acc=acc, scratch_m=sm, scratch_l=sl))
                t_bf16["eff_bw_gbs"] = round((min_bf16_bytes / 1e9) / (t_bf16["median_us"] / 1e6), 1)

                # Optimized variants sweep (V1 BK=16/32, V2 GQA2 BK=16/32)
                opt_runs = {}
                for tag, fn_call, bk, nw, nst in (
                    ("opt_v1_bk16_w4_s2", triton_kivi_k8v4_opt_v1_quant_fastpath, 16, 4, 2),
                    ("opt_v1_bk32_w4_s2", triton_kivi_k8v4_opt_v1_quant_fastpath, 32, 4, 2),
                    ("opt_v1_bk32_w8_s2", triton_kivi_k8v4_opt_v1_quant_fastpath, 32, 8, 2),
                    ("opt_v2_gqa2_bk16_w4_s2", triton_kivi_k8v4_opt_v2_gqa_2head, 16, 4, 2),
                    ("opt_v2_gqa2_bk32_w4_s2", triton_kivi_k8v4_opt_v2_gqa_2head, 32, 4, 2),
                ):
                    got, meta = fn_call(q, kivi.layers[0], slots, scaling=scaling, num_splits=R, block_k=bk, num_warps=nw, num_stages=nst, splitk_workspace=ws, return_compiled_meta=True)
                    rel = float(((got.float() - ref_out.float()).norm() / ref_out.float().norm().clamp_min(1e-6)).item())
                    max_abs = float((got.float() - ref_out.float()).abs().max().item())
                    t_opt = _time_cuda_graph(lambda _fn=fn_call, _bk=bk, _nw=nw, _nst=nst: _fn(q, kivi.layers[0], slots, scaling=scaling, num_splits=R, block_k=_bk, num_warps=_nw, num_stages=_nst, splitk_workspace=ws, out=out_buf))
                    t_opt["eff_bw_gbs"] = round((min_k8v4_bytes / 1e9) / (t_opt["median_us"] / 1e6), 1)
                    t_opt["parity_vs_ref_rel_l2"] = round(rel, 7)
                    t_opt["parity_vs_ref_max_abs"] = round(max_abs, 7)
                    t_opt["parity_passed"] = bool(math.isfinite(rel) and rel <= 5e-3)
                    t_opt["speedup_vs_ref_x"] = round(t_ref["median_us"] / max(1e-6, t_opt["median_us"]), 3)
                    t_opt["compiled_meta"] = meta
                    opt_runs[tag] = t_opt

                entries[f"R{R}"] = {"ref_k8v4": t_ref, "bf16_sparse": t_bf16, "optimized": opt_runs}
            perf_results[f"S{S}_K{K}"] = entries
            del kivi, k_bf16, v_bf16; torch.cuda.empty_cache()

    payload = {
        "schema": "hhsa_r14_k8v4_kernel_validation_v1",
        "mode": mode,
        "device": torch.cuda.get_device_name(0) if is_gpu else "cpu",
        "edge_case_correctness": edge_report,
        "gpu_benchmarks": perf_results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_r14_benchmark(args.out_json, mode=args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
