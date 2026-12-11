"""Stage C (A-5): Zero-CUPTI StaticCache + CUDA Graph real-model & kernel Decode validation.

Strictly avoids ``torch.profiler`` / NVIDIA CUPTI (gVisor-safe).
Separates GPU device time (``torch.cuda.Event``) and Host wall-clock time (``time.perf_counter``).

Benchmarks:
  1. StaticSparseDecodeBuffer + SparseDecodeGraphRunner (Eager vs CUDA Graph Replay)
     at Qwen3.5-9B Full-Attention dimensions (H_q=16, H_kv=4, D=256, r=4, K=512, D_idx=128, H_idx=4)
     across 1-layer and 8-layer-equivalent workloads (L=4096, 8192, 16384), verifying
     graph capture, numerical parity, and wall-clock vs CUDA Event speedup.
  2. Full-Model Decode Latency Before vs After StaticCache + torch.cuda.CUDAGraph Replay
     on real Qwen3-0.6B-Base (Dense SDPA: DynamicCache Eager vs StaticCache Eager vs StaticCache+CUDAGraph)
     at L=2048 and L=4096, verifying token/logit parity and full-model wall-clock speedup.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, DynamicCache, StaticCache

from hhsa.cache.static_decode_graph import (
    SparseDecodeGraphRunner,
    StaticDecodeConfig,
    StaticSparseDecodeBuffer,
)
from hhsa.eval.e2e_benchmark import synthesize_prompt
from hhsa.utils.device import set_seed, synchronize

QWEN3_06B_REPO = "Qwen/Qwen3-0.6B-Base"


def _log(t0: float, msg: str) -> None:
    print(f"[Stage C A-5 +{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)


@torch.inference_mode()
def _bench_static_sparse_graph_qwen35_9b_shape(
    *,
    device: torch.device,
    lengths: list[int],
    steps: int = 64,
    t0: float,
) -> dict[str, Any]:
    """Benchmark StaticSparseDecodeBuffer Eager vs SparseDecodeGraphRunner CUDA Graph at 9B shape."""
    results: dict[str, Any] = {}
    for prefill_len in lengths:
        _log(t0, f"Part 1: StaticSparseDecodeBuffer 9B shape prefill_len={prefill_len}")
        max_len = ((prefill_len + steps + 64) // 4) * 4
        cfg = StaticDecodeConfig(
            num_q_heads=16,
            num_kv_heads=4,
            head_dim=256,
            max_cache_len=max_len,
            block_size=4,
            token_budget=512,
            indexer_head_dim=128,
            num_indexer_heads=4,
            mandatory_sink_blocks=1,
            dtype=torch.bfloat16,
            device=device,
        )
        set_seed(42)
        buf_eager = StaticSparseDecodeBuffer(cfg)
        buf_graph = StaticSparseDecodeBuffer(cfg)

        # Populate prefill_len history identically in both buffers
        k_hist = torch.randn(1, 4, prefill_len, 256, dtype=torch.bfloat16, device=device)
        v_hist = torch.randn(1, 4, prefill_len, 256, dtype=torch.bfloat16, device=device)
        n_blocks = prefill_len // 4
        idx_k_hist = torch.randn(1, 1, n_blocks, 128, dtype=torch.bfloat16, device=device)
        for b in (buf_eager, buf_graph):
            b.k[:, :, :prefill_len, :].copy_(k_hist)
            b.v[:, :, :prefill_len, :].copy_(v_hist)
            b.idx_block_k[:, :, :n_blocks, :].copy_(idx_k_hist)
            b.pos.fill_(prefill_len)

        # Fixed step inputs
        k_new = torch.randn(1, 4, 1, 256, dtype=torch.bfloat16, device=device)
        v_new = torch.randn(1, 4, 1, 256, dtype=torch.bfloat16, device=device)
        idx_raw = torch.randn(1, 1, 128, dtype=torch.bfloat16, device=device)
        q_step = torch.randn(1, 16, 1, 256, dtype=torch.bfloat16, device=device)
        idx_q = torch.randn(1, 4, 1, 128, dtype=torch.bfloat16, device=device)

        # Capture CUDA Graph on buf_graph
        runner = SparseDecodeGraphRunner(buf_graph)
        runner.load_inputs(k_new, v_new, idx_raw, query=q_step, idx_query=idx_q)
        captured = runner.capture()

        # Verify numerical parity on first step after prefill
        buf_eager.load_inputs(k_new, v_new, idx_raw, query=q_step, idx_query=idx_q)
        out_eager = buf_eager.compute().clone()
        runner.load_inputs(k_new, v_new, idx_raw, query=q_step, idx_query=idx_q)
        out_graph = runner.replay().clone()
        synchronize(device)
        max_abs_diff = float((out_eager.float() - out_graph.float()).abs().max().item())

        # Warmup 4 steps each
        for _ in range(4):
            buf_eager.compute()
            runner.replay()
        synchronize(device)

        # Measure Eager over `steps`
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        t_w0 = time.perf_counter()
        ev_s.record()
        for _ in range(steps):
            buf_eager.compute()
        ev_e.record()
        synchronize(device)
        eager_wall_ms = (time.perf_counter() - t_w0) * 1000.0 / steps
        eager_gpu_ms = float(ev_s.elapsed_time(ev_e)) / steps

        # Measure CUDA Graph Replay over `steps`
        ev_gs = torch.cuda.Event(enable_timing=True)
        ev_ge = torch.cuda.Event(enable_timing=True)
        t_gw0 = time.perf_counter()
        ev_gs.record()
        for _ in range(steps):
            runner.replay()
        ev_ge.record()
        synchronize(device)
        graph_wall_ms = (time.perf_counter() - t_gw0) * 1000.0 / steps
        graph_gpu_ms = float(ev_gs.elapsed_time(ev_ge)) / steps

        results[str(prefill_len)] = {
            "is_captured": bool(captured),
            "capture_reason": runner.capture_reason,
            "backend_name": runner.backend_name,
            "parity_max_abs_diff": round(max_abs_diff, 6),
            "eager_1layer_wall_ms": round(eager_wall_ms, 4),
            "eager_1layer_gpu_ms": round(eager_gpu_ms, 4),
            "graph_1layer_wall_ms": round(graph_wall_ms, 4),
            "graph_1layer_gpu_ms": round(graph_gpu_ms, 4),
            "wall_speedup_x": round(eager_wall_ms / max(1e-6, graph_wall_ms), 3),
            "gpu_speedup_x": round(eager_gpu_ms / max(1e-6, graph_gpu_ms), 3),
            "projected_8layer_eager_wall_ms": round(eager_wall_ms * 8.0, 4),
            "projected_8layer_graph_wall_ms": round(graph_wall_ms * 8.0, 4),
            "projected_8layer_wall_saved_ms": round((eager_wall_ms - graph_wall_ms) * 8.0, 4),
        }
        del buf_eager, buf_graph, runner, k_hist, v_hist, idx_k_hist
        gc.collect()
        torch.cuda.empty_cache()

    return results


@torch.inference_mode()
def _bench_full_model_static_graph_qwen3_06b(
    *,
    model_root: Path,
    device: torch.device,
    lengths: list[int],
    decode_steps: int = 32,
    t0: float,
) -> dict[str, Any]:
    """Measure full-model decode latency: DynamicCache Eager vs StaticCache Eager vs StaticCache + CUDAGraph."""
    local_root = model_root / QWEN3_06B_REPO
    model_path = QWEN3_06B_REPO
    if local_root.is_dir():
        subdirs = [p for p in local_root.iterdir() if p.is_dir() and (p / "config.json").is_file()]
        if subdirs:
            model_path = str(subdirs[0])
        elif (local_root / "config.json").is_file():
            model_path = str(local_root)
    _log(t0, f"Part 2: Loading {QWEN3_06B_REPO} from {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device).eval()
    vocab_size = int(model.config.vocab_size)

    results: dict[str, Any] = {
        "model": QWEN3_06B_REPO,
        "model_path": model_path,
        "decode_steps": decode_steps,
        "lengths": {},
    }

    for seq_len in lengths:
        _log(t0, f"Part 2: Full-model decode benchmark Qwen3-0.6B L={seq_len}")
        prompt = synthesize_prompt(seq_len, vocab_size=vocab_size, seed=42, device=device)
        max_cache_len = seq_len + decode_steps + 16

        # --- 1. Baseline: DynamicCache Eager ---
        dyn_cache = DynamicCache(config=model.config)
        out = model(input_ids=prompt, past_key_values=dyn_cache, use_cache=True, logits_to_keep=1)
        tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        # Warmup 2 steps
        for _ in range(2):
            out = model(input_ids=tok, past_key_values=dyn_cache, use_cache=True, logits_to_keep=1)
            tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        dyn_tok_buf = torch.empty((decode_steps,), device=device, dtype=torch.long)
        synchronize(device)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        t_w0 = time.perf_counter()
        ev_s.record()
        for step in range(decode_steps):
            out = model(input_ids=tok, past_key_values=dyn_cache, use_cache=True, logits_to_keep=1)
            tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            dyn_tok_buf[step] = tok.squeeze()
        ev_e.record()
        synchronize(device)
        dyn_wall_ms = (time.perf_counter() - t_w0) * 1000.0 / decode_steps
        dyn_gpu_ms = float(ev_s.elapsed_time(ev_e)) / decode_steps
        dyn_tokens = dyn_tok_buf.tolist()
        del dyn_cache, out, dyn_tok_buf
        gc.collect()
        torch.cuda.empty_cache()

        # --- 2. StaticCache Eager ---
        stat_cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        cache_pos_prefill = torch.arange(seq_len, device=device, dtype=torch.long)
        out = model(
            input_ids=prompt,
            past_key_values=stat_cache,
            cache_position=cache_pos_prefill,
            use_cache=True,
            logits_to_keep=1,
        )
        tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur_pos = seq_len
        for _ in range(2):
            cp = torch.tensor([cur_pos], device=device, dtype=torch.long)
            out = model(input_ids=tok, past_key_values=stat_cache, cache_position=cp, use_cache=True, logits_to_keep=1)
            tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur_pos += 1
        stat_tok_buf = torch.empty((decode_steps,), device=device, dtype=torch.long)
        cp_steps = [torch.tensor([cur_pos + step], device=device, dtype=torch.long) for step in range(decode_steps)]
        synchronize(device)
        ev_ss = torch.cuda.Event(enable_timing=True)
        ev_se = torch.cuda.Event(enable_timing=True)
        t_sw0 = time.perf_counter()
        ev_ss.record()
        for step in range(decode_steps):
            out = model(input_ids=tok, past_key_values=stat_cache, cache_position=cp_steps[step], use_cache=True, logits_to_keep=1)
            tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            stat_tok_buf[step] = tok.squeeze()
        ev_se.record()
        synchronize(device)
        stat_wall_ms = (time.perf_counter() - t_sw0) * 1000.0 / decode_steps
        stat_gpu_ms = float(ev_ss.elapsed_time(ev_se)) / decode_steps
        stat_tokens = stat_tok_buf.tolist()
        del stat_cache, out, stat_tok_buf, cp_steps
        gc.collect()
        torch.cuda.empty_cache()

        # --- 3. StaticCache + Full-Model torch.cuda.CUDAGraph ---
        graph_captured = False
        graph_error: str | None = None
        graph_wall_ms: float | None = None
        graph_gpu_ms: float | None = None
        graph_tokens: list[int] = []
        try:
            g_cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
            out = model(
                input_ids=prompt,
                past_key_values=g_cache,
                cache_position=cache_pos_prefill,
                use_cache=True,
                logits_to_keep=1,
            )
            static_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True).clone()
            static_cp = torch.tensor([seq_len], device=device, dtype=torch.long)
            static_out_tok = torch.empty_like(static_tok)

            def _graph_step() -> None:
                o = model(
                    input_ids=static_tok,
                    past_key_values=g_cache,
                    cache_position=static_cp,
                    use_cache=True,
                    logits_to_keep=1,
                )
                static_out_tok.copy_(o.logits[:, -1, :].argmax(dim=-1, keepdim=True))
                static_tok.copy_(static_out_tok)
                static_cp.add_(1)

            # Warmup 1 step on side stream before capture, then 1 step during capture (=2 steps total before timed loop)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                _graph_step()
            torch.cuda.current_stream(device).wait_stream(stream)
            # Capture graph (executes step 2 during capture)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                _graph_step()
            graph_captured = True

            graph_tok_buf = torch.empty((decode_steps,), device=device, dtype=torch.long)
            synchronize(device)
            ev_gs = torch.cuda.Event(enable_timing=True)
            ev_ge = torch.cuda.Event(enable_timing=True)
            t_gw0 = time.perf_counter()
            ev_gs.record()
            for step in range(decode_steps):
                g.replay()
                graph_tok_buf[step] = static_out_tok.squeeze()
            ev_ge.record()
            synchronize(device)
            graph_wall_ms = (time.perf_counter() - t_gw0) * 1000.0 / decode_steps
            graph_gpu_ms = float(ev_gs.elapsed_time(ev_ge)) / decode_steps
            graph_tokens = graph_tok_buf.tolist()
            del g, g_cache, out, graph_tok_buf
        except Exception as exc:
            graph_error = f"{type(exc).__name__}: {exc}"
        gc.collect()
        torch.cuda.empty_cache()

        results["lengths"][str(seq_len)] = {
            "dynamic_eager": {
                "wall_ms_per_tok": round(dyn_wall_ms, 4),
                "gpu_event_ms_per_tok": round(dyn_gpu_ms, 4),
                "host_gap_ms_per_tok": round(max(0.0, dyn_wall_ms - dyn_gpu_ms), 4),
                "tok_s": round(1000.0 / max(1e-6, dyn_wall_ms), 2),
            },
            "static_eager": {
                "wall_ms_per_tok": round(stat_wall_ms, 4),
                "gpu_event_ms_per_tok": round(stat_gpu_ms, 4),
                "host_gap_ms_per_tok": round(max(0.0, stat_wall_ms - stat_gpu_ms), 4),
                "tok_s": round(1000.0 / max(1e-6, stat_wall_ms), 2),
                "exact_token_match_vs_dynamic": stat_tokens == dyn_tokens,
                "speedup_vs_dynamic_wall_x": round(dyn_wall_ms / max(1e-6, stat_wall_ms), 3),
            },
            "static_cuda_graph": {
                "captured": graph_captured,
                "error": graph_error,
                "exact_token_match_vs_dynamic": (graph_tokens == dyn_tokens) if graph_captured else None,
                "wall_ms_per_tok": round(graph_wall_ms, 4) if graph_wall_ms is not None else None,
                "gpu_event_ms_per_tok": round(graph_gpu_ms, 4) if graph_gpu_ms is not None else None,
                "host_gap_ms_per_tok": (
                    round(max(0.0, graph_wall_ms - graph_gpu_ms), 4)
                    if graph_wall_ms is not None and graph_gpu_ms is not None
                    else None
                ),
                "tok_s": round(1000.0 / max(1e-6, graph_wall_ms), 2) if graph_wall_ms else None,
                "speedup_vs_dynamic_wall_x": (
                    round(dyn_wall_ms / max(1e-6, graph_wall_ms), 3) if graph_wall_ms else None
                ),
                "speedup_vs_static_eager_wall_x": (
                    round(stat_wall_ms / max(1e-6, graph_wall_ms), 3) if graph_wall_ms else None
                ),
            },
        }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/vol/models"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t0 = time.perf_counter()

    part1 = _bench_static_sparse_graph_qwen35_9b_shape(
        device=device,
        lengths=[4096, 8192, 16384],
        steps=64,
        t0=t0,
    )
    part2 = _bench_full_model_static_graph_qwen3_06b(
        model_root=args.model_root,
        device=device,
        lengths=[2048, 4096],
        decode_steps=32,
        t0=t0,
    )
    report = {
        "schema_version": "1.0",
        "timing_method": "cuda_event_and_wall_clock_zero_cupti",
        "part1_static_sparse_decode_graph_9b_shape": part1,
        "part2_full_model_static_graph_qwen3_06b": part2,
    }
    out_path = args.out_dir / "a5_static_graph_bench.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _log(t0, f"Stage C A-5 complete! Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
