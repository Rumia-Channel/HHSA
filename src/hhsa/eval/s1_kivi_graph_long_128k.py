"""Phase 3 Progressive Long-Context Expansion (64K -> 128K) for KIVI + Full-Model CUDA Graph.

Features:
  - Sequential 64K -> 128K execution with incremental per-length JSON persistence
    (`s1_kivi_graph_long_L{seq_len}.json` + `s1_kivi_graph_long_summary.json`).
  - Dynamic 128K feasibility re-estimation from 64K measured wall time & peak VRAM
    against `--max-wall-s` (safety margin inside 1200s / $1.19 cap); preserves 64K and
    stops cleanly if 128K cannot finish safely within budget.
  - Separated Prefill Peak VRAM vs Decode Peak VRAM, plus full memory breakdown:
    StaticCache reserved capacity, active KV capacity, quantization metadata, GDN state,
    and Graph Workspace.
  - Stage-level micro-scaling breakdown per length (zero CUPTI, CUDA-Event timed):
    Indexer Scoring, Main Attention (Stage 1), Split-K Reduction (Stage 2),
    KV Update (non-boundary), and Quantization Flush overhead (boundary step).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, StaticCache

from hhsa.adapters.hybrid import Qwen35Adapter
from hhsa.cache.hybrid_kivi_static_cache import (
    HybridKiviStaticCache,
    make_hybrid_kivi_static_cache_for_mode,
)
from hhsa.cache.hybrid_static_graph import StaticFusedSparseBackend
from hhsa.core.indexer import IndexerBank
from hhsa.eval.e2e_benchmark import HOSTS
from hhsa.eval.s1_kivi_graph_bench import _build_cache, run_arm_length_benchmark
from hhsa.eval.s1_stage_b_optimized import (
    DEFAULT_F2L,
    _build_real_text_prompt,
    _log,
    _sha256_file,
)
from hhsa.kernels.triton_dense_static_decode import StaticDenseTritonGraphBackend
from hhsa.kernels.triton_fused_selection import fused_leader_score_select_expand
from hhsa.kernels.triton_kivi_static_graph import (
    _static_kivi_sparse_attn_splitk_reduce_kernel,
    _static_kivi_sparse_attn_splitk_stage1_kernel,
    allocate_kivi_splitk_workspace,
    static_kivi_decode_append_and_flush,
    triton_kivi_static_sparse_attention,
)
from hhsa.kernels.triton_sparse import triton_sparse_attention
from hhsa.utils.device import synchronize


def _time_event_us(fn, *, warmup: int = 8, iters: int = 40, repeats: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repeats):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        samples.append((ev0.elapsed_time(ev1) * 1000.0) / iters)
    return round(statistics.median(samples), 3)


@torch.inference_mode()
def measure_stage_scaling_breakdown(
    *,
    seq_len: int,
    bank: IndexerBank,
    full_attn_layers: list[int],
    follower_to_leader_g4: dict[int, int],
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    k8v4_splits: int,
    k4v4_splits: int,
    device: torch.device,
) -> dict[str, Any]:
    """Measure per-token stage breakdown at `seq_len`: Indexer, Main Attn, KV Update, Quant, Reduction."""
    max_cache_len = seq_len + 256
    scaling = 1.0 / math.sqrt(head_dim)
    leader_layers = [lid for lid in full_attn_layers if lid not in follower_to_leader_g4]
    n_leaders = len(leader_layers)
    n_full = len(full_attn_layers)

    # 1. Indexer Scoring scaling (4 leader layers)
    backend = StaticFusedSparseBackend(
        indexer_bank=bank,
        full_attention_layers=full_attn_layers,
        follower_to_leader=follower_to_leader_g4,
        max_cache_len=max_cache_len,
        token_budget=512,
        candidate_budget=2048,
        mandatory_sink_blocks=1,
        dtype=torch.bfloat16,
        device=device,
        enable_partial_graph=False,
    )
    lid0 = leader_layers[0]
    layer_idx_mod = bank.get_layer(lid0)
    d_idx = int(bank.config.head_dim)
    h_idx = int(bank.config.num_k_heads)
    # Populate indexer cache with seq_len blocks directly (fast synthetic fill for micro-scaling)
    n_blocks = seq_len // int(bank.config.block_size)
    k_blocks = backend.indexer_cache.block_keys_buf(lid0)
    k_blocks.normal_(0.0, 0.1)
    q_idx = torch.randn((1, int(bank.config.num_q_heads), 1, d_idx), dtype=torch.bfloat16, device=device) * 0.1
    w_idx = torch.ones((1, int(bank.config.num_q_heads), 1), dtype=torch.bfloat16, device=device)
    q_pos_buf = torch.tensor([seq_len], dtype=torch.long, device=device)
    # Use backend's static scratch buffers
    def _run_indexer():
        fused_leader_score_select_expand(
            q_idx=q_idx,
            w_idx=w_idx,
            k_blocks=k_blocks,
            q_pos_buf=q_pos_buf,
            block_size=backend.block_size,
            token_budget=backend.token_budget,
            candidate_budget=backend.candidate_budget,
            mandatory_sink_blocks=backend.mandatory_sink_blocks,
            score_buf=backend.candidate_buf.score_scratch_buf(lid0),
            packed_buf=backend.candidate_buf.packed_scratch_buf(lid0),
            token_buf=backend.candidate_buf.token_slots_buf(lid0).view(-1),
        )

    indexer_1layer_us = _time_event_us(_run_indexer)
    del backend
    torch.cuda.empty_cache()

    # 2. BF16 Main Sparse Attention baseline (8 layers)
    q_tok = torch.randn((1, num_q_heads, 1, head_dim), dtype=torch.bfloat16, device=device) * 0.1
    k_dense = torch.randn((1, num_kv_heads, max_cache_len, head_dim), dtype=torch.bfloat16, device=device) * 0.1
    v_dense = torch.randn((1, num_kv_heads, max_cache_len, head_dim), dtype=torch.bfloat16, device=device) * 0.1
    slots = torch.linspace(0, seq_len - 1, steps=512, device=device).to(torch.int32).view(1, 1, 512)
    bf16_attn_1layer_us = _time_event_us(
        lambda: triton_sparse_attention(q_tok, k_dense, v_dense, slots, scaling=scaling)
    )
    del k_dense, v_dense
    torch.cuda.empty_cache()

    # 3. KIVI K8V4 & K4V4: Main Attn, Reduction, KV Update (non-boundary), Quantization Flush (boundary)
    kivi_stages: dict[str, Any] = {}
    for mode_name, ns in (("kivi_k8v4", k8v4_splits), ("kivi_k4v4", k4v4_splits)):
        from hhsa.cache.hybrid_kivi_static_cache import KIVI_CACHE_MODES, KiviStaticCacheLayer
        from hhsa.cache.quantized_kv_cache import QuantizedKVConfig

        kb, vb = KIVI_CACHE_MODES[mode_name]
        cfg = QuantizedKVConfig(
            bits=8, group_size=64, key_bits=kb, value_bits=vb,
            key_quant_axis="per_channel", value_quant_axis="per_token",
            quantize_recent_window=128, sink_tokens=4,
        )
        layer = KiviStaticCacheLayer(kivi_config=cfg, layer_idx=3, max_cache_len=max_cache_len)
        # Fast prefill init using chunks to avoid huge temporary allocations at 128K
        k_init = torch.randn((1, num_kv_heads, 256, head_dim), dtype=torch.bfloat16, device=device) * 0.1
        v_init = torch.randn((1, num_kv_heads, 256, head_dim), dtype=torch.bfloat16, device=device) * 0.1
        layer.lazy_initialization(k_init, v_init)
        del k_init, v_init
        # Set counters directly to seq_len (non-boundary) to benchmark steady-state decode kernels
        q_groups = max(0, (seq_len - 4 - 128) // 64)
        layer.total_len_buf.fill_(seq_len)
        layer.quant_len_buf.fill_(q_groups * 64)

        out_buf = torch.empty_like(q_tok)
        ws = allocate_kivi_splitk_workspace(num_q_heads, head_dim, ns, device) if ns > 1 else None

        total_attn_1layer_us = _time_event_us(
            lambda: triton_kivi_static_sparse_attention(
                q_tok, layer, slots, scaling=scaling, num_splits=ns, splitk_workspace=ws, out=out_buf
            )
        )
        reduce_1layer_us = 0.0
        if ns > 1 and ws is not None:
            block_d = 1 << (head_dim - 1).bit_length()
            reduce_1layer_us = _time_event_us(
                lambda: _static_kivi_sparse_attn_splitk_reduce_kernel[(num_q_heads,)](
                    ws.partial_acc, ws.partial_m, ws.partial_l, out_buf,
                    ws.partial_acc.stride(0), ws.partial_acc.stride(1), ws.partial_acc.stride(2),
                    ws.partial_m.stride(0), ws.partial_m.stride(1),
                    ws.partial_l.stride(0), ws.partial_l.stride(1),
                    out_buf.stride(1), out_buf.stride(3),
                    NUM_SPLITS=ns, D=head_dim, BLOCK_D=block_d, num_warps=4,
                )
            )
        stage1_1layer_us = round(max(0.0, total_attn_1layer_us - reduce_1layer_us), 3)

        # KV Update non-boundary vs boundary-flush (quantization)
        k_new = torch.randn((1, num_kv_heads, 1, head_dim), dtype=torch.bfloat16, device=device) * 0.1
        v_new = torch.randn((1, num_kv_heads, 1, head_dim), dtype=torch.bfloat16, device=device) * 0.1

        # Non-boundary position: (pos + 1 - 4 - 128) % 64 != 0
        non_bound_pos = 4 + 128 + q_groups * 64 + 10
        def _kv_non_bound():
            layer.total_len_buf.fill_(non_bound_pos)
            static_kivi_decode_append_and_flush(
                k_new=k_new, v_new=v_new, sink_k=layer.sink_k, sink_v=layer.sink_v,
                res_k=layer.res_k, res_v=layer.res_v, kq_p=layer.kq_p, kq_s=layer.kq_s,
                kq_z=layer.kq_z, vq_p=layer.vq_p, vq_s=layer.vq_s, vq_z=layer.vq_z,
                total_len_buf=layer.total_len_buf, quant_len_buf=layer.quant_len_buf,
                sink_tokens=4, recent_window=128, group_size=64, key_bits=kb, value_bits=vb,
            )

        # Boundary position: (pos + 1 - 4 - 128) % 64 == 0 (triggers full K + V group flush!)
        bound_pos = 4 + 128 + (q_groups + 1) * 64 - 1
        def _kv_bound():
            layer.total_len_buf.fill_(bound_pos)
            static_kivi_decode_append_and_flush(
                k_new=k_new, v_new=v_new, sink_k=layer.sink_k, sink_v=layer.sink_v,
                res_k=layer.res_k, res_v=layer.res_v, kq_p=layer.kq_p, kq_s=layer.kq_s,
                kq_z=layer.kq_z, vq_p=layer.vq_p, vq_s=layer.vq_s, vq_z=layer.vq_z,
                total_len_buf=layer.total_len_buf, quant_len_buf=layer.quant_len_buf,
                sink_tokens=4, recent_window=128, group_size=64, key_bits=kb, value_bits=vb,
            )

        kv_non_bound_us = _time_event_us(_kv_non_bound, iters=30)
        kv_bound_us = _time_event_us(_kv_bound, iters=30)
        quant_flush_overhead_us = round(max(0.0, kv_bound_us - kv_non_bound_us), 3)
        amortized_kv_quant_us = round(kv_non_bound_us + quant_flush_overhead_us / 64.0, 3)

        kivi_stages[mode_name] = {
            "num_splits": ns,
            "workspace_bytes": ws.bytes() if ws is not None else 0,
            "main_attention_stage1_1layer_us": stage1_1layer_us,
            "reduction_stage2_1layer_us": reduce_1layer_us,
            "main_attention_total_1layer_us": total_attn_1layer_us,
            "kv_update_non_boundary_1layer_us": kv_non_bound_us,
            "kv_update_boundary_flush_1layer_us": kv_bound_us,
            "quantization_flush_overhead_1layer_us": quant_flush_overhead_us,
            "amortized_kv_update_plus_quant_1layer_us": amortized_kv_quant_us,
            "projected_8layer_ms": {
                "indexer_scoring_4leaders_ms": round((indexer_1layer_us * n_leaders) / 1000.0, 4),
                "main_attention_stage1_ms": round((stage1_1layer_us * n_full) / 1000.0, 4),
                "reduction_stage2_ms": round((reduce_1layer_us * n_full) / 1000.0, 4),
                "kv_update_non_boundary_ms": round((kv_non_bound_us * n_full) / 1000.0, 4),
                "quantization_flush_boundary_step_ms": round((quant_flush_overhead_us * n_full) / 1000.0, 4),
                "amortized_kv_quant_ms": round((amortized_kv_quant_us * n_full) / 1000.0, 4),
            },
        }
        del layer, ws
        torch.cuda.empty_cache()

    return {
        "seq_len": seq_len,
        "indexer_scoring_1leader_us": indexer_1layer_us,
        "indexer_scoring_4leaders_ms": round((indexer_1layer_us * n_leaders) / 1000.0, 4),
        "bf16_sparse_attention_1layer_us": bf16_attn_1layer_us,
        "bf16_sparse_attention_8layers_ms": round((bf16_attn_1layer_us * n_full) / 1000.0, 4),
        "kivi": kivi_stages,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=Path("/vol/models"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/vol/checkpoints/runs/phase8_mi300x/r2_qwen35_9b_5m_s42/indexer.pt"),
    )
    parser.add_argument("--lengths", type=int, nargs="+", default=[65536, 131072])
    parser.add_argument("--gen-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--k8v4-splits", type=int, default=8)
    parser.add_argument("--k4v4-splits", type=int, default=8)
    parser.add_argument("--max-wall-s", type=float, default=1060.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    host = HOSTS["qwen35-9b"]
    model_dir = args.model_root / host.repo / host.revision
    _log(t0, f"Loading Qwen3.5-9B-Base from {model_dir} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    text_cfg = model.config.get_text_config(decoder=True)
    num_q_heads = int(text_cfg.num_attention_heads)
    num_kv_heads = int(text_cfg.num_key_value_heads)
    head_dim = int(getattr(text_cfg, "head_dim", text_cfg.hidden_size // num_q_heads))
    full_attn_layers = [
        i for i, lt in enumerate(text_cfg.layer_types) if str(lt) == "full_attention"
    ]
    follower_to_leader_g4 = dict(DEFAULT_F2L)
    bank, _meta = IndexerBank.load_checkpoint(args.checkpoint, map_location=device)
    bank = bank.to(device=device, dtype=torch.bfloat16).eval()

    # One-time global model JIT warmup
    _log(t0, "Running one-time global model JIT warmup (L=512)...")
    t_jit0 = time.perf_counter()
    with torch.inference_mode():
        warm_prompt = _build_real_text_prompt(tokenizer, target_len=512, include_needle=False, device=device)
        warm_cache = StaticCache(config=model.config, max_cache_len=528)
        w_out = model(
            input_ids=warm_prompt,
            cache_position=torch.arange(512, device=device, dtype=torch.long),
            use_cache=True, logits_to_keep=1, **{host.cache_argument: warm_cache},
        )
        w_tok = w_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for s in range(2):
            w_out = model(
                input_ids=w_tok,
                cache_position=torch.tensor([512 + s], device=device, dtype=torch.long),
                use_cache=True, logits_to_keep=1, **{host.cache_argument: warm_cache},
            )
            w_tok = w_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        synchronize(device)
        del warm_cache, warm_prompt, w_out, w_tok
        gc.collect()
        torch.cuda.empty_cache()
    global_jit_ms = round((time.perf_counter() - t_jit0) * 1000.0, 3)
    _log(t0, f"Global JIT warmup done in {global_jit_ms:.1f} ms")

    arm_configs = [
        ("dense_bf16_triton_splitk_graph", "dense", "bf16_static"),
        ("hhsa_bf16_g4_mode_e", "sparse", "bf16_static"),
        ("hhsa_k8v4_g4_mode_e", "sparse", "kivi_k8v4"),
        ("hhsa_k4v4_g4_mode_e", "sparse", "kivi_k4v4"),
    ]

    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_total_vram_mib": round(torch.cuda.get_device_properties(device).total_memory / (1024.0**2), 2),
        "global_model_jit_compile_ms": global_jit_ms,
        "protocol": {
            "requested_lengths": list(args.lengths),
            "gen_tokens": int(args.gen_tokens),
            "repeats": int(args.repeats),
            "warmup_steps": int(args.warmup_steps),
            "kivi_splits": {"k8v4": int(args.k8v4_splits), "k4v4": int(args.k4v4_splits)},
            "max_wall_s": float(args.max_wall_s),
        },
        "lengths_completed": [],
        "feasibility_decisions": {},
        "results_by_length": {},
    }

    adapter = Qwen35Adapter()
    adapter.install(model)
    last_len_wall_s: float | None = None
    last_len_peak_vram_mib: float = 0.0
    try:
        for seq_len in args.lengths:
            elapsed_s = time.perf_counter() - t0
            remaining_s = args.max_wall_s - elapsed_s

            # Dynamic feasibility check before launching >64K length
            if last_len_wall_s is not None and seq_len > 65536:
                # 128K prefill is ~2.8x-3.5x of 64K (O(L^2) on 8 full-attn layers, O(L) on 24 GDN layers)
                projected_wall_s = last_len_wall_s * 3.0
                feasible_time = projected_wall_s < remaining_s
                decision = {
                    "elapsed_s": round(elapsed_s, 2),
                    "remaining_wall_s": round(remaining_s, 2),
                    "prev_length_wall_s": round(last_len_wall_s, 2),
                    "projected_wall_s": round(projected_wall_s, 2),
                    "prev_peak_vram_mib": round(last_len_peak_vram_mib, 2),
                    "proceed": feasible_time,
                    "reason": "sufficient_budget_and_time" if feasible_time else "insufficient_remaining_wall_time_preserving_64k",
                }
                summary["feasibility_decisions"][str(seq_len)] = decision
                _log(t0, f"Feasibility check for L={seq_len}: {json.dumps(decision)}")
                if not feasible_time:
                    _log(t0, f"Stopping before L={seq_len} to preserve completed results within budget.")
                    break

            t_len0 = time.perf_counter()
            _log(t0, f"================ Context Length L={seq_len} ================")
            prompt = _build_real_text_prompt(tokenizer, target_len=seq_len, include_needle=False, device=device)
            max_cache_len = seq_len + args.gen_tokens + args.warmup_steps + 16

            # Stage-level micro-scaling breakdown first
            _log(t0, f"Measuring stage scaling breakdown at L={seq_len}...")
            stage_breakdown = measure_stage_scaling_breakdown(
                seq_len=seq_len,
                bank=bank,
                full_attn_layers=full_attn_layers,
                follower_to_leader_g4=follower_to_leader_g4,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                k8v4_splits=int(args.k8v4_splits),
                k4v4_splits=int(args.k4v4_splits),
                device=device,
            )

            len_entry: dict[str, Any] = {
                "seq_len": seq_len,
                "stage_scaling_breakdown": stage_breakdown,
                "arms": {},
                "comparison_vs_dense": {},
            }
            cur_max_vram = 0.0

            for idx, (arm_name, kind, cache_mode) in enumerate(arm_configs, start=1):
                _log(t0, f"--- L={seq_len} Arm {idx}/{len(arm_configs)}: {arm_name} ({cache_mode}) ---")
                if kind == "dense":
                    backend: Any = StaticDenseTritonGraphBackend(
                        num_q_heads=num_q_heads, head_dim=head_dim, device=device
                    )
                else:
                    k_splits = (
                        int(args.k8v4_splits) if cache_mode == "kivi_k8v4"
                        else (int(args.k4v4_splits) if cache_mode == "kivi_k4v4" else 1)
                    )
                    backend = StaticFusedSparseBackend(
                        indexer_bank=bank,
                        full_attention_layers=full_attn_layers,
                        follower_to_leader=follower_to_leader_g4,
                        max_cache_len=max_cache_len,
                        token_budget=512,
                        candidate_budget=2048,
                        mandatory_sink_blocks=1,
                        dtype=torch.bfloat16,
                        device=device,
                        enable_partial_graph=False,
                        kivi_num_splits=k_splits,
                        num_q_heads=num_q_heads,
                        head_dim=head_dim,
                    )
                adapter.set_attention_backend(backend)
                try:
                    res = run_arm_length_benchmark(
                        model=model,
                        arm_name=arm_name,
                        cache_mode=cache_mode,
                        backend=backend,
                        cache_argument=host.cache_argument,
                        prompt=prompt,
                        seq_len=seq_len,
                        gen_tokens=args.gen_tokens,
                        repeats=args.repeats,
                        warmup_steps=args.warmup_steps,
                        device=device,
                    )
                    len_entry["arms"][arm_name] = res
                    cur_max_vram = max(cur_max_vram, float(res["memory_mib"]["peak_allocated_mib"]))
                    _log(
                        t0,
                        f"L={seq_len} {arm_name}: med={res['decode_wall_ms_per_tok']['median']:.4f}ms/tok "
                        f"std={res['decode_wall_ms_per_tok']['std']:.4f} TTFT={res['ttft_ms']['median']:.1f}ms "
                        f"PrefillPeak={res['memory_mib']['prefill_peak_allocated_mib']:.1f}MiB "
                        f"DecodePeak={res['memory_mib']['decode_peak_allocated_mib']:.1f}MiB "
                        f"KV={res['memory_mib']['kv_cache_live_mib']:.1f}MiB ({res['memory_mib']['kv_compression_ratio']:.2f}x)",
                    )
                except torch.cuda.OutOfMemoryError as oom_exc:
                    gc.collect()
                    torch.cuda.empty_cache()
                    len_entry["arms"][arm_name] = {"status": "oom", "error": str(oom_exc)}
                    _log(t0, f"L={seq_len} {arm_name}: OOM ({oom_exc})")
                finally:
                    del backend
                    gc.collect()
                    torch.cuda.empty_cache()

            # Per-repeat speed ratios vs dense at this length
            d_vals = len_entry["arms"].get("dense_bf16_triton_splitk_graph", {}).get("decode_wall_ms_per_tok", {}).get("values", [])
            for arm_name, _, _ in arm_configs:
                if arm_name == "dense_bf16_triton_splitk_graph":
                    continue
                a_vals = len_entry["arms"].get(arm_name, {}).get("decode_wall_ms_per_tok", {}).get("values", [])
                if d_vals and a_vals and len(d_vals) == len(a_vals):
                    ratios = [round(d / max(1e-9, a), 5) for d, a in zip(d_vals, a_vals)]
                    med_r = round(statistics.median(ratios), 5)
                    len_entry["comparison_vs_dense"][arm_name] = {
                        "per_repeat_speed_ratios": ratios,
                        "median_speed_ratio": med_r,
                        "speedup_pct": round((med_r - 1.0) * 100.0, 2),
                    }

            last_len_wall_s = time.perf_counter() - t_len0
            last_len_peak_vram_mib = cur_max_vram
            len_entry["length_wall_s"] = round(last_len_wall_s, 2)

            # Persist this context length immediately (incremental save)
            per_len_path = args.out_dir / f"s1_kivi_graph_long_L{seq_len}.json"
            per_len_path.write_text(json.dumps(len_entry, indent=2), encoding="utf-8")
            summary["lengths_completed"].append(seq_len)
            summary["results_by_length"][str(seq_len)] = len_entry
            (args.out_dir / "s1_kivi_graph_long_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            _log(t0, f"Persisted {per_len_path} (wall={last_len_wall_s:.1f}s)")
            del prompt
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        adapter.uninstall(model)

    summary["process_status"] = "ok"
    ok_64k = 65536 in summary["lengths_completed"] and all(
        summary["results_by_length"]["65536"]["arms"].get(a, {}).get("status") == "ok"
        for a, _, _ in arm_configs
    )
    summary["quality_gate"] = {
        "passed": ok_64k,
        "checks": {"completed_64k_all_arms": ok_64k},
        "failed_checks": [] if ok_64k else ["completed_64k_all_arms"],
    }
    out_summary = args.out_dir / "s1_kivi_graph_long_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _log(t0, f"Completed progressive expansion: lengths={summary['lengths_completed']} | GATE={'PASS' if ok_64k else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
