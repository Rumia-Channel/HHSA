"""KIVI K8V4 / K4V4 + Full-Model CUDA Graph Evaluation & Audit Harness.

Compares 4 primary arms on Qwen3.5-9B-Base (A100-SXM4-80GB, zero CUPTI):
  1. `dense_bf16_triton_splitk_graph` (Fair unpenalized Split-K Triton Dense + Graph)
  2. `hhsa_bf16_g4_mode_e`            (HHSA Selective g4 BF16 StaticCache + Graph)
  3. `hhsa_k8v4_g4_mode_e`            (HHSA Selective g4 HybridKiviStaticCache K8V4 + Graph)
  4. `hhsa_k4v4_g4_mode_e`            (HHSA Selective g4 HybridKiviStaticCache K4V4 + Graph)

Strictly separates:
  - Audit A (Implementation Parity): Eager vs Full-Model CUDA Graph Replay across >= 2
    quantization group boundaries (140 continuous decode steps, G=64), checking exact
    tokens, FP32-buffered logits, GDN 48-tensor bit-exactness, KIVI quantized + ring
    buffer parity, and Indexer cache / selected-slot parity.
  - Audit B (Quality Non-Inferiority): Dense BF16 vs HHSA (BF16 / K8V4 / K4V4) Needle
    retrieval, top-1/top-5 logit agreement, cosine similarity, and KL divergence.
  - Decoupled Gate: `process_status: "ok"` vs `quality_gate: {passed, checks, failed_checks}`.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer, StaticCache

from hhsa.adapters.hybrid import Qwen35Adapter
from hhsa.cache.hybrid_kivi_static_cache import (
    HybridKiviStaticCache,
    make_hybrid_kivi_static_cache_for_mode,
)
from hhsa.cache.hybrid_static_graph import (
    StaticFusedSparseBackend,
    compare_gdn_snapshots,
    snapshot_gdn_states,
)
from hhsa.core.indexer import IndexerBank
from hhsa.eval.e2e_benchmark import HOSTS
from hhsa.eval.s1_stage_b_optimized import (
    DEFAULT_F2L,
    PASSKEY_VALUE,
    AuditedFullModelGraphRunner,
    _build_real_text_prompt,
    _compare_logits,
    _compare_selected_slots,
    _compare_tensor_maps,
    _log,
    _measure_static_cache_mib,
    _restore_gdn_states_inplace,
    _restore_inplace_pairs,
    _restore_static_cache_lengths_inplace,
    _sha256_file,
    _snapshot_indexer_blocks,
    _snapshot_indexer_tail,
    _snapshot_selected_slots,
    _summarize_samples,
)
from hhsa.kernels.triton_dense_static_decode import StaticDenseTritonGraphBackend
from hhsa.utils.device import synchronize


def _compare_kivi_caches(
    ref_cache: HybridKiviStaticCache,
    cand_cache: HybridKiviStaticCache,
) -> dict[str, Any]:
    """Compare all active KIVI static buffers (quantized payloads/scales + ring + counters)."""
    max_kq_p = 0.0
    max_kq_s = 0.0
    max_vq_p = 0.0
    max_vq_s = 0.0
    max_res = 0.0
    len_match = True
    quant_groups_end = 0

    for lid in ref_cache.full_attention_layers:
        rl = ref_cache.get_kivi_layer(lid)
        cl = cand_cache.get_kivi_layer(lid)
        r_tot = int(rl.total_len_buf.item())
        c_tot = int(cl.total_len_buf.item())
        r_q = int(rl.quant_len_buf.item())
        c_q = int(cl.quant_len_buf.item())
        if r_tot != c_tot or r_q != c_q:
            len_match = False
            continue
        ng = r_q // rl.group_size
        quant_groups_end = ng
        if ng > 0:
            max_kq_p = max(max_kq_p, float((rl.kq_p[:, :, :ng].int() - cl.kq_p[:, :, :ng].int()).abs().max().item()))
            max_kq_s = max(
                max_kq_s,
                float((rl.kq_s[:, :, :ng].float() - cl.kq_s[:, :, :ng].float()).abs().max().item()),
                float((rl.kq_z[:, :, :ng].float() - cl.kq_z[:, :, :ng].float()).abs().max().item()),
            )
            max_vq_p = max(max_vq_p, float((rl.vq_p[:, :, :r_q].int() - cl.vq_p[:, :, :r_q].int()).abs().max().item()))
            max_vq_s = max(max_vq_s, float((rl.vq_s[:, :, :r_q].float() - cl.vq_s[:, :, :r_q].float()).abs().max().item()))
            if rl.vq_z is not None and cl.vq_z is not None:
                max_vq_s = max(max_vq_s, float((rl.vq_z[:, :, :r_q].float() - cl.vq_z[:, :, :r_q].float()).abs().max().item()))

        # Compare live residual slots in the ring buffer
        rem = r_tot - rl.sink_tokens
        res_count = max(0, rem - r_q)
        if res_count > 0:
            rel_idx = torch.arange(r_q, r_q + res_count, device=rl.res_k.device, dtype=torch.long)
            ring_idx = rel_idx % rl.ring_capacity
            rk_d = float((rl.res_k[:, :, ring_idx, :].float() - cl.res_k[:, :, ring_idx, :].float()).abs().max().item())
            rv_d = float((rl.res_v[:, :, ring_idx, :].float() - cl.res_v[:, :, ring_idx, :].float()).abs().max().item())
            max_res = max(max_res, rk_d, rv_d)

    max_all = max(max_kq_p, max_kq_s, max_vq_p, max_vq_s, max_res)
    return {
        "lengths_match": len_match,
        "quant_groups_end": quant_groups_end,
        "kq_payload_max_diff": max_kq_p,
        "kq_scale_zp_max_diff": max_kq_s,
        "vq_payload_max_diff": max_vq_p,
        "vq_scale_zp_max_diff": max_vq_s,
        "recent_ring_max_diff": max_res,
        "max_abs_diff": max_all,
        "bit_exact": bool(len_match and max_all == 0.0),
    }


def _compare_logits_quality_vs_dense(
    dense_fp32: torch.Tensor, cand_fp32: torch.Tensor
) -> dict[str, Any]:
    """Audit B: Quality non-inferiority metrics of HHSA (BF16/K8V4/K4V4) vs Fair Triton Dense."""
    d_vec = dense_fp32.view(-1).to(torch.float32)
    c_vec = cand_fp32.view(-1).to(torch.float32)
    p_dense = F.softmax(d_vec, dim=-1)
    log_p_dense = F.log_softmax(d_vec, dim=-1)
    log_p_cand = F.log_softmax(c_vec, dim=-1)
    kl_div = float((p_dense * (log_p_dense - log_p_cand)).sum().item())
    cos_sim = float(F.cosine_similarity(d_vec.unsqueeze(0), c_vec.unsqueeze(0)).item())
    d_top5 = torch.topk(d_vec, k=5).indices.tolist()
    c_top5 = torch.topk(c_vec, k=5).indices.tolist()
    return {
        "top1_match_vs_dense": d_top5[0] == c_top5[0],
        "top5_overlap_vs_dense": len(set(d_top5) & set(c_top5)),
        "cosine_sim_vs_dense": round(cos_sim, 6),
        "kl_div_vs_dense": round(kl_div, 6),
        "max_abs_diff_vs_dense": round(float((d_vec - c_vec).abs().max().item()), 6),
    }


def _measure_bf16_static_cache_breakdown(cache: Any, active_seq_len: int) -> dict[str, Any]:
    """Unified byte breakdown for BF16 StaticCache separating KV-only vs GDN state."""
    reserved_kv = 0
    active_kv = 0
    gdn_bytes = 0
    for layer in getattr(cache, "layers", []) or []:
        k = getattr(layer, "keys", None)
        v = getattr(layer, "values", None)
        if isinstance(k, torch.Tensor) and k.numel() > 0:
            reserved_kv += int(k.numel() * k.element_size())
            max_len = int(k.shape[2]) if k.ndim >= 3 else active_seq_len
            eff_len = min(int(active_seq_len), max_len)
            active_kv += int((k.numel() // max(1, max_len)) * eff_len * k.element_size())
        if isinstance(v, torch.Tensor) and v.numel() > 0:
            reserved_kv += int(v.numel() * v.element_size())
            max_len = int(v.shape[2]) if v.ndim >= 3 else active_seq_len
            eff_len = min(int(active_seq_len), max_len)
            active_kv += int((v.numel() // max(1, max_len)) * eff_len * v.element_size())
        for attr in ("conv_states", "recurrent_states"):
            st = getattr(layer, attr, None)
            if isinstance(st, dict):
                for t in st.values():
                    if isinstance(t, torch.Tensor):
                        gdn_bytes += int(t.numel() * t.element_size())
            elif isinstance(st, (list, tuple)):
                for t in st:
                    if isinstance(t, torch.Tensor):
                        gdn_bytes += int(t.numel() * t.element_size())
            elif isinstance(st, torch.Tensor):
                gdn_bytes += int(st.numel() * st.element_size())
    return {
        "reserved_kv_bytes": reserved_kv,
        "active_kv_bytes": active_kv,
        "gdn_state_bytes": gdn_bytes,
        "reserved_total_cache_bytes": reserved_kv + gdn_bytes,
        "active_total_cache_bytes": active_kv + gdn_bytes,
        "reserved_kv_compression_ratio": 1.0,
        "active_kv_compression_ratio": 1.0,
    }


def _build_cache(
    cache_mode: str, *, model_config: Any, max_cache_len: int
) -> StaticCache:
    if cache_mode == "bf16_static":
        return StaticCache(config=model_config, max_cache_len=max_cache_len)
    return make_hybrid_kivi_static_cache_for_mode(
        cache_mode,
        model_config=model_config,
        max_cache_len=max_cache_len,
        group_size=64,
        recent_window=128,
        sink_tokens=4,
    )


@torch.inference_mode()
def run_arm_length_benchmark(
    *,
    model: torch.nn.Module,
    arm_name: str,
    cache_mode: str,
    backend: Any,
    cache_argument: str,
    prompt: torch.Tensor,
    seq_len: int,
    gen_tokens: int,
    repeats: int,
    warmup_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    """Benchmark one arm at one length with Full-Model CUDA Graph and exact VRAM accounting."""
    max_cache_len = seq_len + gen_tokens + warmup_steps + 16
    prefill_cp = torch.arange(seq_len, device=device, dtype=torch.long)

    wall_ms_list: list[float] = []
    cuda_ms_list: list[float] = []
    ttft_ms_list: list[float] = []
    e2e_steady_list: list[float] = []
    e2e_cold_list: list[float] = []
    jit_warmup_list: list[float] = []
    graph_capture_list: list[float] = []
    kv_live_mib_list: list[float] = []
    gdn_mib_list: list[float] = []
    comp_ratio_list: list[float] = []
    graph_res_mib_list: list[float] = []
    prefill_peak_alloc_list: list[float] = []
    decode_peak_alloc_list: list[float] = []
    peak_alloc_list: list[float] = []
    peak_res_list: list[float] = []
    detailed_mem_last: dict[str, Any] = {}
    audits: list[dict[str, Any]] = []

    for rep in range(repeats):
        gc.collect()
        torch.cuda.empty_cache()
        synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        if backend is not None and hasattr(backend, "reset_state"):
            backend.reset_state()

        cache = _build_cache(cache_mode, model_config=model.config, max_cache_len=max_cache_len)

        synchronize(device)
        t_p0 = time.perf_counter()
        out_pre = model(
            input_ids=prompt,
            cache_position=prefill_cp,
            use_cache=True,
            logits_to_keep=1,
            **{cache_argument: cache},
        )
        first_tok = out_pre.logits[:, -1, :].argmax(dim=-1, keepdim=True).clone()
        synchronize(device)
        ttft_ms = (time.perf_counter() - t_p0) * 1000.0
        prefill_peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0**2)
        prefill_peak_alloc_list.append(prefill_peak_mib)

        if isinstance(cache, HybridKiviStaticCache):
            kv_live_mib_list.append(cache.live_bytes() / (1024.0**2))
            gdn_mib_list.append(cache.gdn_state_bytes() / (1024.0**2))
            comp_ratio_list.append(cache.compression_ratio())
            detailed_mem_last = cache.detailed_memory_breakdown()
        else:
            bd = _measure_bf16_static_cache_breakdown(cache, active_seq_len=seq_len)
            kv_live_mib_list.append(bd["reserved_kv_bytes"] / (1024.0**2))
            gdn_mib_list.append(bd["gdn_state_bytes"] / (1024.0**2))
            comp_ratio_list.append(1.0)
            detailed_mem_last = bd

        runner = AuditedFullModelGraphRunner(
            model,
            cache=cache,
            cache_argument=cache_argument,
            device=device,
            capture_logits=False,
        )
        audit = runner.capture(first_tok, start_pos=seq_len, warmup_steps=warmup_steps)
        if not audit.captured or audit.fallback_to_eager:
            raise RuntimeError(
                f"Full-Model CUDA Graph capture failed for {arm_name} L={seq_len} rep={rep}: {audit}"
            )
        jit_warmup_list.append(runner.jit_warmup_ms)
        graph_capture_list.append(runner.graph_capture_ms)
        graph_res_mib_list.append(runner.graph_dedicated_reserved_mib)

        tok_buf = torch.empty((gen_tokens,), device=device, dtype=torch.long)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t_d0 = time.perf_counter()
        ev_s.record()
        for step in range(gen_tokens):
            out_tok = runner.replay()
            tok_buf[step] = out_tok.squeeze()
        ev_e.record()
        synchronize(device)
        decode_total_wall_ms = (time.perf_counter() - t_d0) * 1000.0
        decode_total_cuda_ms = float(ev_s.elapsed_time(ev_e))

        wall_ms_list.append(decode_total_wall_ms / gen_tokens)
        cuda_ms_list.append(decode_total_cuda_ms / gen_tokens)
        ttft_ms_list.append(ttft_ms)
        e2e_steady_list.append(ttft_ms + decode_total_wall_ms)
        e2e_cold_list.append(
            ttft_ms + runner.jit_warmup_ms + runner.graph_capture_ms + decode_total_wall_ms
        )
        decode_peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0**2)
        decode_peak_alloc_list.append(decode_peak_mib)
        peak_alloc_list.append(max(prefill_peak_mib, decode_peak_mib))
        peak_res_list.append(torch.cuda.max_memory_reserved(device) / (1024.0**2))
        audits.append(runner.audit.as_dict())

        del runner, cache, out_pre, tok_buf
        gc.collect()
        torch.cuda.empty_cache()

    wall_stats = _summarize_samples(wall_ms_list)
    med_wall = float(wall_stats["median"])
    return {
        "status": "ok",
        "seq_len": seq_len,
        "gen_tokens": gen_tokens,
        "repeats": repeats,
        "cache_mode": cache_mode,
        "decode_wall_ms_per_tok": wall_stats,
        "decode_cuda_event_ms_per_tok": _summarize_samples(cuda_ms_list),
        "decode_tok_s_median": round(1000.0 / max(1e-6, med_wall), 2),
        "ttft_ms": _summarize_samples(ttft_ms_list),
        "e2e_steady_ms": _summarize_samples(e2e_steady_list),
        "e2e_cold_start_ms": _summarize_samples(e2e_cold_list),
        "init_timings_excluded_from_decode": {
            "first_repeat_jit_warmup_ms": round(jit_warmup_list[0], 3),
            "steady_repeat_warmup_ms": _summarize_samples(jit_warmup_list[1:] or jit_warmup_list),
            "graph_capture_ms": _summarize_samples(graph_capture_list),
        },
        "memory_mib": {
            "prefill_peak_allocated_mib": round(max(prefill_peak_alloc_list), 2),
            "decode_peak_allocated_mib": round(max(decode_peak_alloc_list), 2),
            "peak_allocated_mib": round(max(peak_alloc_list), 2),
            "peak_reserved_mib": round(max(peak_res_list), 2),
            "kv_cache_live_mib": round(statistics.median(kv_live_mib_list), 2),
            "gdn_state_mib": round(statistics.median(gdn_mib_list), 2),
            "kv_compression_ratio": round(statistics.median(comp_ratio_list), 3),
            "graph_dedicated_reserved_mib": round(statistics.median(graph_res_mib_list), 2),
            "kivi_splitk_workspace_bytes": (
                backend.kivi_workspace_bytes() if hasattr(backend, "kivi_workspace_bytes") else 0
            ),
            "detailed_kivi_breakdown": detailed_mem_last,
        },
        "graph_audit_summary": {
            "all_captured": all(a["captured"] for a in audits),
            "any_fallback_to_eager": any(a["fallback_to_eager"] for a in audits),
            "replays_per_repeat": [a["graph_replay_count"] for a in audits],
        },
    }


@torch.inference_mode()
def run_audits_a_and_b(
    *,
    model: torch.nn.Module,
    adapter: Qwen35Adapter,
    tokenizer: Any,
    bank: Any,
    cache_argument: str,
    vocab_size: int,
    num_q_heads: int,
    head_dim: int,
    full_attn_layers: list[int],
    follower_to_leader_g4: dict[int, int],
    parity_lengths: list[int],
    parity_gen_tokens: int,
    k8v4_splits: int = 8,
    k4v4_splits: int = 8,
    device: torch.device,
    t0: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Audit A (Graph vs Eager Parity across >=2 KIVI boundaries) and Audit B (Dense vs HHSA Quality)."""

    audit_a: dict[str, Any] = {
        "description": "Graph vs Eager implementation parity across multiple KIVI quantization group boundaries",
        "gen_tokens": parity_gen_tokens,
        "cases": {},
    }
    audit_b: dict[str, Any] = {
        "description": "Dense BF16 vs HHSA (BF16 / K8V4 / K4V4) quality non-inferiority",
        "cases": {},
    }

    arms_spec = [
        ("dense_bf16_triton_splitk_graph", "dense", "bf16_static"),
        ("hhsa_bf16_g4_mode_e", "sparse", "bf16_static"),
        ("hhsa_k8v4_g4_mode_e", "sparse", "kivi_k8v4"),
        ("hhsa_k4v4_g4_mode_e", "sparse", "kivi_k4v4"),
    ]

    for seq_len in parity_lengths:
        for task_name, include_needle in (("natural_prose", False), ("needle_retrieval", True)):
            case_key = f"{task_name}_L{seq_len}"
            audit_a["cases"][case_key] = {}
            audit_b["cases"][case_key] = {}
            prompt = _build_real_text_prompt(
                tokenizer, target_len=seq_len, include_needle=include_needle, device=device
            )
            max_cache_len = seq_len + parity_gen_tokens + 24

            dense_ref_logits_0: torch.Tensor | None = None
            dense_ref_text: str = ""

            for arm_name, kind, cache_mode in arms_spec:
                if kind == "dense":
                    backend: Any = StaticDenseTritonGraphBackend(
                        num_q_heads=num_q_heads,
                        head_dim=head_dim,
                        device=device,
                    )
                else:
                    k_splits = k8v4_splits if cache_mode == "kivi_k8v4" else (k4v4_splits if cache_mode == "kivi_k4v4" else 1)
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

                # --- Pass 1: Eager reference ---
                if hasattr(backend, "reset_state"):
                    backend.reset_state()
                cache_eager = _build_cache(cache_mode, model_config=model.config, max_cache_len=max_cache_len)
                out_pre = model(
                    input_ids=prompt,
                    cache_position=torch.arange(seq_len, device=device, dtype=torch.long),
                    use_cache=True,
                    logits_to_keep=1,
                    **{cache_argument: cache_eager},
                )
                start_kivi_groups = (
                    int(cache_eager.get_kivi_layer(full_attn_layers[0]).quant_len_buf.item()) // 64
                    if isinstance(cache_eager, HybridKiviStaticCache)
                    else 0
                )
                first_tok = out_pre.logits[:, -1, :].argmax(dim=-1, keepdim=True).clone()
                tok = first_tok
                eager_tokens: list[int] = []
                eager_logits_0: torch.Tensor | None = None
                eager_logits_last: torch.Tensor | None = None
                raw_logits_dtype: str | None = None
                eager_sel_0: dict[int, list[int]] | None = None
                eager_sel_last: dict[int, list[int]] | None = None

                for step in range(parity_gen_tokens):
                    cp = torch.tensor([seq_len + step], device=device, dtype=torch.long)
                    out_step = model(
                        input_ids=tok,
                        cache_position=cp,
                        use_cache=True,
                        logits_to_keep=1,
                        **{cache_argument: cache_eager},
                    )
                    logits_s = out_step.logits[:, -1, :]
                    if step == 0:
                        raw_logits_dtype = str(logits_s.dtype)
                        eager_logits_0 = logits_s.detach().to(device="cpu", dtype=torch.float32).clone()
                        if kind == "sparse":
                            eager_sel_0 = _snapshot_selected_slots(backend)
                    if step == parity_gen_tokens - 1:
                        eager_logits_last = logits_s.detach().to(device="cpu", dtype=torch.float32).clone()
                        if kind == "sparse":
                            eager_sel_last = _snapshot_selected_slots(backend)
                    tok = logits_s.argmax(dim=-1, keepdim=True)
                    eager_tokens.append(int(tok.item()))

                eager_gdn = snapshot_gdn_states(cache_eager)
                start_blk = seq_len // int(bank.config.block_size)
                end_blk = (seq_len + parity_gen_tokens) // int(bank.config.block_size) + 1
                eager_idx = (
                    _snapshot_indexer_blocks(backend, start_blk, end_blk) if kind == "sparse" else {}
                )
                end_kivi_groups = (
                    int(cache_eager.get_kivi_layer(full_attn_layers[0]).quant_len_buf.item()) // 64
                    if isinstance(cache_eager, HybridKiviStaticCache)
                    else 0
                )

                # --- Pass 2: Full-Model CUDA Graph Replay from exact step 0 ---
                if hasattr(backend, "reset_state"):
                    backend.reset_state()
                cache_graph = _build_cache(cache_mode, model_config=model.config, max_cache_len=max_cache_len)
                out_pre_g = model(
                    input_ids=prompt,
                    cache_position=torch.arange(seq_len, device=device, dtype=torch.long),
                    use_cache=True,
                    logits_to_keep=1,
                    **{cache_argument: cache_graph},
                )
                first_tok_g = out_pre_g.logits[:, -1, :].argmax(dim=-1, keepdim=True).clone()

                gdn_post_prefill = snapshot_gdn_states(cache_graph)
                kivi_post_prefill = (
                    cache_graph.snapshot_kivi_states()
                    if isinstance(cache_graph, HybridKiviStaticCache)
                    else None
                )
                idx_backup = _snapshot_indexer_tail(backend, start_blk) if kind == "sparse" else []

                runner = AuditedFullModelGraphRunner(
                    model,
                    cache=cache_graph,
                    cache_argument=cache_argument,
                    device=device,
                    vocab_size=vocab_size,
                    capture_logits=True,
                )
                audit = runner.capture(first_tok_g, start_pos=seq_len, warmup_steps=2)
                assert audit.captured and not audit.fallback_to_eager, f"Graph capture failed: {audit}"

                restored_gdn = _restore_gdn_states_inplace(cache_graph, gdn_post_prefill)
                assert restored_gdn == len(gdn_post_prefill)
                if isinstance(cache_graph, HybridKiviStaticCache):
                    assert kivi_post_prefill is not None
                    restored_kivi = cache_graph.restore_kivi_states_inplace(kivi_post_prefill)
                    assert restored_kivi == len(full_attn_layers)
                else:
                    restored_kv_len = _restore_static_cache_lengths_inplace(cache_graph, seq_len)
                    assert restored_kv_len >= len(full_attn_layers)
                _restore_inplace_pairs(idx_backup)
                runner.reset_cursor(first_tok_g, seq_len)

                graph_tokens: list[int] = []
                graph_logits_0: torch.Tensor | None = None
                graph_logits_last: torch.Tensor | None = None
                graph_sel_0: dict[int, list[int]] | None = None
                graph_sel_last: dict[int, list[int]] | None = None

                for step in range(parity_gen_tokens):
                    out_tok = runner.replay()
                    if step == 0:
                        synchronize(device)
                        graph_logits_0 = runner.last_logits_fp32_cpu()
                        if kind == "sparse":
                            graph_sel_0 = _snapshot_selected_slots(backend)
                    if step == parity_gen_tokens - 1:
                        synchronize(device)
                        graph_logits_last = runner.last_logits_fp32_cpu()
                        if kind == "sparse":
                            graph_sel_last = _snapshot_selected_slots(backend)
                    graph_tokens.append(int(out_tok.item()))

                graph_gdn = snapshot_gdn_states(cache_graph)
                graph_idx = (
                    _snapshot_indexer_blocks(backend, start_blk, end_blk) if kind == "sparse" else {}
                )

                matched = sum(1 for a, b in zip(eager_tokens, graph_tokens) if a == b)
                first_mm = next(
                    (i for i, (a, b) in enumerate(zip(eager_tokens, graph_tokens)) if a != b),
                    None,
                )
                eager_text = tokenizer.decode(
                    [int(first_tok.item())] + eager_tokens, skip_special_tokens=True
                )
                graph_text = tokenizer.decode(
                    [int(first_tok_g.item())] + graph_tokens, skip_special_tokens=True
                )

                entry_a: dict[str, Any] = {
                    "cache_mode": cache_mode,
                    "graph_audit": runner.audit.as_dict(),
                    "raw_logits_dtype": raw_logits_dtype,
                    "logit_capture_buffer_dtype": "torch.float32",
                    "exact_token_match": eager_tokens == graph_tokens,
                    "matched_tokens": matched,
                    "total_tokens": parity_gen_tokens,
                    "first_mismatch_step": first_mm,
                    "step0_logits_parity": _compare_logits(eager_logits_0, graph_logits_0),
                    "last_step_logits_parity": _compare_logits(eager_logits_last, graph_logits_last),
                    "gdn_state_parity": compare_gdn_snapshots(eager_gdn, graph_gdn),
                }
                if isinstance(cache_eager, HybridKiviStaticCache) and isinstance(
                    cache_graph, HybridKiviStaticCache
                ):
                    entry_a["kivi_boundaries_crossed"] = int(end_kivi_groups - start_kivi_groups)
                    entry_a["kivi_state_parity"] = _compare_kivi_caches(cache_eager, cache_graph)
                if kind == "sparse":
                    entry_a["selected_positions_step0"] = _compare_selected_slots(
                        eager_sel_0 or {}, graph_sel_0 or {}
                    )
                    entry_a["selected_positions_last"] = _compare_selected_slots(
                        eager_sel_last or {}, graph_sel_last or {}
                    )
                    entry_a["indexer_cache_update_parity"] = _compare_tensor_maps(
                        eager_idx, graph_idx
                    )
                if include_needle:
                    entry_a["passkey_found_eager"] = PASSKEY_VALUE in eager_text
                    entry_a["passkey_found_graph"] = PASSKEY_VALUE in graph_text

                audit_a["cases"][case_key][arm_name] = entry_a

                # --- Audit B: Quality Non-Inferiority vs Fair Triton Dense ---
                if arm_name == "dense_bf16_triton_splitk_graph":
                    dense_ref_logits_0 = graph_logits_0
                    dense_ref_text = graph_text
                    entry_b: dict[str, Any] = {
                        "role": "dense_reference",
                        "graph_text_preview": graph_text[:200],
                    }
                    if include_needle:
                        entry_b["passkey_found"] = PASSKEY_VALUE in graph_text
                    audit_b["cases"][case_key][arm_name] = entry_b
                else:
                    assert dense_ref_logits_0 is not None and graph_logits_0 is not None
                    entry_b = _compare_logits_quality_vs_dense(dense_ref_logits_0, graph_logits_0)
                    entry_b["graph_text_preview"] = graph_text[:200]
                    if include_needle:
                        entry_b["passkey_found"] = PASSKEY_VALUE in graph_text
                    audit_b["cases"][case_key][arm_name] = entry_b

                b_note = (
                    f" bounds={entry_a['kivi_boundaries_crossed']} kivi_exact={entry_a['kivi_state_parity']['bit_exact']}"
                    if "kivi_state_parity" in entry_a
                    else ""
                )
                pk_note = f" passkey={entry_a['passkey_found_graph']}" if include_needle else ""
                _log(
                    t0,
                    f"AuditA {case_key} {arm_name}: tok={matched}/{parity_gen_tokens} "
                    f"gdn_exact={entry_a['gdn_state_parity']['bit_exact']}{b_note}{pk_note}",
                )

                del runner, cache_eager, cache_graph, gdn_post_prefill, kivi_post_prefill, idx_backup
                gc.collect()
                torch.cuda.empty_cache()

    return audit_a, audit_b


def evaluate_kivi_quality_gate(
    report: Mapping[str, Any],
    *,
    min_boundaries_crossed: int = 2,
    max_idx_diff: float = 1e-4,
) -> dict[str, Any]:
    """Decoupled quality gate for KIVI K8V4/K4V4 + Full-Model CUDA Graph."""
    failed: list[str] = []

    all_captured = True
    kivi_vram_ok = True
    for arm_name, lmap in report.get("benchmarks", {}).items():
        for l_key, entry in lmap.items():
            ga = entry.get("graph_audit_summary", {})
            if not ga.get("all_captured", False) or ga.get("any_fallback_to_eager", True):
                all_captured = False
                failed.append(f"graph_capture_failed[{arm_name}, L={l_key}]")
            if arm_name == "hhsa_k8v4_g4_mode_e" and int(l_key) >= 4096:
                ratio = float(entry.get("memory_mib", {}).get("kv_compression_ratio", 0.0))
                if ratio < 1.8:
                    kivi_vram_ok = False
                    failed.append(f"k8v4_vram_ratio_low[L={l_key}]: {ratio}x < 1.8x")
            if arm_name == "hhsa_k4v4_g4_mode_e" and int(l_key) >= 4096:
                ratio = float(entry.get("memory_mib", {}).get("kv_compression_ratio", 0.0))
                if ratio < 2.2:
                    kivi_vram_ok = False
                    failed.append(f"k4v4_vram_ratio_low[L={l_key}]: {ratio}x < 2.2x")

    exact_tok_ok = True
    gdn_exact_ok = True
    kivi_state_ok = True
    bounds_ok = True
    passkey_ok = True
    idx_ok = True
    sel_ok = True

    for case_key, amap in report.get("audit_a_graph_vs_eager_parity", {}).get("cases", {}).items():
        for arm_name, entry in amap.items():
            if not entry.get("exact_token_match", False):
                exact_tok_ok = False
                failed.append(
                    f"token_mismatch[{case_key}, {arm_name}]: "
                    f"{entry.get('matched_tokens')}/{entry.get('total_tokens')} "
                    f"(first={entry.get('first_mismatch_step')})"
                )
            if not entry.get("gdn_state_parity", {}).get("bit_exact", False):
                gdn_exact_ok = False
                failed.append(f"gdn_not_bit_exact[{case_key}, {arm_name}]")
            if "kivi_state_parity" in entry:
                bc = int(entry.get("kivi_boundaries_crossed", 0))
                if bc < min_boundaries_crossed:
                    bounds_ok = False
                    failed.append(f"kivi_boundaries_too_few[{case_key}, {arm_name}]: {bc} < {min_boundaries_crossed}")
                if not entry["kivi_state_parity"].get("bit_exact", False):
                    kivi_state_ok = False
                    failed.append(
                        f"kivi_state_not_exact[{case_key}, {arm_name}]: "
                        f"max_diff={entry['kivi_state_parity'].get('max_abs_diff')}"
                    )
            if "indexer_cache_update_parity" in entry:
                idiff = float(entry["indexer_cache_update_parity"].get("max_abs_diff", float("inf")))
                if idiff > max_idx_diff:
                    idx_ok = False
                    failed.append(f"indexer_diff[{case_key}, {arm_name}]: {idiff}")
            if "selected_positions_step0" in entry:
                if not entry["selected_positions_step0"].get("exact_match", False) or not entry["selected_positions_last"].get("exact_match", False):
                    sel_ok = False
                    failed.append(f"selected_positions_mismatch[{case_key}, {arm_name}]")
            if "passkey_found_graph" in entry and not entry["passkey_found_graph"]:
                passkey_ok = False
                failed.append(f"needle_passkey_missed[{case_key}, {arm_name}]")

    checks = {
        "all_graphs_captured_no_fallback": all_captured,
        "all_kivi_boundaries_crossed": bounds_ok,
        "all_graph_vs_eager_exact_token_match": exact_tok_ok,
        "all_gdn_state_bit_exact": gdn_exact_ok,
        "all_kivi_state_parity_exact": kivi_state_ok,
        "all_indexer_and_selection_exact": idx_ok and sel_ok,
        "all_needle_passkey_graph_found": passkey_ok,
        "kivi_vram_compression_verified": kivi_vram_ok,
    }
    return {
        "passed": len(failed) == 0,
        "checks": checks,
        "failed_checks": failed,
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
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--parity-lengths", type=int, nargs="+", default=[4096])
    parser.add_argument("--parity-gen-tokens", type=int, default=140)
    parser.add_argument("--k8v4-splits", type=int, default=8)
    parser.add_argument("--k4v4-splits", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fail-on-gate", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.lengths = [2048, 4096]
        args.gen_tokens = 64
        args.repeats = 2
        args.parity_lengths = [4096]
        args.parity_gen_tokens = 140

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
    vocab_size = int(text_cfg.vocab_size)
    num_q_heads = int(text_cfg.num_attention_heads)
    head_dim = int(getattr(text_cfg, "head_dim", text_cfg.hidden_size // num_q_heads))
    full_attn_layers = [
        i for i, lt in enumerate(text_cfg.layer_types) if str(lt) == "full_attention"
    ]
    follower_to_leader_g4 = dict(DEFAULT_F2L)
    bank, _meta = IndexerBank.load_checkpoint(args.checkpoint, map_location=device)
    bank = bank.to(device=device, dtype=torch.bfloat16).eval()

    # One-time global model JIT warmup (excluded from TTFT & Decode)
    _log(t0, "Running one-time global model JIT warmup (L=512 prefill + 2 decode steps)...")
    t_jit0 = time.perf_counter()
    with torch.inference_mode():
        warm_prompt = _build_real_text_prompt(
            tokenizer, target_len=512, include_needle=False, device=device
        )
        warm_cache = StaticCache(config=model.config, max_cache_len=528)
        w_out = model(
            input_ids=warm_prompt,
            cache_position=torch.arange(512, device=device, dtype=torch.long),
            use_cache=True,
            logits_to_keep=1,
            **{host.cache_argument: warm_cache},
        )
        w_tok = w_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for s in range(2):
            w_out = model(
                input_ids=w_tok,
                cache_position=torch.tensor([512 + s], device=device, dtype=torch.long),
                use_cache=True,
                logits_to_keep=1,
                **{host.cache_argument: warm_cache},
            )
            w_tok = w_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        synchronize(device)
        del warm_cache, warm_prompt, w_out, w_tok
        gc.collect()
        torch.cuda.empty_cache()
    global_jit_ms = round((time.perf_counter() - t_jit0) * 1000.0, 3)
    _log(t0, f"Global model JIT warmup finished in {global_jit_ms:.1f} ms")

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "mode": "smoke" if args.smoke else "formal",
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "model": {
            "repo": host.repo,
            "revision": host.revision,
            "dtype": "bfloat16",
            "full_attention_layers": full_attn_layers,
        },
        "indexer_checkpoint": {
            "path": str(args.checkpoint),
            "sha256": _sha256_file(args.checkpoint) if args.checkpoint.exists() else None,
            "token_budget_K": 512,
            "candidate_budget_C": 2048,
            "block_size_r": int(bank.config.block_size),
        },
        "protocol": {
            "lengths": list(args.lengths),
            "gen_tokens": int(args.gen_tokens),
            "repeats": int(args.repeats),
            "warmup_steps": int(args.warmup_steps),
            "parity_lengths": list(args.parity_lengths),
            "parity_gen_tokens": int(args.parity_gen_tokens),
            "kivi_params": {"group_size": 64, "recent_window": 128, "sink_tokens": 4},
        },
        "global_model_jit_compile_ms": global_jit_ms,
        "benchmarks": {},
    }

    max_len_all = max(args.lengths) + args.gen_tokens + args.warmup_steps + 16
    arm_configs = [
        ("dense_bf16_triton_splitk_graph", "dense", "bf16_static"),
        ("hhsa_bf16_g4_mode_e", "sparse", "bf16_static"),
        ("hhsa_k8v4_g4_mode_e", "sparse", "kivi_k8v4"),
        ("hhsa_k4v4_g4_mode_e", "sparse", "kivi_k4v4"),
    ]

    prompts_by_len = {
        l: _build_real_text_prompt(tokenizer, target_len=l, include_needle=False, device=device)
        for l in args.lengths
    }

    adapter = Qwen35Adapter()
    adapter.install(model)
    try:
        for idx, (arm_name, kind, cache_mode) in enumerate(arm_configs, start=1):
            _log(t0, f"=== Arm {idx}/{len(arm_configs)}: {arm_name} ({cache_mode}) ===")
            if kind == "dense":
                backend: Any = StaticDenseTritonGraphBackend(
                    num_q_heads=num_q_heads,
                    head_dim=head_dim,
                    device=device,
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
                    max_cache_len=max_len_all,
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
            report["benchmarks"][arm_name] = {}
            for seq_len in args.lengths:
                res = run_arm_length_benchmark(
                    model=model,
                    arm_name=arm_name,
                    cache_mode=cache_mode,
                    backend=backend,
                    cache_argument=host.cache_argument,
                    prompt=prompts_by_len[seq_len],
                    seq_len=seq_len,
                    gen_tokens=args.gen_tokens,
                    repeats=args.repeats,
                    warmup_steps=args.warmup_steps,
                    device=device,
                )
                report["benchmarks"][arm_name][str(seq_len)] = res
                _log(
                    t0,
                    f"{arm_name} L={seq_len}: med={res['decode_wall_ms_per_tok']['median']:.4f}ms/tok "
                    f"std={res['decode_wall_ms_per_tok']['std']:.4f} "
                    f"TTFT={res['ttft_ms']['median']:.1f}ms "
                    f"KV={res['memory_mib']['kv_cache_live_mib']:.1f}MiB "
                    f"({res['memory_mib']['kv_compression_ratio']:.2f}x) "
                    f"PeakAlloc={res['memory_mib']['peak_allocated_mib']:.1f}MiB",
                )

        _log(t0, "=== Audit A (Graph vs Eager Parity) & Audit B (Dense vs HHSA Quality) ===")
        audit_a, audit_b = run_audits_a_and_b(
            model=model,
            adapter=adapter,
            tokenizer=tokenizer,
            bank=bank,
            cache_argument=host.cache_argument,
            vocab_size=vocab_size,
            num_q_heads=num_q_heads,
            head_dim=head_dim,
            full_attn_layers=full_attn_layers,
            follower_to_leader_g4=follower_to_leader_g4,
            parity_lengths=list(args.parity_lengths),
            parity_gen_tokens=int(args.parity_gen_tokens),
            k8v4_splits=int(args.k8v4_splits),
            k4v4_splits=int(args.k4v4_splits),
            device=device,
            t0=t0,
        )
        report["audit_a_graph_vs_eager_parity"] = audit_a
        report["audit_b_dense_vs_hhsa_quality"] = audit_b
    finally:
        adapter.uninstall(model)

    # Compute per-repeat speed ratios vs dense_bf16_triton_splitk_graph and empirical crossover lengths
    dense_bench = report["benchmarks"].get("dense_bf16_triton_splitk_graph", {})
    comparison_vs_dense: dict[str, Any] = {"kivi_splitk_config": {"k8v4": int(args.k8v4_splits), "k4v4": int(args.k4v4_splits)}, "arms": {}}
    for arm_name, _, _ in arm_configs:
        if arm_name == "dense_bf16_triton_splitk_graph":
            continue
        arm_comp: dict[str, Any] = {"by_length": {}, "empirical_crossover_len": None}
        for seq_len in args.lengths:
            lkey = str(seq_len)
            d_vals = dense_bench.get(lkey, {}).get("decode_wall_ms_per_tok", {}).get("values", [])
            a_vals = report["benchmarks"].get(arm_name, {}).get(lkey, {}).get("decode_wall_ms_per_tok", {}).get("values", [])
            if d_vals and a_vals and len(d_vals) == len(a_vals):
                ratios = [round(d / max(1e-9, a), 5) for d, a in zip(d_vals, a_vals)]
                med_ratio = round(statistics.median(ratios), 5)
                std_ratio = round(statistics.stdev(ratios), 5) if len(ratios) > 1 else 0.0
                pct_gain = round((med_ratio - 1.0) * 100.0, 2)
                arm_comp["by_length"][lkey] = {
                    "per_repeat_speed_ratios": ratios,
                    "median_speed_ratio": med_ratio,
                    "std_speed_ratio": std_ratio,
                    "speedup_pct": pct_gain,
                    "faster_than_dense": med_ratio > 1.0,
                }
                if arm_comp["empirical_crossover_len"] is None and med_ratio > 1.0:
                    arm_comp["empirical_crossover_len"] = seq_len
        comparison_vs_dense["arms"][arm_name] = arm_comp
    report["comparison_vs_dense"] = comparison_vs_dense

    report["process_status"] = "ok"
    report["quality_gate"] = evaluate_kivi_quality_gate(report)

    out_path = args.out_dir / "s1_kivi_graph_bench.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    gate_str = "PASS" if report["quality_gate"]["passed"] else "FAIL"
    _log(
        t0,
        f"Wrote {out_path} ({out_path.stat().st_size} bytes) | "
        f"process_status=ok | QUALITY_GATE={gate_str} "
        f"(failed={len(report['quality_gate']['failed_checks'])})",
    )
    if args.fail_on_gate and not report["quality_gate"]["passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
