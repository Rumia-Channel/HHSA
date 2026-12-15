"""Consolidated GPU Verification Script for Phase 8C Triton/CUDA Stack (Steps 1-5).

Features:
  - Incremental persistence after EVERY Step (`step{1..5}.json` + `summary.json` flushed to disk).
  - Step 1: CUDA Graph capture & replay of `SuperBlockStaticGraphRuntime` (2-stage vs dynamic
    Full-Scan fallback without recapture) + Triton vs PyTorch parity.
  - Step 2: Real compiled PTX/SASS inspection for INT8 Tensor Core MMA (`mma.sync` / `.s8` / `IMMA`),
    Triton vs INT32 reference Top-K parity, and BF16 Indexer speed baseline at 128K.
  - Step 3: D=512 Sparse Decode + KIVI + Gemma 4 Shared-Projection KV + official Proportional RoPE
    (`partial_rotary_factor=0.25`) full matrix: MQA (`H_kv=1`) vs GQA (`H_kv=2`), INT8 vs INT4,
    `K=2048` vs `K=4096`.
  - Step 4: Triton CSR 2D Block-Sparse Prefill (with Gemma 4 bidirectional image span) vs Dense SDPA
    baseline (latency, peak VRAM, speedup, and full-tile parity).
  - Step 5: Cleanly separated into:
      * `--mode smoke` (default): Lightweight Teacher mode smoke (`L=2048` fidelity + `L=16384`
        streaming VRAM sanity check).
      * `--mode formal_teacher_256k`: Deferred formal 64K-256K Teacher comparison (NOT run in smoke).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from hhsa.core.int8_indexer import quantize_symmetric_int8
from hhsa.core.layer_adaptive_budget import make_deep_weighted_adaptive_policy
from hhsa.core.superblock_search import SuperBlockConfig
from hhsa.kernels.triton_block_sparse_prefill_2d import (
    TritonPrefill2DConfig,
    build_block_sparse_schedule_2d,
    triton_block_sparse_prefill_2d,
)
from hhsa.kernels.triton_d512_kivi_shared_kv import (
    KiviSharedKVConfig,
    KiviSharedProjectionKVCache,
    allocate_kivi_splitk_workspace,
    build_proportional_rope_cos_sin,
    d512_kivi_shared_kv_sparse_decode,
)
from hhsa.kernels.triton_fused_selection import _deterministic_topk_with_tiebreak
from hhsa.kernels.triton_int8_indexer_selection import (
    StaticPrePaddedInt8KeyCache,
    TC_BLOCK_K,
    TC_BLOCK_M,
    TC_BLOCK_N,
    _triton_int8_tc_indexer_score_kernel,
    _triton_int8_tc_score_and_pack_kernel,
    audit_int8_indexer_parity,
    fused_int8_tc_indexer_select,
)
from hhsa.kernels.triton_superblock_graph import SuperBlockStaticGraphRuntime
from hhsa.training.teacher_mode_comparison import (
    TeacherModeConfig,
    compute_streaming_teacher_block_mass,
    run_teacher_mode_comparison,
)


def _cuda_time_ms(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _persist_step(out_dir: Path, step_name: str, data: dict[str, Any], summary: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary[step_name] = data
    (out_dir / f"{step_name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    (out_dir / "p8c_triton_gpu_verify_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[PERSISTED] {step_name}: {json.dumps(data)}", flush=True)


def verify_step1_cuda_graph_superblock(device: torch.device) -> dict[str, Any]:
    policy = make_deep_weighted_adaptive_policy()
    leader_for_layer = {i: (i // 4) * 4 + 3 for i in range(32)}
    leaders = sorted(set(leader_for_layer.values()))
    max_blocks, d_idx = 32768, 128  # 128K tokens @ block_size=4
    sb_cfg = SuperBlockConfig(
        super_block_size=32, min_blocks_for_twostage=2048, confidence_margin_threshold=0.02
    )
    rt = SuperBlockStaticGraphRuntime(
        policy=policy,
        total_layers=32,
        leader_layers=leaders,
        leader_for_layer=leader_for_layer,
        max_blocks=max_blocks,
        d_idx=d_idx,
        sb_config=sb_cfg,
        device=device,
        dtype=torch.bfloat16,
    )
    resolved = rt.resolve_budgets(seq_len=131072)
    q_idx = F.normalize(torch.randn((4, d_idx), device=device, dtype=torch.bfloat16), dim=-1)
    w_idx = torch.ones((4,), device=device, dtype=torch.float32)
    k_buf = torch.randn((max_blocks, d_idx), device=device, dtype=torch.bfloat16) * 0.05
    # Plant signal in 4 super-blocks so coarse confidence comfortably exceeds threshold
    for sb in (10, 120, 400, 800):
        k_buf[sb * 32 : (sb + 1) * 32] = q_idx[0] * 6.0
    q_pos_buf = torch.tensor([131072 - 4], dtype=torch.int64, device=device)
    rt.prefill_superblocks(7, k_buf, n_blocks=32767)

    # Parity check Triton vs PyTorch ref before graph capture (exact mode)
    out_tri = rt.select_for_leader(
        leader_layer=7, resolved=resolved, q_idx=q_idx, w_idx=w_idx, k_blk_buf=k_buf, q_pos_buf=q_pos_buf,
        selection_mode="exact", use_triton=True,
    )
    out_ref = rt.select_for_leader(
        leader_layer=7, resolved=resolved, q_idx=q_idx, w_idx=w_idx, k_blk_buf=k_buf, q_pos_buf=q_pos_buf,
        selection_mode="exact", use_triton=False,
    )
    topk_overlap = len(
        set(out_tri.sel_block_slots.flatten().tolist()) & set(out_ref.sel_block_slots.flatten().tolist())
    ) / max(1, out_tri.sel_block_slots.numel())

    # Compare Exact vs Approx Hierarchical common selection inside CUDA Graph (without recapture)
    mode_results: dict[str, Any] = {}
    for sel_mode in ("exact", "approx_hierarchical"):
        # Restore sparse signal before capturing
        k_buf.normal_(0.0, 0.05)
        for sb in (10, 120, 400, 800):
            k_buf[sb * 32 : (sb + 1) * 32] = q_idx[0] * 6.0
        rt.prefill_superblocks(7, k_buf, n_blocks=32767)

        for _ in range(3):
            _ = rt.select_for_leader(
                leader_layer=7, resolved=resolved, q_idx=q_idx, w_idx=w_idx,
                k_blk_buf=k_buf, q_pos_buf=q_pos_buf, selection_mode=sel_mode,
            )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_graph = rt.select_for_leader(
                leader_layer=7, resolved=resolved, q_idx=q_idx, w_idx=w_idx,
                k_blk_buf=k_buf, q_pos_buf=q_pos_buf, selection_mode=sel_mode,
            )

        ms_twostage = _cuda_time_ms(g.replay)
        flag_ts = int(out_graph.fallback_flag.item())
        conf_ts = float(out_graph.coarse_confidence.item())
        sel_ts_set = set(out_graph.sel_block_slots.flatten().tolist())

        # Mutate keys in-place to flat noise WITHOUT recapturing graph -> dynamic fallback (flag == 1)
        k_buf.fill_(0.25)
        rt.prefill_superblocks(7, k_buf, n_blocks=32767)
        ms_fallback = _cuda_time_ms(g.replay)
        flag_fb = int(out_graph.fallback_flag.item())
        conf_fb = float(out_graph.coarse_confidence.item())

        mode_results[sel_mode] = {
            "flag_twostage": flag_ts,
            "conf_twostage": round(conf_ts, 4),
            "flag_fallback": flag_fb,
            "conf_fallback": round(conf_fb, 4),
            "replay_twostage_ms": round(ms_twostage, 4),
            "replay_fallback_ms": round(ms_fallback, 4),
            "twostage_speedup_vs_fallback": round(ms_fallback / max(1e-6, ms_twostage), 3),
            "_sel_ts_set": sel_ts_set,
        }

    approx_vs_exact_overlap = len(
        mode_results["approx_hierarchical"]["_sel_ts_set"] & mode_results["exact"]["_sel_ts_set"]
    ) / max(1, len(mode_results["exact"]["_sel_ts_set"]))
    for m in mode_results.values():
        m.pop("_sel_ts_set", None)

    return {
        "cuda_graph_captured": True,
        "triton_vs_ref_topk_overlap": round(topk_overlap, 4),
        "approx_vs_exact_topk_overlap": round(approx_vs_exact_overlap, 4),
        "modes": mode_results,
    }


def verify_step2_int8_tc_indexer(device: torch.device) -> dict[str, Any]:
    h_idx, d_idx, max_blocks = 4, 128, 32768
    q_idx = torch.randn((h_idx, d_idx), device=device, dtype=torch.float32)
    w_idx = torch.ones((h_idx,), device=device, dtype=torch.float32)
    k_f32 = torch.randn((max_blocks, d_idx), device=device, dtype=torch.float32)
    k_bf16 = k_f32.to(torch.bfloat16)
    q_bf16 = q_idx.to(torch.bfloat16)
    k_i8, k_scale = quantize_symmetric_int8(k_f32)
    k_scale = k_scale.squeeze(-1)
    q_pos_buf = torch.tensor([131072 - 4], dtype=torch.int64, device=device)

    # Static pre-padded INT8 key cache (eliminates runtime K/Q padding)
    cache = StaticPrePaddedInt8KeyCache(
        max_blocks=max_blocks,
        h_idx=h_idx,
        d_idx=d_idx,
        token_budget=2048,
        tile_size=128,
        tile_m_local=16,
        device=device,
    )
    cache.prefill_from_quantized(k_i8, k_scale)
    q_pad, s_pad, w_pad = cache.stage_query_inplace(q_idx, w_idx)

    # 1) Compile fused score+pack kernel & inspect PTX for real INT8 Tensor Core MMA instructions
    grid = ((max_blocks + TC_BLOCK_N - 1) // TC_BLOCK_N,)
    compiled = _triton_int8_tc_score_and_pack_kernel[grid](
        q_pad,
        s_pad,
        w_pad,
        cache.k_i8_pad,
        cache.k_scale,
        q_pos_buf,
        cache.workspace.packed_buf,
        stride_qm=q_pad.stride(0),
        stride_kb=cache.k_i8_pad.stride(0),
        BLOCK_SIZE=4,
        MAX_BLOCKS=max_blocks,
        MANDATORY_SINK_BLOCKS=4,
        D_PAD=cache.d_pad,
        BLOCK_M=TC_BLOCK_M,
        BLOCK_N=TC_BLOCK_N,
        BLOCK_K=TC_BLOCK_K,
    )
    ptx_text = str(getattr(compiled, "asm", {}).get("ptx", ""))
    mma_int8_lines = [
        ln.strip()
        for ln in ptx_text.splitlines()
        if ("mma.sync" in ln and (".s8" in ln or ".u8" in ln)) or "dp4a" in ln
    ]
    all_mma_lines = [ln.strip() for ln in ptx_text.splitlines() if "mma.sync" in ln]

    # 2) Forensic stage-by-stage audit (raw INT32, dequant, mask, sink, tie-break — zero assumption)
    forensic_audit = audit_int8_indexer_parity(
        q_idx, w_idx, k_i8, k_scale, q_pos_buf,
        k_blocks=512, c_blocks=2048, token_budget=2048, block_size=4, mandatory_sink_blocks=4,
    )

    # 3) Exact vs Approx Hierarchical Recall comparison
    out_exact, spec = fused_int8_tc_indexer_select(
        q_idx, w_idx, None, None, q_pos_buf,
        k_blocks=512, c_blocks=2048, token_budget=2048,
        selection_mode="exact", pre_padded_cache=cache, use_triton=True,
    )
    out_approx, _ = fused_int8_tc_indexer_select(
        q_idx, w_idx, None, None, q_pos_buf,
        k_blocks=512, c_blocks=2048, token_budget=2048,
        selection_mode="approx_hierarchical", tile_size=128, tile_m_local=16,
        pre_padded_cache=cache, use_triton=True,
    )
    approx_topk_recall = len(
        set(out_approx.sel_block_slots.flatten().tolist()) & set(out_exact.sel_block_slots.flatten().tolist())
    ) / 512.0
    approx_topc_recall = len(
        set(out_approx.pool_block_slots.flatten().tolist()) & set(out_exact.pool_block_slots.flatten().tolist())
    ) / 2048.0

    # 3b) Approx local Top-M clustered hot-block drop test (32 hot blocks inside tile 1 vs tile_m_local=16)
    k_clust = k_f32.clone()
    hot_cluster = list(range(128, 160))  # 32 blocks all inside tile 1 [128..255]
    hot_vec = q_idx.mean(dim=0) * 12.0
    for b_id in hot_cluster:
        k_clust[b_id] = hot_vec
    cache_clust = StaticPrePaddedInt8KeyCache(
        max_blocks=max_blocks, h_idx=h_idx, d_idx=d_idx, token_budget=2048,
        tile_size=128, tile_m_local=16, device=device,
    )
    cache_clust.prefill_from_float(k_clust)
    out_clust_ex, _ = fused_int8_tc_indexer_select(
        q_idx, w_idx, None, None, q_pos_buf,
        k_blocks=512, c_blocks=2048, token_budget=2048,
        selection_mode="exact", pre_padded_cache=cache_clust, use_triton=True,
    )
    out_clust_ap, _ = fused_int8_tc_indexer_select(
        q_idx, w_idx, None, None, q_pos_buf,
        k_blocks=512, c_blocks=2048, token_budget=2048,
        selection_mode="approx_hierarchical", tile_size=128, tile_m_local=16,
        pre_padded_cache=cache_clust, use_triton=True,
    )
    hot_set = set(hot_cluster)
    clustered_hits_exact = len(hot_set & set(out_clust_ex.sel_block_slots.flatten().tolist()))
    clustered_hits_approx = len(hot_set & set(out_clust_ap.sel_block_slots.flatten().tolist()))

    # 3c) Under-C boundary test (valid_blocks=128 < k_blocks=256 < c_blocks=512)
    q_pos_small = torch.tensor([128 * 4], dtype=torch.int64, device=device)
    out_uc_ex, _ = fused_int8_tc_indexer_select(
        q_idx, w_idx, None, None, q_pos_small,
        k_blocks=256, c_blocks=512, token_budget=1024,
        selection_mode="exact", pre_padded_cache=cache, use_triton=True,
    )
    out_uc_ap, _ = fused_int8_tc_indexer_select(
        q_idx, w_idx, None, None, q_pos_small,
        k_blocks=256, c_blocks=512, token_budget=1024,
        selection_mode="approx_hierarchical", tile_size=128, tile_m_local=16,
        pre_padded_cache=cache, use_triton=True,
    )
    uc_pool_valid = int((out_uc_ap.pool_block_slots >= 0).sum().item())
    uc_pool_pad = int((out_uc_ap.pool_block_slots < 0).sum().item())
    uc_sel_valid = int((out_uc_ap.sel_block_slots >= 0).sum().item())
    uc_exact_match = bool(
        torch.equal(out_uc_ex.sel_block_slots, out_uc_ap.sel_block_slots)
        and torch.equal(out_uc_ex.pool_block_slots, out_uc_ap.pool_block_slots)
    )

    # 4) Latency comparison at 128K: INT8 Score-only, Fused Exact, Fused Approx vs BF16
    out_scores = torch.empty((max_blocks,), dtype=torch.float32, device=device)
    ms_int8_score = _cuda_time_ms(
        lambda: _triton_int8_tc_indexer_score_kernel[grid](
            q_pad, s_pad, w_pad, cache.k_i8_pad, cache.k_scale, q_pos_buf, out_scores,
            stride_qm=q_pad.stride(0), stride_kb=cache.k_i8_pad.stride(0),
            BLOCK_SIZE=4, MAX_BLOCKS=max_blocks, D_PAD=cache.d_pad,
            BLOCK_M=TC_BLOCK_M, BLOCK_N=TC_BLOCK_N, BLOCK_K=TC_BLOCK_K,
        )
    )
    ms_int8_exact = _cuda_time_ms(
        lambda: fused_int8_tc_indexer_select(
            q_idx, w_idx, None, None, q_pos_buf,
            k_blocks=512, c_blocks=2048, token_budget=2048,
            selection_mode="exact", pre_padded_cache=cache, use_triton=True,
        )
    )
    ms_int8_approx = _cuda_time_ms(
        lambda: fused_int8_tc_indexer_select(
            q_idx, w_idx, None, None, q_pos_buf,
            k_blocks=512, c_blocks=2048, token_budget=2048,
            selection_mode="approx_hierarchical", tile_size=128, tile_m_local=16,
            pre_padded_cache=cache, use_triton=True,
        )
    )

    all_ids = torch.arange(max_blocks, device=device, dtype=torch.int32)

    def _bf16_score_only():
        dots = torch.matmul(q_bf16, k_bf16.t()).to(torch.float32)
        return (torch.relu(dots) * w_idx[:, None]).sum(dim=0)

    def _bf16_full_select():
        sc = _bf16_score_only()
        ps, pi = _deterministic_topk_with_tiebreak(sc, all_ids, 2048)
        return _deterministic_topk_with_tiebreak(ps, pi, 512)

    ms_bf16_score = _cuda_time_ms(_bf16_score_only)
    ms_bf16_select = _cuda_time_ms(_bf16_full_select)

    return {
        "tc_spec": spec.reason,
        "ptx_int8_mma_instruction_count": len(mma_int8_lines),
        "ptx_all_mma_count": len(all_mma_lines),
        "ptx_int8_mma_sample": mma_int8_lines[:4],
        "forensic_parity_audit": forensic_audit,
        "approx_hierarchical_vs_exact": {
            "tile_size": 128,
            "tile_m_local": 16,
            "topk_recall": round(approx_topk_recall, 6),
            "topc_recall": round(approx_topc_recall, 6),
            "clustered_32_hot_hits_exact": clustered_hits_exact,
            "clustered_32_hot_hits_approx": clustered_hits_approx,
            "clustered_dropped_by_local_topm": clustered_hits_exact - clustered_hits_approx,
            "under_c_boundary": {
                "valid_causal_blocks": 128,
                "requested_k_blocks": 256,
                "requested_c_blocks": 512,
                "returned_valid_pool_blocks": uc_pool_valid,
                "returned_pad_pool_slots": uc_pool_pad,
                "returned_valid_sel_blocks": uc_sel_valid,
                "approx_matches_exact": uc_exact_match,
            },
        },
        "latency_128k_ms": {
            "int8_tc_score_only": round(ms_int8_score, 4),
            "bf16_score_only": round(ms_bf16_score, 4),
            "score_speedup_int8_vs_bf16": round(ms_bf16_score / max(1e-6, ms_int8_score), 3),
            "int8_tc_fused_exact_select": round(ms_int8_exact, 4),
            "int8_tc_fused_approx_hierarchical_select": round(ms_int8_approx, 4),
            "bf16_select": round(ms_bf16_select, 4),
            "exact_speedup_vs_bf16": round(ms_bf16_select / max(1e-6, ms_int8_exact), 3),
            "approx_speedup_vs_bf16": round(ms_bf16_select / max(1e-6, ms_int8_approx), 3),
        },
        "static_cache_and_workspace_bytes": cache.bytes(),
    }


def verify_step3_d512_kivi_shared_kv_matrix(device: torch.device) -> dict[str, Any]:
    """Compare MQA/GQA x INT8/INT4 x K2048/K4096 across Single-CTA vs Split-K (16 & 32 splits)."""
    cos_t, sin_t = build_proportional_rope_cos_sin(
        8192, head_dim=512, partial_rotary_factor=0.25, device=device
    )
    k_norm_w = torch.ones((512,), device=device, dtype=torch.float32)
    q = torch.randn((1, 8, 1, 512), device=device, dtype=torch.float32)
    ws_16 = allocate_kivi_splitk_workspace(8, 512, 16, device)
    ws_32 = allocate_kivi_splitk_workspace(8, 512, 32, device)
    out_buf = torch.empty_like(q)

    rows: list[dict[str, Any]] = []
    for h_kv in (1, 2):
        p = torch.randn((1, h_kv, 4096, 512), device=device, dtype=torch.bfloat16) * 0.5
        for bits in (8, 4):
            cfg = KiviSharedKVConfig(head_dim=512, partial_rotary_factor=0.25, h_kv=h_kv, bits=bits)
            cache = KiviSharedProjectionKVCache(
                batch_size=1, max_seq_len=8192, config=cfg, device=device, dtype=torch.bfloat16
            )
            cache.prefill_from_shared_proj(p)
            mem = cache.memory_bytes()
            for k_sel in (2048, 4096):
                slot_ids = torch.arange(0, k_sel, device=device, dtype=torch.int32)
                out_ref = d512_kivi_shared_kv_sparse_decode(
                    q, cache, slot_ids, k_norm_w, cos_t, sin_t, num_splits=1, use_triton=False
                )
                out_s1 = d512_kivi_shared_kv_sparse_decode(
                    q, cache, slot_ids, k_norm_w, cos_t, sin_t, num_splits=1, use_triton=True
                )
                out_s16 = d512_kivi_shared_kv_sparse_decode(
                    q, cache, slot_ids, k_norm_w, cos_t, sin_t,
                    num_splits=16, splitk_workspace=ws_16, out=out_buf, use_triton=True,
                ).clone()
                out_s32 = d512_kivi_shared_kv_sparse_decode(
                    q, cache, slot_ids, k_norm_w, cos_t, sin_t,
                    num_splits=32, splitk_workspace=ws_32, out=out_buf, use_triton=True,
                ).clone()

                diff_s1 = float((out_s1 - out_ref).abs().max().item())
                diff_s16 = float((out_s16 - out_ref).abs().max().item())
                diff_s32 = float((out_s32 - out_ref).abs().max().item())
                rel_s16 = float((out_s16 - out_ref).norm() / out_ref.norm().clamp_min(1e-8))
                rel_s32 = float((out_s32 - out_ref).norm() / out_ref.norm().clamp_min(1e-8))

                ms_s1 = _cuda_time_ms(
                    lambda: d512_kivi_shared_kv_sparse_decode(
                        q, cache, slot_ids, k_norm_w, cos_t, sin_t, num_splits=1, out=out_buf, use_triton=True
                    )
                )
                ms_s16 = _cuda_time_ms(
                    lambda: d512_kivi_shared_kv_sparse_decode(
                        q, cache, slot_ids, k_norm_w, cos_t, sin_t,
                        num_splits=16, splitk_workspace=ws_16, out=out_buf, use_triton=True,
                    )
                )
                ms_s32 = _cuda_time_ms(
                    lambda: d512_kivi_shared_kv_sparse_decode(
                        q, cache, slot_ids, k_norm_w, cos_t, sin_t,
                        num_splits=32, splitk_workspace=ws_32, out=out_buf, use_triton=True,
                    )
                )
                best_split_ms = min(ms_s16, ms_s32)
                rows.append(
                    {
                        "mode": "MQA" if h_kv == 1 else "GQA",
                        "h_kv": h_kv,
                        "bits": bits,
                        "k_sel": k_sel,
                        "single_cta_ms": round(ms_s1, 4),
                        "splitk_16_ms": round(ms_s16, 4),
                        "splitk_32_ms": round(ms_s32, 4),
                        "splitk_best_speedup": round(ms_s1 / max(1e-6, best_split_ms), 3),
                        "single_vs_ref_max_diff": round(diff_s1, 6),
                        "splitk_16_vs_ref_max_diff": round(diff_s16, 6),
                        "splitk_32_vs_ref_max_diff": round(diff_s32, 6),
                        "splitk_16_vs_ref_rel_l2": round(rel_s16, 6),
                        "splitk_32_vs_ref_rel_l2": round(rel_s32, 6),
                        "compression_ratio_vs_std_bf16": mem["compression_ratio_vs_std_bf16"],
                    }
                )
    return {
        "partial_rotary_factor": 0.25,
        "workspace_bytes_split16": ws_16.bytes(),
        "workspace_bytes_split32": ws_32.bytes(),
        "matrix": rows,
    }


def verify_step4_triton_prefill_2d_vs_dense(
    device: torch.device,
    *,
    dot_precision: str = "ieee",
    head_dim: int = 64,
    q_heads: int = 8,
    kv_heads: int = 2,
    d_chunk: int = 0,
    q_block: int = 32,
    kv_block: int = 32,
    lengths: Sequence[int] = (8192, 16384),
) -> dict[str, Any]:
    """Compare CSR 2D Block-Sparse Prefill vs Dense SDPA across L=8192 & L=16384."""
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be divisible by kv_heads={kv_heads}")
    n_rep = q_heads // kv_heads
    results: list[dict[str, Any]] = []
    # Full-tile parity check at L=1024 with Gemma 4 bidirectional span
    q1 = torch.randn((1, q_heads, 1024, head_dim), device=device, dtype=torch.float32)
    k1 = torch.randn((1, kv_heads, 1024, head_dim), device=device, dtype=torch.float32)
    v1 = torch.randn((1, kv_heads, 1024, head_dim), device=device, dtype=torch.float32)
    cfg1 = TritonPrefill2DConfig(
        q_block_size=int(q_block),
        kv_block_size=int(kv_block),
        hybrid_dense_threshold=512,
        dot_precision=dot_precision,
        d_chunk_size=(int(d_chunk) if int(d_chunk) > 0 else None),
    )
    n1_q = 1024 // int(q_block)
    n1_kv = 1024 // int(kv_block)
    full_sched = build_block_sparse_schedule_2d(
        torch.ones((n1_q, n1_kv), dtype=torch.bool, device=device), seq_len=1024, bidirectional_spans=[(100, 260)]
    )
    out_tri_full, _ = triton_block_sparse_prefill_2d(q1, k1, v1, full_sched, config=cfg1, use_triton=True)
    pos1 = torch.arange(1024, device=device)
    sp1 = full_sched.token_span_ids
    allow1 = (pos1.unsqueeze(0) <= pos1.unsqueeze(1)) | ((sp1.unsqueeze(1) > 0) & (sp1.unsqueeze(1) == sp1.unsqueeze(0)))
    out_sdpa_full = F.scaled_dot_product_attention(
        q1, k1.repeat_interleave(n_rep, dim=1), v1.repeat_interleave(n_rep, dim=1), attn_mask=allow1
    )
    parity_max_diff = float((out_tri_full - out_sdpa_full).abs().max().item())

    for seq_len in lengths:
        cfg = TritonPrefill2DConfig(
            q_block_size=int(q_block),
            kv_block_size=int(kv_block),
            hybrid_dense_threshold=4096,
            dot_precision=dot_precision,
            d_chunk_size=(int(d_chunk) if int(d_chunk) > 0 else None),
        )
        q = torch.randn((1, q_heads, seq_len, head_dim), device=device, dtype=torch.bfloat16)
        k = torch.randn((1, kv_heads, seq_len, head_dim), device=device, dtype=torch.bfloat16)
        v = torch.randn((1, kv_heads, seq_len, head_dim), device=device, dtype=torch.bfloat16)
        n_qt = seq_len // int(q_block)
        n_kvt = seq_len // int(kv_block)
        local_kv_tiles = max(1, (8 * 32) // int(kv_block))
        sparse_mask = torch.zeros((n_qt, n_kvt), dtype=torch.bool, device=device)
        for qi in range(n_qt):
            sparse_mask[qi, 0] = True
            sparse_mask[qi, max(0, qi - local_kv_tiles + 1) : qi + 1] = True
        sched = build_block_sparse_schedule_2d(sparse_mask, seq_len=seq_len, bidirectional_spans=[(100, 356)])

        torch.cuda.reset_peak_memory_stats(device)
        out_sp, stats = triton_block_sparse_prefill_2d(q, k, v, sched, config=cfg, use_triton=True)
        ms_sp = _cuda_time_ms(lambda: triton_block_sparse_prefill_2d(q, k, v, sched, config=cfg, use_triton=True), warmup=3, iters=10)
        peak_sp_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

        k_exp = k.repeat_interleave(n_rep, dim=1)
        v_exp = v.repeat_interleave(n_rep, dim=1)
        torch.cuda.reset_peak_memory_stats(device)
        ms_dense = _cuda_time_ms(
            lambda: F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True), warmup=3, iters=10
        )
        peak_dense_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

        results.append(
            {
                "seq_len": seq_len,
                "tile_sparsity_pct": stats["tile_sparsity_pct"],
                "sparse_triton_ms": round(ms_sp, 4),
                "dense_sdpa_ms": round(ms_dense, 4),
                "speedup_vs_dense": round(ms_dense / max(1e-6, ms_sp), 3),
                "sparse_peak_vram_mib": round(peak_sp_mib, 2),
                "dense_peak_vram_mib": round(peak_dense_mib, 2),
                "output_finite": bool(torch.isfinite(out_sp).all().item()),
            }
        )
    return {
        "dot_precision": dot_precision,
        "d_chunk_size": int(d_chunk) if int(d_chunk) > 0 else None,
        "heads": {"q_heads": int(q_heads), "kv_heads": int(kv_heads), "head_dim": int(head_dim)},
        "tile_shape": {"q_block": int(q_block), "kv_block": int(kv_block)},
        "lengths": [int(x) for x in lengths],
        "full_tile_gemma4_mask_parity_max_diff": round(parity_max_diff, 6),
        "benchmarks": results,
    }


def verify_step5_teacher_modes_smoke(device: torch.device) -> dict[str, Any]:
    """Lightweight Teacher smoke test (L=2048 fidelity + L=16384 streaming VRAM sanity)."""
    q = torch.randn((8, 2048, 64), device=device, dtype=torch.float32)
    k = torch.randn((2, 2048, 64), device=device, dtype=torch.float32)
    logits = torch.randn((2048, 512), device=device, dtype=torch.float32)
    cand = torch.randint(0, 512, (2048, 32), device=device, dtype=torch.int64)
    fidelity = run_teacher_mode_comparison(q, k, logits, cand, config=TeacherModeConfig(stream_kv_chunk=128))

    # Lightweight 16K streaming sanity check (formal 64K-256K deferred)
    q16 = torch.randn((8, 16384, 64), device=device, dtype=torch.bfloat16)
    k16 = torch.randn((2, 16384, 64), device=device, dtype=torch.bfloat16)
    q_idx = torch.linspace(512, 16383, steps=32, device=device, dtype=torch.int64)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    _ = compute_streaming_teacher_block_mass(q16, k16, query_indices=q_idx, block_size=4, kv_chunk_tokens=2048)
    torch.cuda.synchronize()
    ms_16k = (time.perf_counter() - t0) * 1000.0
    peak_16k_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    return {
        "mode": "smoke",
        "fidelity_2k": fidelity,
        "streaming_16k_q32_ms": round(ms_16k, 2),
        "streaming_16k_peak_vram_mib": round(peak_16k_mib, 2),
        "formal_64k_256k_status": "deferred_by_user_policy",
    }


def verify_step5_teacher_modes_formal_256k(device: torch.device) -> dict[str, Any]:
    """Deferred formal 64K-256K Teacher benchmark (only run when --mode formal_teacher_256k)."""
    rows: list[dict[str, Any]] = []
    for seq_len in (65536, 131072, 262144):
        q = torch.randn((8, seq_len, 64), device=device, dtype=torch.bfloat16)
        k = torch.randn((2, seq_len, 64), device=device, dtype=torch.bfloat16)
        q_idx = torch.linspace(1024, seq_len - 1, steps=64, device=device, dtype=torch.int64)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        _ = compute_streaming_teacher_block_mass(q, k, query_indices=q_idx, block_size=4, kv_chunk_tokens=4096)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        rows.append({"seq_len": seq_len, "streaming_q64_ms": round(ms, 2), "peak_vram_mib": round(peak_mib, 2)})
    return {"mode": "formal_teacher_256k", "benchmarks": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8C Triton/CUDA Consolidated GPU Verification")
    parser.add_argument("--out-dir", type=str, default=".")
    parser.add_argument("--mode", choices=("smoke", "formal_teacher_256k"), default="smoke")
    parser.add_argument("--steps", type=str, default="1,2,3,4,5", help="Comma-separated steps to run in smoke mode")
    parser.add_argument(
        "--prefill-precision",
        choices=("ieee", "tf32x3", "tf32"),
        default="ieee",
        help="tl.dot precision for Step4 2D block-sparse prefill (default ieee)",
    )
    parser.add_argument("--prefill-head-dim", type=int, default=64)
    parser.add_argument("--prefill-q-heads", type=int, default=8)
    parser.add_argument("--prefill-kv-heads", type=int, default=2)
    parser.add_argument("--prefill-d-chunk", type=int, default=0, help="0 disables D-split kernel")
    parser.add_argument("--prefill-q-block", type=int, default=32)
    parser.add_argument("--prefill-kv-block", type=int, default=32)
    parser.add_argument("--prefill-lengths", type=int, nargs="+", default=[8192, 16384])
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for p8c_triton_gpu_verify.py")

    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    selected_steps = {int(s.strip()) for s in args.steps.split(",") if s.strip()}
    summary: dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(device),
        "mode": args.mode,
        "steps": sorted(selected_steps),
        "prefill_precision": args.prefill_precision,
        "prefill_shape": {
            "head_dim": int(args.prefill_head_dim),
            "q_heads": int(args.prefill_q_heads),
            "kv_heads": int(args.prefill_kv_heads),
            "d_chunk": int(args.prefill_d_chunk),
            "q_block": int(args.prefill_q_block),
            "kv_block": int(args.prefill_kv_block),
            "lengths": [int(x) for x in args.prefill_lengths],
        },
    }

    if args.mode == "formal_teacher_256k":
        _persist_step(out_dir, "step5_formal_teacher_256k", verify_step5_teacher_modes_formal_256k(device), summary)
        return

    if 1 in selected_steps:
        _persist_step(out_dir, "step1_superblock_graph", verify_step1_cuda_graph_superblock(device), summary)
    if 2 in selected_steps:
        _persist_step(out_dir, "step2_int8_tc_indexer", verify_step2_int8_tc_indexer(device), summary)
    if 3 in selected_steps:
        _persist_step(out_dir, "step3_d512_kivi_shared_kv", verify_step3_d512_kivi_shared_kv_matrix(device), summary)
    if 4 in selected_steps:
        _persist_step(
            out_dir,
            "step4_triton_prefill_2d",
            verify_step4_triton_prefill_2d_vs_dense(
                device,
                dot_precision=args.prefill_precision,
                head_dim=int(args.prefill_head_dim),
                q_heads=int(args.prefill_q_heads),
                kv_heads=int(args.prefill_kv_heads),
                d_chunk=int(args.prefill_d_chunk),
                q_block=int(args.prefill_q_block),
                kv_block=int(args.prefill_kv_block),
                lengths=tuple(int(x) for x in args.prefill_lengths),
            ),
            summary,
        )
    if 5 in selected_steps:
        _persist_step(out_dir, "step5_teacher_modes_smoke", verify_step5_teacher_modes_smoke(device), summary)


if __name__ == "__main__":
    main()
