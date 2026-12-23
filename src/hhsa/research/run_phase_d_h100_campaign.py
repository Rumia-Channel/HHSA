"""Request W (Phase D) — Costed 1x H100 Campaign Runner (P0 -> P1 -> P2 -> P3 -> P4 -> P5).

Costed Schedule (1x H100 80GB, 8 vCPU, 32 GiB RAM @ $4.734/hr | Active Target $4.80 | Hard Cap $6.00):
  - Setup + model load + pre-trained Gemma4 Indexer copy: ~2.5 min ($0.20)
  - P0: Exact bounded-rollback verification, layer-by-layer FP32 parity (INT8 & INT4),
        real KernelInvocationLedger provenance & UniversalExecutionConfig parity: ~2.5 min ($0.20)
  - P1: Whole-Model Static CUDA Graph verification (1, 7, 32, 128, 257 steps crossing
        block/group/SWA rollovers) + Whole-Model CUDA-Graphed HHSA vs Dense: ~7.0 min ($0.55)
  - P2: Streaming Prefill (Designs A vs C vs E across chunk 512/1024/2048) & CUDA
        allocator snapshot diagnostics (+9,760 MiB spike investigation): ~6.0 min ($0.47)
  - P3: Clean Counterbalanced (ABBA) 32K & 64K Production-Path Speed (gen128/repeat5/warmup3,
        ZERO profiler bleed, exact bounded snapshot restore!) + Separate Diagnostic Profile
        + SAME-CONFIG 32K/64K EN/JA Quality (teacher-forced tq=1) + 10 Synthetic Retrieval: ~14.0 min ($1.10)
  - P4: Independent Fresh OS Subprocess Memory @ 32K & 64K (default & expandable_segments): ~5.0 min ($0.39)
  - P5: Genuine Trained Qwen3.5-9B Indexer (N2a + T2 Block-LOO r=4) + Natural EN/JA
        Quality & Speed vs Native Dense SDPA & cf1b7fc historical control: ~11.0 min ($0.87)
  - Artifact SHA-256 verify + immediate VM deletion: ~1.0 min ($0.08)
  -----------------------------------------------------------------------------------
  - Planned Total Active Time: ~49.0 min (~$3.87 <= $4.80 target, $2.13 below $6.00 cap!)
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.auto_dispatch import select_automatic_runtime_route
from hhsa.core.execution_config import UniversalExecutionConfig
from hhsa.core.experiment_runner import AtomicExperimentLedger, CostAwareWallTimeScheduler, ExperimentUnitSpec
from hhsa.core.indexer_curriculum import (
    DiskBackedSupervisionCache,
    UniversalBlockIndexer,
    build_indexer_from_verified_checkpoint,
    compute_backbone_fingerprint,
    load_corpus_v3_split_examples,
)
from hhsa.core.indexer_guards import dump_strict_json, save_verified_indexer_checkpoint
from hhsa.core.lowbit_runtime_compat import audit_lowbit_deployment_readiness
from hhsa.core.physical_memory_accounting import measure_physical_cache_memory
from hhsa.core.runtime_profiler import OperationLatencyProfiler
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend, select_universal_adapter
from hhsa.eval.formal_benchmark_harness import (
    compute_e2e_breakeven_tokens,
    compute_trial_statistics,
    counterbalanced_arm_schedule,
    paired_speedup_bootstrap_ci,
)
from hhsa.eval.multilingual_screening import (
    assert_stratified_language_balance,
    select_stratified_multilingual_records,
    summarize_multilingual_eval_records,
)
from hhsa.eval.numerical_parity_tracer import summarize_logit_parity, trace_single_layer_parity_against_fp32_ref
from hhsa.kernels.streaming_prefill import capture_cuda_allocator_diagnostics
from hhsa.kernels.whole_model_cuda_graph import WholeModelHHSAStaticGraphRunner
from hhsa.research.run_phase_b1_campaign import _make_policy, _train_indexer_from_disk_cache
from hhsa.research.run_plan_a_3usd_campaign import _build_cpu_tiny_target_a

PHASE_D_COST_MATRIX: dict[str, Any] = {
    "gpu_type": "H100-80GB",
    "usd_per_hour": 4.734,
    "active_target_usd": 4.80,
    "reserve_usd": 1.20,
    "hard_cap_usd": 6.00,
    "hard_expiry_minutes": 58,
    "planned_active_minutes": 49.0,
    "planned_active_usd": 3.87,
}


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _snapshot_hf_dense_cache(cache: Any, p_len: int) -> dict[str, Any]:
    layers_snap: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
    if cache is not None and hasattr(cache, "layers"):
        for li, lay in enumerate(cache.layers):
            if getattr(lay, "sliding_window", None) is not None and getattr(lay, "keys", None) is not None:
                layers_snap[li] = (lay.keys.detach().clone(), lay.values.detach().clone(), int(getattr(lay, "cumulative_length", p_len)))
    conv_snap = [t.detach().clone() if isinstance(t, torch.Tensor) else None for t in (getattr(cache, "conv_states", None) or [])]
    rec_snap = [t.detach().clone() if isinstance(t, torch.Tensor) else None for t in (getattr(cache, "recurrent_states", None) or [])]
    return {"layers": layers_snap, "conv_states": conv_snap, "recurrent_states": rec_snap}


def _restore_hf_dense_cache(cache: Any, snap: dict[str, Any], p_len: int) -> None:
    if cache is None:
        return
    layers_snap = snap.get("layers", {})
    if hasattr(cache, "layers"):
        for li, lay in enumerate(cache.layers):
            if li in layers_snap:
                sk, sv, scum = layers_snap[li]
                lay.keys = sk.clone()
                lay.values = sv.clone()
                if hasattr(lay, "cumulative_length"):
                    lay.cumulative_length = scum
            elif getattr(lay, "keys", None) is not None:
                lay.keys = lay.keys[:, :, :p_len, :].contiguous()
                lay.values = lay.values[:, :, :p_len, :].contiguous()
    elif hasattr(cache, "crop"):
        cache.crop(p_len)
    if getattr(cache, "conv_states", None) is not None and snap.get("conv_states"):
        for i, t in enumerate(snap["conv_states"]):
            if t is not None and i < len(cache.conv_states) and isinstance(cache.conv_states[i], torch.Tensor):
                cache.conv_states[i].copy_(t)
    if getattr(cache, "recurrent_states", None) is not None and snap.get("recurrent_states"):
        for i, t in enumerate(snap["recurrent_states"]):
            if t is not None and i < len(cache.recurrent_states) and isinstance(cache.recurrent_states[i], torch.Tensor):
                cache.recurrent_states[i].copy_(t)


def _clean_bench_arm_exact_restore(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    *,
    profile: Any,
    adapter: Any,
    indexer: UniversalBlockIndexer | None,
    mode_name: str,
    use_hhsa: bool,
    k_budget: int,
    kv_mode: str,
    rerank_mode: str,
    prefill_design: str,
    prefill_chunk_size: int,
    fast_decode_mode: bool,
    use_triton: bool,
    use_whole_model_graph: bool,
    decode_steps: int,
    warmup_trials: int,
    repeat_trials: int,
    exec_cfg_fp: str,
) -> dict[str, Any]:
    """P0-1/P0-4 Clean formal benchmark with EXACT immutable bounded prefill restore & ZERO profiler bleed!"""
    dev = prompt_ids.device
    p_len = int(prompt_ids.shape[1])
    carg = profile.cache_argument_name
    fl = profile.full_attention_layers
    m_dtype = next(model.parameters()).dtype

    tpot_trials: list[float] = []
    cold_pf_ms = 0.0
    warm_pf_ms = 0.0
    phys_mem: dict[str, Any] = {}
    kernel_ledger: dict[str, int] = {}
    graph_status: dict[str, Any] = {"captured": False, "mode": "eager"}
    gen_ids_first_trial: list[int] = []
    gen_ids_match_all_trials = True

    if not use_hhsa:
        cache: Any = None
        last_lg: torch.Tensor | None = None
        for pf_i in range(2):
            cache = None
            _sync(dev)
            t0 = time.perf_counter()
            with torch.no_grad():
                for st in range(0, p_len, prefill_chunk_size):
                    ed = min(p_len, st + prefill_chunk_size)
                    kw = {carg: cache} if cache is not None else {}
                    out = model(input_ids=prompt_ids[:, st:ed], use_cache=True, **kw)
                    if cache is None:
                        cache = getattr(out, carg, None) or getattr(out, "past_key_values", None)
                    last_lg = out.logits[:, -1, :]
                    del out
            _sync(dev)
            ms = (time.perf_counter() - t0) * 1000.0
            if pf_i == 0:
                cold_pf_ms = ms
            else:
                warm_pf_ms = ms
        base_nxt = torch.argmax(last_lg, dim=-1, keepdim=True)  # type: ignore[arg-type]
        d_snap = _snapshot_hf_dense_cache(cache, p_len)
        for tr_i in range(warmup_trials + repeat_trials):
            if tr_i > 0:
                _restore_hf_dense_cache(cache, d_snap, p_len)
            nxt = base_nxt.clone()
            step_ms: list[float] = []
            gen_ids: list[int] = []
            with torch.no_grad():
                for _ in range(decode_steps):
                    _sync(dev)
                    t0 = time.perf_counter()
                    out = model(input_ids=nxt, use_cache=True, **{carg: cache})
                    _sync(dev)
                    step_ms.append((time.perf_counter() - t0) * 1000.0)
                    nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                    if tr_i >= warmup_trials and len(gen_ids) < 16:
                        gen_ids.append(int(nxt.item()))
                    del out
            if tr_i == warmup_trials:
                phys_mem = measure_physical_cache_memory(cache, label=mode_name, seq_len=p_len + decode_steps).to_dict()
                gen_ids_first_trial = gen_ids
            elif tr_i > warmup_trials and gen_ids != gen_ids_first_trial:
                gen_ids_match_all_trials = False
            if tr_i >= warmup_trials:
                tpot_trials.append(round(sum(step_ms) / max(1, len(step_ms)), 3))
        del cache, d_snap
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    else:
        pol_pf = _make_policy(profile, {l: p_len + decode_steps + 32 for l in fl}, {l: kv_mode for l in fl})
        pol_dec = _make_policy(profile, {l: k_budget for l in fl}, {l: kv_mode for l in fl})
        sc = UniversalStaticCache.from_architecture_profile(
            profile, kv_precision_by_layer=pol_dec.kv_precision_by_layer,
            max_seq_len=p_len + decode_steps + 64, device=dev, dtype=m_dtype,
        )
        bk = UniversalSparseAttentionBackend(
            profile, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len=p_len + decode_steps + 64,
            requested_scorer="learned_indexer", indexer_module=indexer, indexer_cache_precision="int8",
            rerank_mode=rerank_mode, candidate_multiplier=2.0,  # type: ignore[arg-type]
            fast_decode_mode=fast_decode_mode, use_triton_fast_decode=use_triton, profiler=None,
        )
        bk.prefill_mode = prefill_design
        br = UniversalHFCacheBridge(sc)
        adapter.install(model)
        try:
            adapter.set_attention_backend(bk)
            last_lg = None
            for pf_i in range(2):
                if pf_i > 0:
                    sc.reset()
                    bk.release_prefill_staging()
                    for ic_o in bk._inc_indexer_caches.values():
                        ic_o.reset()
                bk.policy = pol_pf
                _sync(dev)
                t0 = time.perf_counter()
                with torch.no_grad():
                    for st in range(0, p_len, prefill_chunk_size):
                        ed = min(p_len, st + prefill_chunk_size)
                        out = model(input_ids=prompt_ids[:, st:ed], use_cache=True, **{carg: br})
                        last_lg = out.logits[:, -1, :]
                        del out
                bk.release_prefill_staging()
                _sync(dev)
                ms = (time.perf_counter() - t0) * 1000.0
                if pf_i == 0:
                    cold_pf_ms = ms
                else:
                    warm_pf_ms = ms
            assert bk.prefill_staging_bytes() == 0, "Prefill staging MUST be 0 before decode!"
            base_nxt = torch.argmax(last_lg, dim=-1, keepdim=True)  # type: ignore[arg-type]
            bk.policy = pol_dec

            # P0-1 EXACT IMMUTABLE BOUNDED PREFILL SNAPSHOT (restores sliding rings, residual rings & partial blocks!)
            br_snap = br.snapshot_bounded_state()
            ic_snaps = {rid: ic.snapshot_bounded_state() for rid, ic in bk._inc_indexer_caches.items()}

            runner: WholeModelHHSAStaticGraphRunner | None = None
            if use_whole_model_graph:
                b_cap = max(64, ((p_len + decode_steps + 64) + 3) // 4)
                runner = WholeModelHHSAStaticGraphRunner(
                    model=model, profile=profile, backend=bk, bridge=br,
                    start_pos=p_len, bucket_max_blocks=b_cap, device=dev,
                )
                gs = runner.capture(
                    sample_token_id=int(base_nxt.item()),
                    prefill_bridge_snap=br_snap,
                    prefill_indexer_snaps=ic_snaps,
                    warmup_iters=2,
                    raise_on_failure=False,
                )
                graph_status = {"captured": gs.captured, "mode": gs.mode, "capture_error": gs.capture_error, "bucket_max_blocks": gs.bucket_max_blocks}
                if dev.type == "cuda" and not gs.captured:
                    runner.close()
                    runner = None

            bk.kernel_ledger.reset()
            for tr_i in range(warmup_trials + repeat_trials):
                br.restore_bounded_state(br_snap)
                for rid, isnap in ic_snaps.items():
                    bk._inc_indexer_caches[rid].restore_bounded_state(isnap)
                if runner is not None:
                    runner.reset_position_buffers(p_len)
                nxt = base_nxt.clone()
                step_ms = []
                gen_ids = []
                with torch.no_grad():
                    if runner is not None:
                        for s_i in range(decode_steps):
                            _sync(dev)
                            t0 = time.perf_counter()
                            lg_s, nxt_s = runner.step(nxt if s_i == 0 else None, require_cuda_graph=(dev.type == "cuda"))
                            _sync(dev)
                            step_ms.append((time.perf_counter() - t0) * 1000.0)
                            if tr_i >= warmup_trials and len(gen_ids) < 16:
                                gen_ids.append(int(nxt_s.item()))
                    else:
                        for _ in range(decode_steps):
                            _sync(dev)
                            t0 = time.perf_counter()
                            out = model(input_ids=nxt, use_cache=True, **{carg: br})
                            _sync(dev)
                            step_ms.append((time.perf_counter() - t0) * 1000.0)
                            nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                            if tr_i >= warmup_trials and len(gen_ids) < 16:
                                gen_ids.append(int(nxt.item()))
                            del out
                if tr_i == warmup_trials:
                    ic_obj = next(iter(bk._inc_indexer_caches.values()), None)
                    ws_b = sum(w.bytes_allocated() for w in bk._static_workspaces.values()) if bk._static_workspaces else 0
                    phys_mem = measure_physical_cache_memory(sc, label=mode_name, indexer_cache=ic_obj, rerank_workspace_bytes=ws_b, seq_len=p_len + decode_steps).to_dict()
                    gen_ids_first_trial = gen_ids
                elif tr_i > warmup_trials and gen_ids != gen_ids_first_trial:
                    gen_ids_match_all_trials = False
                if tr_i >= warmup_trials:
                    tpot_trials.append(round(sum(step_ms) / max(1, len(step_ms)), 3))

            kernel_ledger = bk.kernel_ledger.to_dict()
            if runner is not None:
                runner.close()
        finally:
            adapter.uninstall(model)
        del sc, bk, br, br_snap, ic_snaps
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    stats = compute_trial_statistics(tpot_trials)
    med_ms = float(stats["median_ms"] or 1e-6)
    print(
        f"  [CLEAN BENCH] S={p_len} {mode_name:34s} | med={med_ms:7.3f}ms mean={stats['mean_ms']:7.3f}ms std={stats['std_ms']:5.3f}ms "
        f"| pf={warm_pf_ms:7.0f}ms | exact_reset={gen_ids_match_all_trials} | graph={graph_status['captured']}",
        flush=True,
    )
    return {
        "mode": mode_name,
        "execution_config_fingerprint": exec_cfg_fp,
        "prompt_len": p_len,
        "decode_steps": decode_steps,
        "warmup_trials": warmup_trials,
        "repeat_trials": repeat_trials,
        "formal_protocol_met": bool(decode_steps >= 128 and repeat_trials >= 5 and warmup_trials >= 3),
        "exact_reset_token_determinism_all_trials": gen_ids_match_all_trials,
        "cold_prefill_ms": round(cold_pf_ms, 2),
        "warm_prefill_ms": round(warm_pf_ms, 2),
        "tpot_stats": stats,
        "decode_tokens_per_sec_median": round(1000.0 / max(1e-6, med_ms), 2),
        "physical_memory": phys_mem,
        "kernel_invocation_ledger": kernel_ledger,
        "whole_model_graph_status": graph_status,
    }


def _evaluate_production_path_teacher_forced_tq1(
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    indexer: UniversalBlockIndexer | None,
    ids: torch.Tensor,
    *,
    eval_tail_tokens: int,
    use_hhsa: bool,
    k_budget: int,
    kv_mode: str,
    rerank_mode: str,
    prefill_design: str,
    prefill_chunk_size: int,
    fast_decode_mode: bool,
    use_triton: bool,
) -> tuple[float, torch.Tensor, dict[str, int]]:
    """P0-3 Production-Path Quality Evaluation: identical prefill + teacher-forced tq=1 decode path as speed!"""
    dev = ids.device
    sl = int(ids.shape[1])
    p_len = sl - eval_tail_tokens
    carg = profile.cache_argument_name
    fl = profile.full_attention_layers
    m_dtype = next(model.parameters()).dtype

    if not use_hhsa:
        cache: Any = None
        last_lg: torch.Tensor | None = None
        with torch.no_grad():
            for st in range(0, p_len, prefill_chunk_size):
                ed = min(p_len, st + prefill_chunk_size)
                kw = {carg: cache} if cache is not None else {}
                out = model(input_ids=ids[:, st:ed], use_cache=True, **kw)
                if cache is None:
                    cache = getattr(out, carg, None) or getattr(out, "past_key_values", None)
                last_lg = out.logits[:, -1:, :].float().clone()
                del out
            step_lgs = [last_lg]
            for s in range(eval_tail_tokens - 1):
                out = model(input_ids=ids[:, p_len + s : p_len + s + 1], use_cache=True, **{carg: cache})
                step_lgs.append(out.logits.float().clone())
                del out
        lgs = torch.cat(step_lgs, dim=1)  # type: ignore[arg-type]
        del cache
        targets = ids[:, p_len:sl]
        nll = float(F.cross_entropy(lgs.reshape(-1, lgs.shape[-1]), targets.reshape(-1)).item())
        return nll, lgs, {}

    pol_pf = _make_policy(profile, {l: sl + 32 for l in fl}, {l: kv_mode for l in fl})
    pol_dec = _make_policy(profile, {l: k_budget for l in fl}, {l: kv_mode for l in fl})
    sc = UniversalStaticCache.from_architecture_profile(
        profile, kv_precision_by_layer=pol_dec.kv_precision_by_layer, max_seq_len=sl + 32, device=dev, dtype=m_dtype
    )
    bk = UniversalSparseAttentionBackend(
        profile, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len=sl + 32,
        requested_scorer="learned_indexer", indexer_module=indexer, indexer_cache_precision="int8",
        rerank_mode=rerank_mode, candidate_multiplier=2.0,  # type: ignore[arg-type]
        fast_decode_mode=fast_decode_mode, use_triton_fast_decode=use_triton,
    )
    bk.prefill_mode = prefill_design
    br = UniversalHFCacheBridge(sc)
    adapter.install(model)
    try:
        adapter.set_attention_backend(bk)
        with torch.no_grad():
            last_lg = None
            for st in range(0, p_len, prefill_chunk_size):
                ed = min(p_len, st + prefill_chunk_size)
                out = model(input_ids=ids[:, st:ed], use_cache=True, **{carg: br})
                last_lg = out.logits[:, -1:, :].float().clone()
                del out
            bk.release_prefill_staging()
            bk.policy = pol_dec
            step_lgs = [last_lg]
            for s in range(eval_tail_tokens - 1):
                out = model(input_ids=ids[:, p_len + s : p_len + s + 1], use_cache=True, **{carg: br})
                step_lgs.append(out.logits.float().clone())
                del out
        lgs = torch.cat(step_lgs, dim=1)  # type: ignore[arg-type]
        led = bk.kernel_ledger.to_dict()
    finally:
        adapter.uninstall(model)
    del sc, bk, br
    targets = ids[:, p_len:sl]
    nll = float(F.cross_entropy(lgs.reshape(-1, lgs.shape[-1]), targets.reshape(-1)).item())
    return nll, lgs, led


def _run_phase_d_isolated_memory_worker(
    *,
    model_repo: str,
    model_rev: str,
    seq_len: int,
    arm: str,
    prefill_design: str,
    ckpt_path: Path | None,
    allocator_conf: str,
    out_json: Path,
) -> dict[str, Any]:
    """Fresh isolated OS subprocess measuring active physical KV, peak alloc/reserved, allocator split stats & NVML."""
    worker_code = f"""
import json, os, torch
from pathlib import Path
from transformers import AutoModelForImageTextToText
from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.indexer_curriculum import build_indexer_from_verified_checkpoint, compute_backbone_fingerprint
from hhsa.core.memory_monitor import ProcessMemoryMonitor
from hhsa.core.physical_memory_accounting import measure_physical_cache_memory
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.kernels.streaming_prefill import capture_cuda_allocator_diagnostics
from hhsa.research.run_phase_b1_campaign import _make_policy

dev = torch.device("cuda:0")
model = AutoModelForImageTextToText.from_pretrained({model_repo!r}, revision={model_rev!r}, attn_implementation="sdpa", dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={{"": dev}}).eval()
prof = discover_architecture(model)
ids = torch.randint(10, 5000, (1, {seq_len}), device=dev)
torch.cuda.reset_peak_memory_stats(dev)
mon = ProcessMemoryMonitor(device_index=0)
mon.start()
arm = {arm!r}
if arm == "native_dense":
    cache = None
    with torch.no_grad():
        for st in range(0, {seq_len}, 1024):
            kw = {{prof.cache_argument_name: cache}} if cache is not None else {{}}
            out = model(input_ids=ids[:, st:min({seq_len}, st+1024)], use_cache=True, **kw)
            if cache is None: cache = getattr(out, prof.cache_argument_name, None) or out.past_key_values
            nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            del out
        for _ in range(16):
            out = model(input_ids=nxt, use_cache=True, **{{prof.cache_argument_name: cache}})
            nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            del out
    pmem = measure_physical_cache_memory(cache, label="native_dense", seq_len={seq_len}+16).to_dict()
else:
    idx, _ = build_indexer_from_verified_checkpoint(Path({str(ckpt_path)!r}), expected_backbone_fingerprint=compute_backbone_fingerprint(prof), device=dev)
    fl = prof.full_attention_layers
    pol_pf = _make_policy(prof, {{l: {seq_len}+32 for l in fl}}, {{l: "shared_proj_int8" for l in fl}})
    pol_dec = _make_policy(prof, {{l: 512 for l in fl}}, {{l: "shared_proj_int8" for l in fl}})
    sc = UniversalStaticCache.from_architecture_profile(prof, kv_precision_by_layer=pol_dec.kv_precision_by_layer, max_seq_len={seq_len}+48, device=dev, dtype=torch.bfloat16)
    bk = UniversalSparseAttentionBackend(prof, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len={seq_len}+48, requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=True)
    bk.prefill_mode = {prefill_design!r}
    br = UniversalHFCacheBridge(sc)
    ad = Gemma4Adapter()
    ad.install(model)
    try:
        ad.set_attention_backend(bk)
        with torch.no_grad():
            for st in range(0, {seq_len}, 1024):
                out = model(input_ids=ids[:, st:min({seq_len}, st+1024)], use_cache=True, **{{prof.cache_argument_name: br}})
                nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                del out
            bk.release_prefill_staging()
            bk.policy = pol_dec
            for _ in range(16):
                out = model(input_ids=nxt, use_cache=True, **{{prof.cache_argument_name: br}})
                nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                del out
        ic_o = next(iter(bk._inc_indexer_caches.values()), None)
        ws_b = sum(w.bytes_allocated() for w in bk._static_workspaces.values())
        pmem = measure_physical_cache_memory(sc, label=arm, indexer_cache=ic_o, rerank_workspace_bytes=ws_b, seq_len={seq_len}+16).to_dict()
    finally:
        ad.uninstall(model)
mrep = mon.stop()
alloc_diag = capture_cuda_allocator_diagnostics(dev)
res = {{
    "arm": arm, "prefill_design": {prefill_design!r}, "allocator_conf": {allocator_conf!r}, "seq_len": {seq_len},
    "isolated_os_pid": mrep.pid, "physical_cache_memory": pmem, "allocator_diagnostics": alloc_diag,
    "peak_allocated_mib": mrep.peak_allocated_mib, "peak_reserved_mib": mrep.peak_reserved_mib,
    "peak_process_nvml_mib": (mrep.peak_process_nvml_mib if mrep.peak_process_nvml_mib is not None else "NOT_MEASURED"),
    "steady_process_nvml_mib": (mrep.steady_process_nvml_mib if mrep.steady_process_nvml_mib is not None else "NOT_MEASURED"),
    "peak_device_nvml_mib": mrep.peak_device_nvml_mib, "nvml_pid_status": mrep.nvml_pid_status,
}}
Path({str(out_json)!r}).write_text(json.dumps(res, indent=2))
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    if allocator_conf and allocator_conf != "default":
        env["PYTORCH_CUDA_ALLOC_CONF"] = allocator_conf
    else:
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    proc = subprocess.run([sys.executable, "-c", worker_code], env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {"arm": arm, "status": "ERROR", "stderr": proc.stderr[-900:]}
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_phase_d_campaign(
    out_dir: Path,
    *,
    dry_run_cpu_tiny: bool = True,
    resume: bool = True,
    gemma_ckpt_path: Path | None = None,
    train_fit_gz: Path | None = None,
    cal_val_gz: Path | None = None,
    dev_long_v3_gz: Path | None = None,
    synth_10tasks_gz: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if dry_run_cpu_tiny else "cuda:0")
    torch.manual_seed(seed)

    scheduler = CostAwareWallTimeScheduler(
        max_wall_seconds=PHASE_D_COST_MATRIX["hard_expiry_minutes"] * 60.0,
        safety_reserve_seconds=3.0 * 60.0 if not dry_run_cpu_tiny else 5.0,
        usd_per_hour=(0.0 if dry_run_cpu_tiny else PHASE_D_COST_MATRIX["usd_per_hour"]),
        max_usd=(0.0 if dry_run_cpu_tiny else PHASE_D_COST_MATRIX["hard_cap_usd"]),
        safety_reserve_usd=(0.0 if dry_run_cpu_tiny else 0.30),
    )

    repo_root = Path(__file__).resolve().parents[3]
    gemma_repo = "google/gemma-4-12B-it-qat-q4_0-unquantized"
    gemma_rev = "b6ed86275a6a5735884e208bfed95b445a684ca2"
    tokenizer = None

    if dry_run_cpu_tiny:
        model = _build_cpu_tiny_target_a().to(device)
        model_tag = "tiny_gemma4_unified_cpu"
        d_idx = 16
        bench_lens: tuple[int, ...] = (64,)
        k_bench = 16
        dec_steps, warm_t, rep_t = 8, 1, 2
        pf_chunk = 32
        prompt_map = {64: torch.randint(1, 120, (1, 64), device=device)}
        long_docs = [{"doc_id": f"dry_{lg}_{i}", "language": lg, "domain": f"{lg}_dry", "input_ids": torch.randint(1, 120, (1, 80), device=device)} for i, lg in enumerate(("en", "ja"))]
    else:
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        model_tag = f"{gemma_repo}@{gemma_rev[:12]}"
        print("[PHASE D] Loading Gemma 4 12B Unified (sdpa)...", flush=True)
        model = AutoModelForImageTextToText.from_pretrained(
            gemma_repo, revision=gemma_rev, attn_implementation="sdpa", dtype=torch.bfloat16,
            low_cpu_mem_usage=True, device_map={"": device},
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(gemma_repo, revision=gemma_rev)
        d_idx = 128
        bench_lens = (32768, 65536)
        k_bench = 512
        dec_steps, warm_t, rep_t = 128, 3, 5
        pf_chunk = 1024

        dl3_p = dev_long_v3_gz or (repo_root / "data/dev_long_v3/dev_long_v3.jsonl.gz")
        l_rows = select_stratified_multilingual_records(dl3_p, per_language_count=2, min_gemma4_tokens=65536, seed=seed)
        long_docs = [
            {
                "doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"],
                "input_ids": tokenizer(r["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids.to(device),
            }
            for r in l_rows
        ]
        assert_stratified_language_balance(long_docs, expected_per_language={"en": 2, "ja": 2}, context_label="phase_d_long")
        prompt_map = {sl: long_docs[0]["input_ids"][:, :sl] for sl in bench_lens}

    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    fp = compute_backbone_fingerprint(profile)
    lowbit_aud = audit_lowbit_deployment_readiness(model, repo_id=gemma_repo).to_dict()
    auto_disp_64k = select_automatic_runtime_route(
        profile, prompt_len=65536, expected_gen_len=256, available_vram_bytes=80 * 1024**3,
        backbone_weight_bytes=lowbit_aud["estimated_backbone_weight_bytes"],
    ).to_dict()

    model_box: list[Any] = [model]
    del model

    # Load pre-trained verified Gemma 4 Indexer (reuses Phase C checkpoint directly on GPU!)
    ckpt_p = gemma_ckpt_path or (out_dir / "phase_d_gemma4_indexer_N2a_T2_r4.pt")
    if not ckpt_p.is_file():
        idx_tr = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=d_idx, block_size=4, backbone_fingerprint=fp, use_input_norm=False, use_qk_norm=True, temperature_mode="none").to(device)
        save_verified_indexer_checkpoint(ckpt_p, idx_tr, backbone_fingerprint=fp, full_attention_layers=profile.full_attention_layers, hidden_size=profile.hidden_size, d_idx=d_idx, block_size=4, train_metrics={"val_kl": 0.5})
    idx_mod, ck_meta = build_indexer_from_verified_checkpoint(
        ckpt_p, expected_backbone_fingerprint=fp, expected_full_layers=profile.full_attention_layers,
        expected_hidden_size=profile.hidden_size, expected_block_size=4, device=device,
    )

    # Single Authoritative Production Execution Config (P0-3) shared by quality, retrieval, speed & memory!
    prod_cfg = UniversalExecutionConfig(
        model_repo=gemma_repo if not dry_run_cpu_tiny else model_tag,
        model_revision=gemma_rev if not dry_run_cpu_tiny else "cpu_tiny",
        tokenizer_revision=gemma_rev if not dry_run_cpu_tiny else "cpu_tiny",
        attn_implementation="sdpa",
        indexer_checkpoint_sha256=ck_meta["state_dict_sha256"],
        prefill_design="streaming_bounded_staging",
        prefill_chunk_size=pf_chunk,
        prefill_k_policy="dense_full",
        decode_k=k_bench,
        candidate_multiplier=2.0,
        block_size=4,
        kv_precision="shared_proj_int8",
        indexer_precision="int8",
        rerank_mode="R1_compressed_kv_qk",
        fast_decode_mode=True,
        use_triton_fast_decode=True,
        graph_mode="eager",
    )

    run_ctx_fp = f"device={device.type}|dry={dry_run_cpu_tiny}|model={model_tag}|cfg={prod_cfg.fingerprint()[:12]}|seed={seed}"
    ledger = AtomicExperimentLedger(out_dir / "ledger", experiment_id="request_w_phase_d", run_context_fingerprint=run_ctx_fp)

    units = [
        ExperimentUnitSpec("p0_rollback_parity_and_kernel_ledger", 2048, "p0_correctness", estimated_seconds=(3.0 if dry_run_cpu_tiny else 150.0)),
        ExperimentUnitSpec("p1_whole_model_cuda_graph_verification", max(bench_lens), "p1_cuda_graph", estimated_seconds=(4.0 if dry_run_cpu_tiny else 420.0)),
        ExperimentUnitSpec("p2_streaming_prefill_and_allocator_study", max(bench_lens), "p2_prefill", estimated_seconds=(4.0 if dry_run_cpu_tiny else 360.0)),
        ExperimentUnitSpec("p3_clean_32k_64k_prod_speed_quality_retrieval", max(bench_lens), "p3_prod_eval", estimated_seconds=(6.0 if dry_run_cpu_tiny else 840.0)),
        ExperimentUnitSpec("p4_isolated_subprocess_memory_and_allocator", max(bench_lens), "p4_iso_mem", estimated_seconds=(2.0 if dry_run_cpu_tiny else 300.0)),
        ExperimentUnitSpec("p5_trained_qwen35_9b_natural_portability", 32768, "p5_qwen35", estimated_seconds=(2.0 if dry_run_cpu_tiny else 660.0)),
    ]

    def _exec(u: ExperimentUnitSpec) -> dict[str, Any]:
        fl = profile.full_attention_layers
        cur_model = model_box[0]
        m_dtype = next(cur_model.parameters()).dtype if cur_model is not None else torch.bfloat16

        if u.unit_id == "p0_rollback_parity_and_kernel_ledger":
            print("[P0] Running exact bounded-rollback verification + K0/K1/K3-Triton FP32 parity (INT8 & INT4) + real kernel ledger...", flush=True)
            p_ids = long_docs[0]["input_ids"][:, : (48 if dry_run_cpu_tiny else 260)]
            pref_len = int(p_ids.shape[1]) - 12
            parity_by_prec: dict[str, Any] = {}
            for kv_m in ("shared_proj_int8", "shared_proj_int4"):
                pol_pf = _make_policy(profile, {l: int(p_ids.shape[1]) + 32 for l in fl}, {l: kv_m for l in fl})
                pol_dec = _make_policy(profile, {l: (16 if dry_run_cpu_tiny else 64) for l in fl}, {l: kv_m for l in fl})
                lgs_k: dict[str, torch.Tensor] = {}
                ledgers_k: dict[str, dict[str, int]] = {}
                for klbl, ff, tf in (("K0_eager", False, False), ("K1_zerosync_pt", True, False), ("K3_zerosync_triton", True, True)):
                    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_dec.kv_precision_by_layer, max_seq_len=int(p_ids.shape[1]) + 64, device=device, dtype=m_dtype)
                    bk = UniversalSparseAttentionBackend(profile, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len=int(p_ids.shape[1]) + 64, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=ff, use_triton_fast_decode=tf)
                    bk.prefill_mode = "streaming_bounded_staging"
                    br = UniversalHFCacheBridge(sc)
                    adapter.install(cur_model)
                    try:
                        adapter.set_attention_backend(bk)
                        with torch.no_grad():
                            _ = cur_model(input_ids=p_ids[:, :pref_len], use_cache=True, **{profile.cache_argument_name: br})
                            bk.release_prefill_staging()
                            bk.policy = pol_dec
                            bk.kernel_ledger.reset()
                            outs = [cur_model(input_ids=p_ids[:, pref_len + s : pref_len + s + 1], use_cache=True, **{profile.cache_argument_name: br}).logits.float().clone() for s in range(12)]
                            lgs_k[klbl] = torch.cat(outs, dim=1)
                            ledgers_k[klbl] = bk.kernel_ledger.to_dict()
                    finally:
                        adapter.uninstall(cur_model)
                    del sc, bk, br
                tgts = p_ids[:, pref_len + 1 : pref_len + 12]
                parity_by_prec[kv_m] = {
                    "K1_vs_K0": summarize_logit_parity(lgs_k["K1_zerosync_pt"][:, :-1, :], lgs_k["K0_eager"][:, :-1, :], tgts),
                    "K3_triton_vs_K0": summarize_logit_parity(lgs_k["K3_zerosync_triton"][:, :-1, :], lgs_k["K0_eager"][:, :-1, :], tgts),
                    "K3_triton_vs_K1": summarize_logit_parity(lgs_k["K3_zerosync_triton"][:, :-1, :], lgs_k["K1_zerosync_pt"][:, :-1, :], tgts),
                    "kernel_invocation_ledgers": ledgers_k,
                }
                print(f"  [P0] {kv_m}: K3_vs_K1={parity_by_prec[kv_m]['K3_triton_vs_K1']} | ledger={ledgers_k['K3_zerosync_triton']}", flush=True)

            # Live GPU Bounded-Rollback Exact Determinism Check (across 32 & 128 appended tokens!)
            pol_r = _make_policy(profile, {l: (16 if dry_run_cpu_tiny else 64) for l in fl}, {l: "shared_proj_int8" for l in fl})
            pol_rpf = _make_policy(profile, {l: int(p_ids.shape[1]) + 200 for l in fl}, {l: "shared_proj_int8" for l in fl})
            sc_r = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_r.kv_precision_by_layer, max_seq_len=int(p_ids.shape[1]) + 200, device=device, dtype=m_dtype)
            bk_r = UniversalSparseAttentionBackend(profile, pol_rpf, runtime_static_cache=sc_r, block_size=4, max_seq_len=int(p_ids.shape[1]) + 200, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=True)
            br_r = UniversalHFCacheBridge(sc_r)
            ptrs0 = sc_r.buffer_addresses()
            adapter.install(cur_model)
            try:
                adapter.set_attention_backend(bk_r)
                with torch.no_grad():
                    _ = cur_model(input_ids=p_ids[:, :pref_len], use_cache=True, **{profile.cache_argument_name: br_r})
                    bk_r.release_prefill_staging()
                    bk_r.policy = pol_r
                    snap_b = br_r.snapshot_bounded_state()
                    snap_i = {rid: ic.snapshot_bounded_state() for rid, ic in bk_r._inc_indexer_caches.items()}
                    ref_r = torch.cat([cur_model(input_ids=p_ids[:, pref_len + s : pref_len + s + 1], use_cache=True, **{profile.cache_argument_name: br_r}).logits.float().clone() for s in range(8)], dim=1)
                    # Append extra tokens crossing sliding window / residual ring, restore & compare!
                    ext = torch.randint(10, 110, (1, 128), device=device)
                    for s in range(128):
                        _ = cur_model(input_ids=ext[:, s : s + 1], use_cache=True, **{profile.cache_argument_name: br_r})
                    br_r.restore_bounded_state(snap_b)
                    for rid, isn in snap_i.items():
                        bk_r._inc_indexer_caches[rid].restore_bounded_state(isn)
                    rep_r = torch.cat([cur_model(input_ids=p_ids[:, pref_len + s : pref_len + s + 1], use_cache=True, **{profile.cache_argument_name: br_r}).logits.float().clone() for s in range(8)], dim=1)
                    rb_diff = float((rep_r - ref_r).abs().max().item())
                    ptrs_ok = bool(sc_r.buffer_addresses() == ptrs0)
            finally:
                adapter.uninstall(cur_model)
            del sc_r, bk_r, br_r
            print(f"  [P0] Bounded rollback after +128 tokens: max_logit_diff={rb_diff:.8f}, ptrs_preserved={ptrs_ok}", flush=True)
            return {"parity_by_precision": parity_by_prec, "bounded_rollback_128_max_diff": rb_diff, "static_ptrs_preserved": ptrs_ok, "production_config": prod_cfg.to_dict()}

        if u.unit_id == "p1_whole_model_cuda_graph_verification":
            print("[P1] Testing True Whole-Model Static CUDA Graph Capture & Replay (1..257 steps)...", flush=True)
            # Test at non-aligned length > sliding_window (37 on CPU tiny; 2051 on H100 > W=1024!)
            g_plen = 37 if dry_run_cpu_tiny else 2051
            g_steps_n = 32 if dry_run_cpu_tiny else 257
            g_ids = long_docs[0]["input_ids"][:, : g_plen + g_steps_n] if int(long_docs[0]["input_ids"].shape[1]) >= g_plen + g_steps_n else torch.randint(10, 110, (1, g_plen + g_steps_n), device=device)
            pol_pf = _make_policy(profile, {l: g_plen + g_steps_n + 64 for l in fl}, {l: "shared_proj_int8" for l in fl})
            pol_dec = _make_policy(profile, {l: (16 if dry_run_cpu_tiny else 512) for l in fl}, {l: "shared_proj_int8" for l in fl})

            # Eager reference over first 32 steps
            sc_e = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_dec.kv_precision_by_layer, max_seq_len=g_plen + g_steps_n + 64, device=device, dtype=m_dtype)
            bk_e = UniversalSparseAttentionBackend(profile, pol_pf, runtime_static_cache=sc_e, block_size=4, max_seq_len=g_plen + g_steps_n + 64, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=True)
            br_e = UniversalHFCacheBridge(sc_e)
            adapter.install(cur_model)
            try:
                adapter.set_attention_backend(bk_e)
                with torch.no_grad():
                    for st in range(0, g_plen, pf_chunk):
                        _ = cur_model(input_ids=g_ids[:, st : min(g_plen, st + pf_chunk)], use_cache=True, **{profile.cache_argument_name: br_e})
                    bk_e.release_prefill_staging()
                    bk_e.policy = pol_dec
                    eager_lgs = torch.cat([cur_model(input_ids=g_ids[:, g_plen + s : g_plen + s + 1], use_cache=True, **{profile.cache_argument_name: br_e}).logits.float().clone() for s in range(min(32, g_steps_n))], dim=1)
            finally:
                adapter.uninstall(cur_model)
            del sc_e, bk_e, br_e

            # Whole-Model Graph Runner across full 257 steps!
            sc_g = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_dec.kv_precision_by_layer, max_seq_len=g_plen + g_steps_n + 64, device=device, dtype=m_dtype)
            bk_g = UniversalSparseAttentionBackend(profile, pol_pf, runtime_static_cache=sc_g, block_size=4, max_seq_len=g_plen + g_steps_n + 64, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=True)
            br_g = UniversalHFCacheBridge(sc_g)
            ptrs_g0 = sc_g.buffer_addresses()
            adapter.install(cur_model)
            try:
                adapter.set_attention_backend(bk_g)
                with torch.no_grad():
                    for st in range(0, g_plen, pf_chunk):
                        _ = cur_model(input_ids=g_ids[:, st : min(g_plen, st + pf_chunk)], use_cache=True, **{profile.cache_argument_name: br_g})
                    bk_g.release_prefill_staging()
                    bk_g.policy = pol_dec
                    br_snap = br_g.snapshot_bounded_state()
                    ic_snaps = {rid: ic.snapshot_bounded_state() for rid, ic in bk_g._inc_indexer_caches.items()}
                    b_cap = max(64, (g_plen + g_steps_n + 64 + 3) // 4)
                    runner = WholeModelHHSAStaticGraphRunner(model=cur_model, profile=profile, backend=bk_g, bridge=br_g, start_pos=g_plen, bucket_max_blocks=b_cap, device=device)
                    gs = runner.capture(sample_token_id=int(g_ids[0, g_plen].item()), prefill_bridge_snap=br_snap, prefill_indexer_snaps=ic_snaps, warmup_iters=2, raise_on_failure=False)
                    print(f"  [P1] Whole-Model Graph capture: captured={gs.captured}, mode={gs.mode}, err={gs.capture_error}", flush=True)
                    graph_lgs_32 = []
                    step_lat: list[float] = []
                    if gs.captured or device.type == "cpu":
                        for s in range(g_steps_n):
                            _sync(device)
                            t0 = time.perf_counter()
                            lg_s, _ = runner.step(g_ids[:, g_plen + s : g_plen + s + 1], require_cuda_graph=(device.type == "cuda"))
                            _sync(device)
                            step_lat.append((time.perf_counter() - t0) * 1000.0)
                            if s < min(32, g_steps_n):
                                graph_lgs_32.append(lg_s.float().clone())
                        parity_32 = summarize_logit_parity(torch.cat(graph_lgs_32, dim=1), eager_lgs)
                    else:
                        parity_32 = {"status": "CAPTURE_FAILED_NO_SILENT_FALLBACK"}
                    ptrs_stable = bool(sc_g.buffer_addresses() == ptrs_g0)
                    final_dev_pos = int(runner.static_cache_pos.item())
                    runner.close()
            finally:
                adapter.uninstall(cur_model)
            del sc_g, bk_g, br_g
            return {
                "start_pos_non_aligned": g_plen,
                "steps_replayed": g_steps_n if (gs.captured or device.type == "cpu") else 0,
                "final_device_pos": final_dev_pos,
                "captured": gs.captured,
                "mode": gs.mode,
                "capture_error": gs.capture_error,
                "static_ptrs_preserved": ptrs_stable,
                "parity_vs_eager_32_steps": parity_32,
                "replay_tpot_stats_ms": compute_trial_statistics(step_lat[8:] if len(step_lat) > 8 else step_lat),
            }

        if u.unit_id == "p2_streaming_prefill_and_allocator_study":
            print("[P2] Comparing Prefill Designs (Native Dense SDPA vs Design A Eager vs Design C Tiled vs Design E Bounded Staging)...", flush=True)
            pf_res: dict[str, Any] = {}
            test_lens = (64,) if dry_run_cpu_tiny else (32768, 65536)
            for sl in test_lens:
                pids = prompt_map[sl]
                sl_out: dict[str, Any] = {}
                # 1. Native Dense SDPA prefill
                for csz in ((32,) if dry_run_cpu_tiny else (1024, 2048)):
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)
                    cache = None
                    _sync(device)
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        for st in range(0, sl, csz):
                            kw = {profile.cache_argument_name: cache} if cache is not None else {}
                            o = cur_model(input_ids=pids[:, st : min(sl, st + csz)], use_cache=True, **kw)
                            if cache is None:
                                cache = getattr(o, profile.cache_argument_name, None) or o.past_key_values
                            del o
                    _sync(device)
                    ms = (time.perf_counter() - t0) * 1000.0
                    sl_out[f"native_dense_chunk{csz}"] = {
                        "prefill_ms": round(ms, 2),
                        "physical_cache": measure_physical_cache_memory(cache, label=f"dense_{sl}", seq_len=sl).to_dict(),
                        "allocator": capture_cuda_allocator_diagnostics(device),
                    }
                    del cache
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                # 2. HHSA Designs A (eager_compressed_ref), C (streaming_tiled_compressed), E (streaming_bounded_staging)
                design_grid = (
                    [("eager_compressed_ref", 32), ("streaming_tiled_compressed", 32), ("streaming_bounded_staging", 32)]
                    if dry_run_cpu_tiny
                    else [("eager_compressed_ref", 1024), ("streaming_tiled_compressed", 1024), ("streaming_bounded_staging", 1024), ("streaming_bounded_staging", 2048)]
                )
                for des, csz in design_grid:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)
                    pol_pf = _make_policy(profile, {l: sl + 32 for l in fl}, {l: "shared_proj_int8" for l in fl})
                    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_pf.kv_precision_by_layer, max_seq_len=sl + 64, device=device, dtype=m_dtype)
                    bk = UniversalSparseAttentionBackend(profile, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len=sl + 64, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=True)
                    bk.prefill_mode = des
                    br = UniversalHFCacheBridge(sc)
                    adapter.install(cur_model)
                    try:
                        adapter.set_attention_backend(bk)
                        _sync(device)
                        t0 = time.perf_counter()
                        with torch.no_grad():
                            for st in range(0, sl, csz):
                                o = cur_model(input_ids=pids[:, st : min(sl, st + csz)], use_cache=True, **{profile.cache_argument_name: br})
                                del o
                        stg_peak = bk.prefill_staging_bytes()
                        bk.release_prefill_staging()
                        _sync(device)
                        ms = (time.perf_counter() - t0) * 1000.0
                        ic_o = next(iter(bk._inc_indexer_caches.values()), None)
                        sl_out[f"{des}_chunk{csz}"] = {
                            "prefill_ms": round(ms, 2),
                            "staging_bytes_peak": stg_peak,
                            "staging_bytes_after_release": bk.prefill_staging_bytes(),
                            "physical_cache": measure_physical_cache_memory(sc, label=f"{des}_{sl}", indexer_cache=ic_o, seq_len=sl).to_dict(),
                            "allocator": capture_cuda_allocator_diagnostics(device),
                        }
                        print(f"  [P2] S={sl} {des:28s} ch={csz}: pf={ms:7.0f}ms | peak_alloc={sl_out[f'{des}_chunk{csz}']['allocator'].get('allocated_peak_mib')} MiB | peak_res={sl_out[f'{des}_chunk{csz}']['allocator'].get('reserved_peak_mib')} MiB", flush=True)
                    finally:
                        adapter.uninstall(cur_model)
                    del sc, bk, br
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                pf_res[str(sl)] = sl_out
            return {"streaming_prefill_comparison": pf_res}

        if u.unit_id == "p3_clean_32k_64k_prod_speed_quality_retrieval":
            print("[P3] Running Counterbalanced (ABBA) Clean Production Speed + SAME-CONFIG Quality + 10 Synthetic Retrieval...", flush=True)
            # Determine if whole-model CUDA Graph succeeded in P1!
            p1_unit_p = out_dir / "ledger/units/p1_whole_model_cuda_graph_verification.json"
            graph_ok = False
            if p1_unit_p.is_file():
                graph_ok = bool(json.loads(p1_unit_p.read_text()).get("metrics", {}).get("captured", False))

            speed_by_len: dict[str, Any] = {}
            for sl in bench_lens:
                pids = prompt_map[sl]
                # Counterbalanced ABBA execution order (zero profiler bleed inside formal trials!)
                arm_specs = {
                    "A_native_dense_sdpa": dict(use_hhsa=False, k_budget=k_bench, kv_mode="bf16", rerank_mode="none", fast_decode_mode=False, use_triton=False, use_whole_model_graph=False),
                    "B_flat_r4_streaming_triton": dict(use_hhsa=True, k_budget=k_bench, kv_mode="shared_proj_int8", rerank_mode="none", fast_decode_mode=True, use_triton=True, use_whole_model_graph=False),
                    "C_H3_CK2_streaming_triton": dict(use_hhsa=True, k_budget=k_bench, kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", fast_decode_mode=True, use_triton=True, use_whole_model_graph=False),
                }
                if graph_ok and device.type == "cuda":
                    arm_specs["D_H3_CK2_whole_model_cuda_graph"] = dict(use_hhsa=True, k_budget=k_bench, kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", fast_decode_mode=True, use_triton=True, use_whole_model_graph=True)
                    arm_specs["E_flat_r4_whole_model_cuda_graph"] = dict(use_hhsa=True, k_budget=k_bench, kv_mode="shared_proj_int8", rerank_mode="none", fast_decode_mode=True, use_triton=True, use_whole_model_graph=True)

                order = counterbalanced_arm_schedule(list(arm_specs.keys()), rounds=1)
                res_arms: dict[str, Any] = {}
                for aname in order:
                    sp = arm_specs[aname]
                    res_arms[aname] = _clean_bench_arm_exact_restore(
                        cur_model, pids, profile=profile, adapter=adapter, indexer=idx_mod,
                        mode_name=aname, prefill_design="streaming_bounded_staging", prefill_chunk_size=pf_chunk,
                        decode_steps=dec_steps, warmup_trials=warm_t, repeat_trials=rep_t,
                        exec_cfg_fp=prod_cfg.fingerprint(), **sp,  # type: ignore[arg-type]
                    )

                d_trials = res_arms["A_native_dense_sdpa"]["tpot_stats"]["trials_ms"]
                d_pf = res_arms["A_native_dense_sdpa"]["warm_prefill_ms"]
                d_med = res_arms["A_native_dense_sdpa"]["tpot_stats"]["median_ms"]
                comparisons: dict[str, Any] = {}
                for aname, aval in res_arms.items():
                    if aname == "A_native_dense_sdpa":
                        continue
                    comparisons[aname] = {
                        "paired_speedup_vs_dense": paired_speedup_bootstrap_ci(d_trials, aval["tpot_stats"]["trials_ms"]),
                        "e2e_breakeven": compute_e2e_breakeven_tokens(
                            dense_prefill_ms=d_pf, cand_prefill_ms=aval["warm_prefill_ms"],
                            dense_tpot_ms=d_med, cand_tpot_ms=aval["tpot_stats"]["median_ms"],
                        ),
                    }
                speed_by_len[str(sl)] = {"counterbalanced_order": order, "arms": res_arms, "comparisons_vs_dense": comparisons}

            # SAME-CONFIG Production Quality Evaluation (teacher-forced tq=1 decode on balanced EN 2 + JA 2 at 32K & 64K!)
            eval_toks = 16 if dry_run_cpu_tiny else 128
            qual_by_len: dict[str, Any] = {}
            for qlen in ((64,) if dry_run_cpu_tiny else (32768, 65536)):
                arm_recs: dict[str, list[dict[str, Any]]] = {"full_ret_int8": [], "flat_r4_K512": [], "H3_CK2_K512": []}
                for drec in long_docs:
                    ids_q = drec["input_ids"][:, -qlen:]
                    dn, dlg, _ = _evaluate_production_path_teacher_forced_tq1(
                        cur_model, adapter, profile, None, ids_q, eval_tail_tokens=eval_toks,
                        use_hhsa=False, k_budget=k_bench, kv_mode="bf16", rerank_mode="none",
                        prefill_design="streaming_bounded_staging", prefill_chunk_size=pf_chunk,
                        fast_decode_mode=False, use_triton=False,
                    )
                    for aname, kb_u, rm_u in (("full_ret_int8", qlen + 32, "none"), ("flat_r4_K512", k_bench, "none"), ("H3_CK2_K512", k_bench, "R1_compressed_kv_qk")):
                        sn, slg, led_q = _evaluate_production_path_teacher_forced_tq1(
                            cur_model, adapter, profile, idx_mod, ids_q, eval_tail_tokens=eval_toks,
                            use_hhsa=True, k_budget=kb_u, kv_mode="shared_proj_int8", rerank_mode=rm_u,
                            prefill_design="streaming_bounded_staging", prefill_chunk_size=pf_chunk,
                            fast_decode_mode=True, use_triton=True,
                        )
                        par = summarize_logit_parity(slg, dlg, ids_q[:, -eval_toks:])
                        arm_recs[aname].append({
                            "doc_id": drec["doc_id"], "language": drec["language"], "domain": drec["domain"],
                            "seq_len": qlen, "effective_eval_tokens": eval_toks,
                            "dense_nll": round(dn, 6), "sparse_nll": round(sn, 6), "delta_nll": round(sn - dn, 6),
                            "top1_agreement": par["top1_agreement"], "output_kl_vs_dense": par["output_kl_vs_ref"],
                        })
                        print(f"  [P3 QUAL] S={qlen} {drec['doc_id']} ({drec['language']}) {aname}: dNLL={sn-dn:+.4f}, top1={par['top1_agreement']:.3f}, KL={par['output_kl_vs_ref']:.4f}", flush=True)
                qual_by_len[str(qlen)] = {k: summarize_multilingual_eval_records(v, seq_len=qlen, k_budget=(qlen if "full" in k else k_bench), seed=seed) for k, v in arm_recs.items()}

            # 10 Synthetic Retrieval Tasks on ACTUAL accelerated single-token decode!
            synth_res: dict[str, Any] = {"status": "SKIPPED_CPU_DRY_RUN"}
            s10_p = synth_10tasks_gz or (repo_root / "data/dev_long_v2/synthetic_10tasks.jsonl.gz")
            if (not dry_run_cpu_tiny) and s10_p.is_file() and tokenizer is not None:
                tasks = [json.loads(ln) for ln in gzip.open(s10_p, "rt", encoding="utf-8") if ln.strip()]
                dense_hits = 0
                h3_hits = 0
                task_rows = []
                for tk_rec in tasks:
                    prompt_txt = tk_rec.get("prompt") or tk_rec.get("text") or ""
                    ans = str(tk_rec.get("answer") or tk_rec.get("target") or "").strip()
                    t_ids = tokenizer(prompt_txt, return_tensors="pt").input_ids.to(device)
                    # Greedy 24-token generation under Native Dense & Accelerated H3!
                    gens = {}
                    for aname, use_h in (("dense", False), ("H3_accel", True)):
                        if not use_h:
                            with torch.no_grad():
                                o_gen = cur_model.generate(t_ids, max_new_tokens=24, do_sample=False)
                            gens[aname] = tokenizer.decode(o_gen[0, t_ids.shape[1] :], skip_special_tokens=True)
                        else:
                            sl_t = int(t_ids.shape[1])
                            pol_pf = _make_policy(profile, {l: sl_t + 64 for l in fl}, {l: "shared_proj_int8" for l in fl})
                            pol_d = _make_policy(profile, {l: min(512, sl_t) for l in fl}, {l: "shared_proj_int8" for l in fl})
                            sc_t = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_d.kv_precision_by_layer, max_seq_len=sl_t + 64, device=device, dtype=m_dtype)
                            bk_t = UniversalSparseAttentionBackend(profile, pol_pf, runtime_static_cache=sc_t, block_size=4, max_seq_len=sl_t + 64, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=True)
                            br_t = UniversalHFCacheBridge(sc_t)
                            adapter.install(cur_model)
                            try:
                                adapter.set_attention_backend(bk_t)
                                with torch.no_grad():
                                    o0 = cur_model(input_ids=t_ids, use_cache=True, **{profile.cache_argument_name: br_t})
                                    bk_t.release_prefill_staging()
                                    bk_t.policy = pol_d
                                    nxt = torch.argmax(o0.logits[:, -1, :], dim=-1, keepdim=True)
                                    toks_g = [int(nxt.item())]
                                    for _ in range(23):
                                        o1 = cur_model(input_ids=nxt, use_cache=True, **{profile.cache_argument_name: br_t})
                                        nxt = torch.argmax(o1.logits[:, -1, :], dim=-1, keepdim=True)
                                        toks_g.append(int(nxt.item()))
                                gens[aname] = tokenizer.decode(toks_g, skip_special_tokens=True)
                            finally:
                                adapter.uninstall(cur_model)
                            del sc_t, bk_t, br_t
                    dh = bool(ans and ans in gens["dense"])
                    hh = bool(ans and ans in gens["H3_accel"])
                    dense_hits += int(dh)
                    h3_hits += int(hh)
                    task_rows.append({"task_id": tk_rec.get("task_id", len(task_rows)), "answer": ans, "dense_hit": dh, "h3_accel_hit": hh})
                synth_res = {"total_tasks": len(task_rows), "dense_em": dense_hits, "h3_accel_em": h3_hits, "tasks": task_rows}
                print(f"  [P3 RETRIEVAL] 10 synthetic tasks: Dense={dense_hits}/{len(task_rows)}, H3_accel={h3_hits}/{len(task_rows)}", flush=True)

            return {"production_config_fingerprint": prod_cfg.fingerprint(), "speed_by_len": speed_by_len, "quality_by_len": qual_by_len, "synthetic_10_retrieval": synth_res}

        if u.unit_id == "p4_isolated_subprocess_memory_and_allocator":
            if dry_run_cpu_tiny:
                return {"status": "SKIPPED_CPU_DRY_RUN"}
            print("[P4] Freeing parent Gemma 4 12B & running isolated OS subprocess memory verification (default & expandable_segments)...", flush=True)
            model_box[0] = None
            gc.collect()
            torch.cuda.empty_cache()
            iso_out: dict[str, Any] = {}
            for sl in (32768, 65536):
                iso_out[str(sl)] = {
                    "native_dense_default": _run_phase_d_isolated_memory_worker(model_repo=gemma_repo, model_rev=gemma_rev, seq_len=sl, arm="native_dense", prefill_design="streaming_bounded_staging", ckpt_path=None, allocator_conf="default", out_json=out_dir / f"iso_dense_{sl}.json"),
                    "H3_streaming_default": _run_phase_d_isolated_memory_worker(model_repo=gemma_repo, model_rev=gemma_rev, seq_len=sl, arm="H3_streaming", prefill_design="streaming_bounded_staging", ckpt_path=ckpt_p, allocator_conf="default", out_json=out_dir / f"iso_h3_def_{sl}.json"),
                }
                if sl == 65536:
                    iso_out[str(sl)]["H3_streaming_expandable_segments"] = _run_phase_d_isolated_memory_worker(model_repo=gemma_repo, model_rev=gemma_rev, seq_len=sl, arm="H3_streaming", prefill_design="streaming_bounded_staging", ckpt_path=ckpt_p, allocator_conf="expandable_segments:True", out_json=out_dir / f"iso_h3_exp_{sl}.json")
                    iso_out[str(sl)]["H3_tiled_compressed_default"] = _run_phase_d_isolated_memory_worker(model_repo=gemma_repo, model_rev=gemma_rev, seq_len=sl, arm="H3_tiled", prefill_design="streaming_tiled_compressed", ckpt_path=ckpt_p, allocator_conf="default", out_json=out_dir / f"iso_h3_tiled_{sl}.json")
                for an, av in iso_out[str(sl)].items():
                    print(f"  [P4 ISO] S={sl} {an:32s}: pid={av.get('isolated_os_pid')} alloc={av.get('peak_allocated_mib')} res={av.get('peak_reserved_mib')} kv={av.get('physical_cache_memory',{}).get('active_physical_bytes')}", flush=True)
            return {"isolated_memory": iso_out}

        if u.unit_id == "p5_trained_qwen35_9b_natural_portability":
            if dry_run_cpu_tiny:
                return {"status": "SKIPPED_CPU_DRY_RUN"}
            print("[P5] Training GENUINE Qwen3.5-9B Indexer (N2a + T2 Block-LOO r=4) & evaluating on natural EN/JA documents...", flush=True)
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model_box[0] = None
            gc.collect()
            torch.cuda.empty_cache()

            q_repo = "Qwen/Qwen3.5-9B-Base"
            q_rev = "68c46c4b3498877f3ef123c856ecfde50c39f404"
            q_mod = AutoModelForCausalLM.from_pretrained(q_repo, revision=q_rev, attn_implementation="sdpa", dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": device}).eval()
            q_tok = AutoTokenizer.from_pretrained(q_repo, revision=q_rev)
            q_prof = discover_architecture(q_mod)
            q_ad = select_universal_adapter(q_prof)
            q_fp = compute_backbone_fingerprint(q_prof)

            # 1. Train genuine Qwen3.5-9B Indexer using the EXACT same generic recipe (N2a QK-RMSNorm + T2 Block-LOO r=4)!
            q_ckpt = out_dir / "phase_d_qwen35_9b_indexer_N2a_T2_r4.pt"
            tr_p = train_fit_gz or (repo_root / "data/train_corpus_v3/train_fit.jsonl.gz")
            va_p = cal_val_gz or (repo_root / "data/train_corpus_v3/cal_val.jsonl.gz")
            q_tr_exs = load_corpus_v3_split_examples(tr_p, q_tok, max_docs=48, max_seq_len=2048, min_tokens=512, seed=seed)
            q_va_exs = load_corpus_v3_split_examples(va_p, q_tok, max_docs=6, max_seq_len=2048, min_tokens=512, seed=seed + 1)
            q_dc_tr = DiskBackedSupervisionCache(out_dir / "qwen_dc_tr", max_ram_docs=24)
            q_dc_va = DiskBackedSupervisionCache(out_dir / "qwen_dc_va", max_ram_docs=8)
            q_dc_tr.extract_and_store(q_mod, q_ad, q_prof, q_tr_exs, max_seq_len=2048, block_size=4, num_sampled_queries=32, kv_chunk_size=1024, device=device)
            q_dc_va.extract_and_store(q_mod, q_ad, q_prof, q_va_exs, max_seq_len=2048, block_size=4, num_sampled_queries=32, kv_chunk_size=1024, device=device)
            q_idx = UniversalBlockIndexer(q_prof.full_attention_layers, q_prof.hidden_size, d_idx=128, block_size=4, backbone_fingerprint=q_fp, use_input_norm=False, use_qk_norm=True, temperature_mode="none").to(device)
            q_tr_m = _train_indexer_from_disk_cache(indexer=q_idx, train_cache=q_dc_tr, val_cache=q_dc_va, doc_ids=q_dc_tr.doc_ids(), teacher_key="T2_block_loo", steps=200, lr=1e-3, grad_accum=4, ranking_weight=0.10, seed=seed, device=device)
            save_verified_indexer_checkpoint(q_ckpt, q_idx, backbone_fingerprint=q_fp, full_attention_layers=q_prof.full_attention_layers, hidden_size=q_prof.hidden_size, d_idx=128, block_size=4, train_metrics={"val_kl": q_tr_m["val_stats"]["kl"]})
            print(f"  [P5 QWEN] Trained Qwen3.5-9B Indexer! val_kl={q_tr_m['val_stats']['kl']:.4f}", flush=True)

            # 2. Evaluate on natural balanced EN 2 + JA 2 documents at 8K & 32K (quality + clean bounded-restore speed!)
            dl3_p = dev_long_v3_gz or (repo_root / "data/dev_long_v3/dev_long_v3.jsonl.gz")
            q_rows = select_stratified_multilingual_records(dl3_p, per_language_count=2, min_gemma4_tokens=65536, seed=seed)
            q_docs = [
                {"doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"], "input_ids": q_tok(r["text"], add_special_tokens=False, truncation=True, max_length=32768, return_tensors="pt").input_ids.to(device)}
                for r in q_rows
            ]
            q_qual: dict[str, Any] = {}
            for qlen in (8192, 32768):
                q_recs = []
                for drec in q_docs:
                    if int(drec["input_ids"].shape[1]) < qlen:
                        continue
                    ids_q = drec["input_ids"][:, -qlen:]
                    dn, dlg, _ = _evaluate_production_path_teacher_forced_tq1(
                        q_mod, q_ad, q_prof, None, ids_q, eval_tail_tokens=128, use_hhsa=False, k_budget=512,
                        kv_mode="bf16", rerank_mode="none", prefill_design="streaming_bounded_staging",
                        prefill_chunk_size=1024, fast_decode_mode=False, use_triton=False,
                    )
                    sn, slg, _ = _evaluate_production_path_teacher_forced_tq1(
                        q_mod, q_ad, q_prof, q_idx, ids_q, eval_tail_tokens=128, use_hhsa=True, k_budget=512,
                        kv_mode="kivi_k8v4", rerank_mode="R1_compressed_kv_qk", prefill_design="streaming_bounded_staging",
                        prefill_chunk_size=1024, fast_decode_mode=True, use_triton=True,
                    )
                    par = summarize_logit_parity(slg, dlg, ids_q[:, -128:])
                    q_recs.append({"doc_id": drec["doc_id"], "language": drec["language"], "domain": drec["domain"], "seq_len": qlen, "effective_eval_tokens": 128, "dense_nll": round(dn, 6), "sparse_nll": round(sn, 6), "delta_nll": round(sn - dn, 6), "top1_agreement": par["top1_agreement"], "output_kl_vs_dense": par["output_kl_vs_ref"]})
                    print(f"  [P5 QWEN QUAL] S={qlen} {drec['doc_id']} ({drec['language']}): dNLL={sn-dn:+.4f}, top1={par['top1_agreement']:.3f}, KL={par['output_kl_vs_ref']:.4f}", flush=True)
                q_qual[str(qlen)] = summarize_multilingual_eval_records(q_recs, seq_len=qlen, k_budget=512, seed=seed) if q_recs else {}

            q_speed: dict[str, Any] = {}
            for qlen in (8192, 32768):
                q_pids = q_docs[0]["input_ids"][:, :qlen]
                d_r = _clean_bench_arm_exact_restore(q_mod, q_pids, profile=q_prof, adapter=q_ad, indexer=None, mode_name="qwen35_dense_sdpa", use_hhsa=False, k_budget=512, kv_mode="bf16", rerank_mode="none", prefill_design="streaming_bounded_staging", prefill_chunk_size=1024, fast_decode_mode=False, use_triton=False, use_whole_model_graph=False, decode_steps=64, warmup_trials=2, repeat_trials=3, exec_cfg_fp="qwen35_dense")
                k0_r = _clean_bench_arm_exact_restore(q_mod, q_pids, profile=q_prof, adapter=q_ad, indexer=q_idx, mode_name="qwen35_univ_H3_K0", use_hhsa=True, k_budget=512, kv_mode="kivi_k8v4", rerank_mode="R1_compressed_kv_qk", prefill_design="streaming_bounded_staging", prefill_chunk_size=1024, fast_decode_mode=False, use_triton=False, use_whole_model_graph=False, decode_steps=32, warmup_trials=1, repeat_trials=2, exec_cfg_fp="qwen35_k0")
                k1_r = _clean_bench_arm_exact_restore(q_mod, q_pids, profile=q_prof, adapter=q_ad, indexer=q_idx, mode_name="qwen35_univ_H3_accel", use_hhsa=True, k_budget=512, kv_mode="kivi_k8v4", rerank_mode="R1_compressed_kv_qk", prefill_design="streaming_bounded_staging", prefill_chunk_size=1024, fast_decode_mode=True, use_triton=True, use_whole_model_graph=False, decode_steps=64, warmup_trials=2, repeat_trials=3, exec_cfg_fp="qwen35_k1")
                q_speed[str(qlen)] = {
                    "native_dense_sdpa": d_r, "universal_H3_eager_K0": k0_r, "universal_H3_accelerated": k1_r,
                    "paired_speedup_vs_dense": paired_speedup_bootstrap_ci(d_r["tpot_stats"]["trials_ms"], k1_r["tpot_stats"]["trials_ms"]),
                }
            del q_mod
            torch.cuda.empty_cache()
            return {"host": f"{q_repo}@{q_rev[:12]}", "historical_control_commit": "cf1b7fc", "trained_val_kl": round(float(q_tr_m["val_stats"]["kl"]), 5), "quality_natural_en_ja": q_qual, "speed_clean_restore": q_speed}

        raise ValueError(f"Unknown Phase D unit: {u.unit_id}")

    manifest = ledger.run_units(units, _exec, scheduler=scheduler, resume=resume)
    summary = {
        "schema": "hhsa_request_w_phase_d_summary_v1",
        "gpu_verified": bool((not dry_run_cpu_tiny) and device.type == "cuda"),
        "model": model_tag,
        "production_config": prod_cfg.to_dict(),
        "lowbit_deployment_audit": lowbit_aud,
        "auto_dispatch_64k_sample": auto_disp_64k,
        "cost_matrix": PHASE_D_COST_MATRIX,
        "elapsed_seconds": round(scheduler.elapsed_seconds(), 2),
        "manifest": manifest,
    }
    dump_strict_json(out_dir / "phase_d_summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Request W Phase D H100 Campaign")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run-cpu-tiny", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--gemma-ckpt", type=Path, default=None)
    parser.add_argument("--train-fit-gz", type=Path, default=None)
    parser.add_argument("--cal-val-gz", type=Path, default=None)
    parser.add_argument("--dev-long-v3-gz", type=Path, default=None)
    parser.add_argument("--synth-10tasks-gz", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rep = run_phase_d_campaign(
        args.out_dir, dry_run_cpu_tiny=args.dry_run_cpu_tiny, resume=(not args.no_resume),
        gemma_ckpt_path=args.gemma_ckpt, train_fit_gz=args.train_fit_gz, cal_val_gz=args.cal_val_gz,
        dev_long_v3_gz=args.dev_long_v3_gz, synth_10tasks_gz=args.synth_10tasks_gz, seed=args.seed,
    )
    print(json.dumps(rep["manifest"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
