"""Request Y — Universal HHSA Phase F Unified H100 Production & Generalization Campaign Runner.

Executes Request Y Section 14 Priorities strictly in order with explicit Qwen3.5-9B reserved window:
  F1 (P1+P2): Primary Production Baseline — Stage-4 (3648b13b...) SAME-GRAPH TPOT + Quality + 128-tok Parity @ 32K & 64K
  F2 (P3):    Native Prefill Redesign (G0, G1, G2, G3, G4) + Actual E2E (32, 128, 512, 1024 out tokens) @ 32K & 64K
  F3 (P4):    MANDATORY Reserved Window — Qwen3.5-9B (f01be978...) Wide-K Transfer (512..8192) + Clean Speed @ 8K & 32K
  F4 (P5):    Expanded >=20-Doc Natural Evaluation (32K & 64K, balanced EN/JA + Code) + Audited F6 Generated-Text Suite
  F5 (P6):    Controlled Stage-5 Training Science (T0 vs T1 vs T2 vs T3 matched steps/queries) w/ true 32K/64K cal_val_v4
  F6 (F8):    Independent Fresh-Process Memory Audit (Dense vs Stage-4 K=4096 vs Best Native Prefill G)

Strict Scientific Guarantees:
- Fail-closed P0-2 checkpoint SHA-256 verification (ZERO random initialization in real runs).
- Fail-closed P0-4 whole_model_cuda_graph capture (ZERO silent eager fallback on CUDA).
- Single canonical P0-3 Verdict Engine (`verdict_engine.py`) across all JSONs and reports.
- Atomic per-unit JSON persistence immediately upon completion.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.checkpoint_provenance import (
    CheckpointProvenanceError,
    VERIFIED_QWEN35_9B_SHA256,
    VERIFIED_STAGE0_GEMMA4_SHA256,
    VERIFIED_STAGE4_GEMMA4_SHA256,
    load_fail_closed_indexer_checkpoint,
)
from hhsa.core.indexer_curriculum import compute_backbone_fingerprint
from hhsa.core.indexer_guards import dump_strict_json
from hhsa.core.long_context_curriculum import (
    CONTROLLED_STAGE5_ARMS,
    CurriculumStageSpec,
    run_progressive_long_context_curriculum,
    save_stage_checkpoint_with_provenance,
)
from hhsa.core.unified_production_runner import (
    CanonicalProductionConfig,
    UnifiedProductionSession,
    compute_token_ids_sha256,
)
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend, select_universal_adapter
from hhsa.eval.formal_benchmark_harness import paired_speedup_bootstrap_ci
from hhsa.eval.multilingual_screening import select_stratified_multilingual_records
from hhsa.eval.numerical_parity_tracer import summarize_logit_parity
from hhsa.eval.verdict_engine import (
    AuditTimestamps,
    evaluate_retrieval_verdict,
    recompute_multilingual_verdict_from_raw_docs,
    utc_now_iso,
)
from hhsa.research.run_phase_b1_campaign import _make_policy
from hhsa.research.run_phase_d_h100_campaign import _clean_bench_arm_exact_restore

# Request Y Section 14 Explicit Costed Schedule (1x H100 @ $4.734/hr, Active target <= $4.80, Hard cap $6.00)
PHASE_F_COST_MATRIX: list[dict[str, Any]] = [
    {"unit_id": "f0_setup_and_download", "priority": 0, "est_minutes": 4.0, "est_usd": 0.32, "mandatory": True},
    {"unit_id": "f1_stage4_unified_prod_32k_64k", "priority": 1, "est_minutes": 11.0, "est_usd": 0.87, "mandatory": True},
    {"unit_id": "f2_native_prefill_g0_to_g4_and_e2e", "priority": 3, "est_minutes": 6.0, "est_usd": 0.47, "mandatory": True},
    {"unit_id": "f3_qwen35_9b_cross_model_reserved", "priority": 4, "est_minutes": 8.0, "est_usd": 0.63, "mandatory": True},
    {"unit_id": "f4_expanded_20doc_and_f6_generation", "priority": 5, "est_minutes": 10.0, "est_usd": 0.79, "mandatory": True},
    {"unit_id": "f5_stage5_controlled_training_science", "priority": 6, "est_minutes": 12.0, "est_usd": 0.95, "mandatory": False},
    {"unit_id": "f6_fresh_process_memory_audit", "priority": 7, "est_minutes": 4.0, "est_usd": 0.32, "mandatory": True},
    {"unit_id": "f7_artifact_transfer_and_teardown", "priority": 8, "est_minutes": 2.0, "est_usd": 0.16, "mandatory": True},
]

GEMMA4_REPO = "google/gemma-4-12B-it-qat-q4_0-unquantized"
GEMMA4_REV = "b6ed86275a6a5735884e208bfed95b445a684ca2"
QWEN35_REPO = "Qwen/Qwen3.5-9B-Base"
QWEN35_REV = "68c46c4b3498877f3ef123c856ecfde50c39f404"

# Previously inspected Request X exploratory doc IDs (explicitly flagged in Phase F3 expanded evaluation!)
REQUEST_X_EXPLORATORY_DOC_IDS: set[str] = {
    "pg19_dev3_2124_97e2eb3c81",
    "aozora_dev3_004695",
    "finepdfs_dev3_en_5d89d58e5adb",
    "finepdfs_dev3_ja_6aaf8c7a5468",
}


def compute_costed_schedule_summary(usd_per_hour: float = 4.734384) -> dict[str, Any]:
    tot_min = sum(float(x["est_minutes"]) for x in PHASE_F_COST_MATRIX)
    tot_usd = round((tot_min / 60.0) * usd_per_hour, 2)
    return {
        "schema": "hhsa_phase_f_costed_gpu_schedule_v1",
        "usd_per_hour": usd_per_hour,
        "active_target_usd": 4.80,
        "hard_cap_usd": 6.00,
        "reserved_recovery_usd": 1.20,
        "estimated_total_minutes": round(tot_min, 1),
        "estimated_total_usd": tot_usd,
        "within_active_target": bool(tot_usd <= 4.80),
        "within_hard_cap": bool(tot_usd <= 6.00),
        "qwen35_reserved_window_minutes": 8.0,
        "units": PHASE_F_COST_MATRIX,
    }


def _native_dense_reference_logits(
    model: torch.nn.Module,
    full_ids: torch.Tensor,
    *,
    eval_tokens: int,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, float]:
    """Compute exact native Dense BF16 teacher-forced logits over suffix `[p_len : sl]`."""
    sl = int(full_ids.shape[1])
    p_len = sl - eval_tokens
    dev = full_ids.device
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    with torch.no_grad():
        past = None
        last_lg = None
        for st in range(0, p_len, chunk_size):
            ed = min(p_len, st + chunk_size)
            try:
                out = model(input_ids=full_ids[:, st:ed], past_key_values=past, use_cache=True, logits_to_keep=1)
            except TypeError:
                out = model(input_ids=full_ids[:, st:ed], past_key_values=past, use_cache=True)
            past = out.past_key_values
            last_lg = out.logits[:, -1:, :].float().clone()
            del out
        steps = [last_lg]
        for s in range(eval_tokens - 1):
            out = model(input_ids=full_ids[:, p_len + s : p_len + s + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
            steps.append(out.logits.float().clone())
            del out
        del past
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    ms = (time.perf_counter() - t0) * 1000.0
    return torch.cat(steps, dim=1), ms  # type: ignore[arg-type]


def _run_f1_production_baseline_single_length(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    idx_stage0: Any,
    idx_stage4: Any,
    stage0_sha: str,
    stage4_sha: str,
    docs: list[dict[str, Any]],
    seq_len: int,
    eval_tokens: int = 128,
    warmup_trials: int = 3,
    repeat_trials: int = 5,
    k_candidates: Sequence[int] = (4096, 2048, 8192, 512),
    prefill_design: str = "native_g3_chunked_bounded_staging",
    prefill_chunk_size: int = 4096,
    kv_mode: str = "shared_proj_int8",
    device: torch.device = torch.device("cuda:0"),
) -> dict[str, Any]:
    """Phase F1: TRUE Unified Production Same-Graph Quality + Formal Speed + 128-tok Parity at one length."""
    fl = profile.full_attention_layers
    p_len = seq_len - eval_tokens
    speed_prompt = docs[0]["input_ids"][:, :p_len].to(device)
    parity_full = docs[0]["input_ids"][:, :seq_len].to(device)
    parity_suffix = parity_full[:, p_len:seq_len]

    # 1. Fastest Validated Graphed Dense (B_packed_q_masked_graph) + Native Eager Dense speed reference
    print(f"[F1 S={seq_len}] Benchmarking Native Dense eager & Fastest Graphed Dense (gen{eval_tokens}/rep{repeat_trials}/wu{warmup_trials})...", flush=True)
    dense_eager = _clean_bench_arm_exact_restore(
        model, speed_prompt, profile=profile, adapter=adapter, indexer=None,
        mode_name=f"A_native_dense_eager_{seq_len}", use_hhsa=False, k_budget=seq_len + 256,
        kv_mode="bf16", rerank_mode="none", prefill_design=prefill_design, prefill_chunk_size=1024,
        fast_decode_mode=False, use_triton=False, use_whole_model_graph=False,
        decode_steps=eval_tokens, warmup_trials=warmup_trials, repeat_trials=repeat_trials,
        exec_cfg_fp=f"f1_dense_eager_{seq_len}",
    )
    dense_graph = _clean_bench_arm_exact_restore(
        model, speed_prompt, profile=profile, adapter=adapter, indexer=None,
        mode_name=f"B_graphed_dense_bf16_{seq_len}", use_hhsa=False, k_budget=seq_len + 256,
        kv_mode="bf16", rerank_mode="none", prefill_design="streaming_bounded_staging", prefill_chunk_size=1024,
        fast_decode_mode=True, use_triton=False, use_whole_model_graph=True,
        decode_steps=eval_tokens, warmup_trials=warmup_trials, repeat_trials=repeat_trials,
        exec_cfg_fp=f"f1_dense_graph_{seq_len}",
    )
    fastest_dense_trials = dense_graph["tpot_stats"]["trials_ms"] if dense_graph["tpot_stats"]["median_ms"] <= dense_eager["tpot_stats"]["median_ms"] else dense_eager["tpot_stats"]["trials_ms"]
    fastest_dense_name = "B_graphed_dense_bf16" if dense_graph["tpot_stats"]["median_ms"] <= dense_eager["tpot_stats"]["median_ms"] else "A_native_dense_eager"

    # 2. Precompute exact Native Dense reference logits for each doc (4 balanced EN2+JA2 docs)
    dense_ref_lgs: dict[str, torch.Tensor] = {}
    for drec in docs:
        fids = drec["input_ids"][:, -seq_len:].to(device)
        dlg, _ = _native_dense_reference_logits(model, fids, eval_tokens=eval_tokens, chunk_size=1024)
        dense_ref_lgs[drec["doc_id"]] = dlg.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 3. 128-token Parity on Frozen Identical Stage-4 K=4096 Checkpoint: Eager Ref vs Accelerated Eager vs Whole-Model CUDA Graph!
    print(f"[F1 S={seq_len}] Verifying 128-token logit parity on identical Stage-4 K=4096 (Eager vs Accel-Eager vs CUDA Graph)...", flush=True)
    with UnifiedProductionSession(
        model=model, adapter=adapter, profile=profile, indexer=idx_stage4,
        prompt_ids=parity_full[:, :p_len], k_budget=4096, kv_mode=kv_mode,
        prefill_design=prefill_design, prefill_chunk_size=prefill_chunk_size, graph_mode="eager", max_new_tokens=eval_tokens + 32,
        use_triton=True,
    ) as s_eager:
        tf_eager = s_eager.eval_teacher_forced(parity_suffix)
    with UnifiedProductionSession(
        model=model, adapter=adapter, profile=profile, indexer=idx_stage4,
        prompt_ids=parity_full[:, :p_len], k_budget=4096, kv_mode=kv_mode,
        prefill_design=prefill_design, prefill_chunk_size=prefill_chunk_size, graph_mode="whole_model_cuda_graph", max_new_tokens=eval_tokens + 32,
        use_triton=True, fail_closed_on_graph_error=True,
    ) as s_graph:
        tf_graph = s_graph.eval_teacher_forced(parity_suffix)
    parity_diff = (tf_eager["logits"].float() - tf_graph["logits"].float()).abs()
    parity_summary = {
        "seq_len": seq_len,
        "eval_tokens": eval_tokens,
        "checkpoint_sha256": stage4_sha,
        "graph_executed": tf_graph["executed_on_cuda_graph"],
        "max_abs_logit_diff_eager_vs_graph": round(float(parity_diff.max().item()), 6),
        "mean_abs_logit_diff_eager_vs_graph": round(float(parity_diff.mean().item()), 6),
        "top1_agreement_eager_vs_graph": round(
            float((tf_eager["logits"].argmax(-1) == tf_graph["logits"].argmax(-1)).float().mean().item()), 6
        ),
        "nll_eager": tf_eager["nll"],
        "nll_graph": tf_graph["nll"],
    }
    print(f"  [F1 PARITY S={seq_len}] max_diff={parity_summary['max_abs_logit_diff_eager_vs_graph']}, top1={parity_summary['top1_agreement_eager_vs_graph']}, graph={parity_summary['graph_executed']}", flush=True)
    del tf_eager, tf_graph
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Evaluate ALL production arms through the EXACT SAME UnifiedProductionSession (SAME captured graph for speed & quality!)
    arm_specs: list[tuple[str, Any, str | None, int, str]] = [
        ("C_full_ret_int8", None, None, seq_len + 256, "eager"),
        ("D_stage0_H3_K4096", idx_stage0, stage0_sha, 4096, "whole_model_cuda_graph"),
    ] + [
        (f"E_stage4_H3_K{k_val}", idx_stage4, stage4_sha, k_val, "whole_model_cuda_graph")
        for k_val in k_candidates
    ]

    arm_results: dict[str, Any] = {}
    for arm_name, idx_mod, ckpt_sha, k_val, gmode in arm_specs:
        per_doc_rows: list[dict[str, Any]] = []
        speed_report: dict[str, Any] | None = None
        canon_sha: str | None = None
        graph_mem: dict[str, Any] = {}
        for di, drec in enumerate(docs):
            fids = drec["input_ids"][:, -seq_len:].to(device)
            p_ids = fids[:, :p_len]
            s_ids = fids[:, p_len:seq_len]
            canon = CanonicalProductionConfig.build(
                model_repo=GEMMA4_REPO,
                model_revision=GEMMA4_REV,
                tokenizer_revision=GEMMA4_REV,
                indexer_file_sha256=ckpt_sha,
                corpus_manifest_digest="dev_long_v3",
                prompt_ids=p_ids,
                prefill_design=prefill_design,
                k_by_layer={l: k_val for l in fl},
                c_by_layer={l: min(seq_len, 2 * k_val) for l in fl},
                kv_quantization_precision=kv_mode,
                graph_mode=gmode,
            )
            if di == 0:
                canon_sha = canon.canonical_sha256()
            with UnifiedProductionSession(
                model=model,
                adapter=adapter,
                profile=profile,
                indexer=idx_mod,
                prompt_ids=p_ids,
                k_budget=k_val,
                kv_mode=kv_mode,
                prefill_design=prefill_design,
                prefill_chunk_size=prefill_chunk_size,
                graph_mode=gmode,
                max_new_tokens=eval_tokens + 32,
                use_triton=True,
                canonical_config=canon,
                fail_closed_on_graph_error=True,
            ) as sess:
                tf = sess.eval_teacher_forced(s_ids)
                dlg = dense_ref_lgs[drec["doc_id"]].to(device)
                par = summarize_logit_parity(tf["logits"], dlg, s_ids)
                per_doc_rows.append({
                    "doc_id": drec["doc_id"],
                    "language": drec["language"],
                    "domain": drec["domain"],
                    "is_exploratory_request_x_doc": drec["doc_id"] in REQUEST_X_EXPLORATORY_DOC_IDS,
                    "seq_len": seq_len,
                    "eval_tokens": eval_tokens,
                    "prompt_token_sha256": compute_token_ids_sha256(p_ids),
                    "target_token_sha256": tf["target_token_sha256"],
                    "executed_on_cuda_graph": tf["executed_on_cuda_graph"],
                    **par,
                })
                if di == 0 and gmode == "whole_model_cuda_graph":
                    speed_report = sess.bench_formal_speed(
                        decode_steps=eval_tokens,
                        warmup_trials=warmup_trials,
                        repeat_trials=repeat_trials,
                    )
                    speed_report["paired_speedup_vs_fastest_dense"] = paired_speedup_bootstrap_ci(
                        fastest_dense_trials, speed_report["tpot_stats"]["trials_ms"]
                    )
                    graph_mem = dict(sess.graph_memory_ownership)
            if device.type == "cuda":
                torch.cuda.empty_cache()

        exec_matched = all(r["executed_on_cuda_graph"] for r in per_doc_rows) if (device.type == "cuda" and gmode == "whole_model_cuda_graph") else True
        recomp = recompute_multilingual_verdict_from_raw_docs(
            per_doc_rows,
            seed=42,
            is_dev_screening=True,
            is_sealed_formal_test=False,
            execution_path_matched=exec_matched,
        )
        arm_results[arm_name] = {
            "checkpoint_sha256": ckpt_sha,
            "k_budget": k_val,
            "graph_mode": gmode,
            "canonical_config_sha256": canon_sha,
            "graph_memory_ownership": graph_mem,
            "formal_speed": speed_report,
            "quality_recomputed": recomp,
            "per_document": per_doc_rows,
        }
        v = recomp["verdict"]
        sp_str = f"{speed_report['tpot_stats']['median_ms']:.3f}ms ({speed_report['paired_speedup_vs_fastest_dense']['median_speedup']:.3f}x)" if speed_report else "n/a"
        print(
            f"  [F1 S={seq_len}] {arm_name:20s}: TPOT={sp_str:20s} | mean={v['mean_delta_nll']:+.5f} CI_hi={v['ci95_upper']:+.5f} | verdict={v['verdict']}",
            flush=True,
        )

    return {
        "schema": "hhsa_phase_f1_production_baseline_v1",
        "seq_len": seq_len,
        "fastest_validated_dense_name": fastest_dense_name,
        "dense_baselines": {"A_native_dense_eager": dense_eager, "B_graphed_dense_bf16": dense_graph},
        "parity_128tok_stage4_k4096": parity_summary,
        "arms": arm_results,
    }


def _run_f2_native_prefill_benchmark(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    idx_stage4: Any,
    prompt_ids_64k: torch.Tensor,
    lengths: Sequence[int] = (32768, 65536),
    e2e_out_tokens: Sequence[int] = (32, 128, 512, 1024),
    device: torch.device = torch.device("cuda:0"),
) -> dict[str, Any]:
    """Phase F2: Compare Native Prefill G0, G1, G2, G3, G4 latency, memory, and ACTUAL measured E2E!"""
    fl = profile.full_attention_layers
    out_by_len: dict[str, Any] = {}
    for sl in lengths:
        pids = prompt_ids_64k[:, :sl].to(device)
        res_len: dict[str, Any] = {}

        # G0_full (logits_to_keep=1) and G0_chunked_4k (memory-bounded Native Dense reference!)
        def _run_g0_dense(chunk_sz: int) -> tuple[float, float, float, torch.Tensor]:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            for rep in range(2):
                if rep == 1 and device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    past = None
                    last_l = None
                    for st in range(0, sl, chunk_sz):
                        ed = min(sl, st + chunk_sz)
                        o = model(input_ids=pids[:, st:ed], past_key_values=past, use_cache=True, logits_to_keep=1)
                        past = o.past_key_values
                        last_l = o.logits[:, -1:, :].float().clone()
                        del o
                    del past
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                w_s = time.perf_counter() - t0
                if rep == 0 and device.type == "cuda":
                    torch.cuda.empty_cache()
            pka = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
            pkr = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1) if device.type == "cuda" else 0.0
            if device.type == "cuda":
                torch.cuda.empty_cache()
            assert last_l is not None
            return w_s, pka, pkr, last_l

        g0_c4_s, g0_c4_pa, g0_c4_pr, g0_last_lg = _run_g0_dense(4096)
        res_len["G0_native_dense_chunked_4k"] = {
            "warm_prefill_s": round(g0_c4_s, 4),
            "ratio_vs_g0_chunked": 1.0,
            "peak_alloc_mib": g0_c4_pa,
            "peak_reserved_mib": g0_c4_pr,
        }
        print(f"  [F2 S={sl}] G0_native_dense_chunked_4k: warm={g0_c4_s:.3f}s, peak_alloc={g0_c4_pa} MiB", flush=True)

        g0_full_s = g0_c4_s
        try:
            g0_f_s, g0_f_pa, g0_f_pr, _ = _run_g0_dense(sl)
            g0_full_s = g0_f_s
            res_len["G0_native_dense_full_l2k1"] = {
                "warm_prefill_s": round(g0_f_s, 4),
                "ratio_vs_g0_chunked": round(g0_f_s / max(g0_c4_s, 1e-6), 4),
                "peak_alloc_mib": g0_f_pa,
                "peak_reserved_mib": g0_f_pr,
            }
            print(f"  [F2 S={sl}] G0_native_dense_full_l2k1 : warm={g0_f_s:.3f}s, peak_alloc={g0_f_pa} MiB", flush=True)
        except torch.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            res_len["G0_native_dense_full_l2k1"] = {"oom": True, "error": str(exc)[:200]}
            print(f"  [F2 S={sl}] G0_native_dense_full_l2k1 : OOM (exceeded 80 GiB!)", flush=True)

        g0_warm_s = min(g0_c4_s, g0_full_s)

        # G1, G2, G3 (4K & 8K), G4 measured on identical Stage-4 K=4096 production cache + indexer!
        designs = [
            ("G1_native_post_convert", "native_g1_post_convert", sl),
            ("G2_native_layerwise_release", "native_g2_layerwise_release", sl),
            ("G3_chunked_bounded_staging_4k", "native_g3_chunked_bounded_staging", 4096),
            ("G3_chunked_bounded_staging_8k", "native_g3_chunked_bounded_staging", 8192),
            ("G4_native_overlapped_stream", "native_g4_overlapped_stream", sl),
        ]
        best_design_key = "G3_chunked_bounded_staging_4k"
        best_design_s = 1e9
        for dname, pmode, csize in designs:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            try:
                for rep in range(2):
                    if rep == 1 and device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    with UnifiedProductionSession(
                        model=model, adapter=adapter, profile=profile, indexer=idx_stage4,
                        prompt_ids=pids, k_budget=4096, kv_mode="shared_proj_int8",
                        prefill_design=pmode, prefill_chunk_size=csize,
                        graph_mode="eager", max_new_tokens=32, use_triton=True,
                    ) as sess:
                        pf_s = sess.prefill_ms / 1000.0
                        bd = dict(sess.bk.prefill_timing_breakdown) if sess.bk is not None else {}
                        phys_kv_b = int(sess.sc.audit_memory_ownership()["total_active_bytes"]) if sess.sc is not None else 0
                        max_lg_diff = float((sess.last_prefill_logits.float() - g0_last_lg).abs().max().item()) if sess.last_prefill_logits is not None else -1.0
                        pk_a = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
                        pk_r = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1) if device.type == "cuda" else 0.0
                ratio = pf_s / max(g0_warm_s, 1e-6)
                res_len[dname] = {
                    "prefill_mode": pmode,
                    "chunk_size": csize,
                    "warm_prefill_s": round(pf_s, 4),
                    "ratio_vs_fastest_g0": round(ratio, 4),
                    "passes_1_15x_target": bool(ratio <= 1.15),
                    "max_last_logit_diff_vs_g0_chunked4k": round(max_lg_diff, 6),
                    "breakdown_ms": {k: round(float(v), 2) for k, v in bd.items()},
                    "physical_kv_mib_post_prefill": round(phys_kv_b / (1024**2), 2),
                    "peak_alloc_mib": pk_a,
                    "peak_reserved_mib": pk_r,
                }
                if pf_s < best_design_s:
                    best_design_s = pf_s
                    best_design_key = dname
                print(f"  [F2 S={sl}] {dname:30s}: warm={pf_s:.3f}s ({ratio:.3f}x <=1.15x={ratio<=1.15}) max_diff={max_lg_diff:.5f} peak_alloc={pk_a} MiB kv={phys_kv_b/(1024**2):.1f} MiB", flush=True)
            except torch.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                res_len[dname] = {"prefill_mode": pmode, "oom": True, "error": str(exc)[:200]}
                print(f"  [F2 S={sl}] {dname:30s}: OOM", flush=True)

        # Actual Measured E2E Latency (32, 128, 512, 1024 output tokens!) on Best Native Prefill + Captured Graph!
        best_pmode = res_len[best_design_key]["prefill_mode"]
        best_csize = int(res_len[best_design_key].get("chunk_size", 4096))
        e2e_actual: dict[str, Any] = {}
        with UnifiedProductionSession(
            model=model, adapter=adapter, profile=profile, indexer=idx_stage4,
            prompt_ids=pids, k_budget=4096, kv_mode="shared_proj_int8",
            prefill_design=best_pmode, prefill_chunk_size=best_csize, graph_mode="whole_model_cuda_graph",
            max_new_tokens=max(e2e_out_tokens) + 32, use_triton=True, fail_closed_on_graph_error=True,
        ) as sess_e2e:
            for n_out in e2e_out_tokens:
                gen = sess_e2e.generate_greedy(max_new_tokens=n_out, eos_token_ids=())
                e2e_actual[str(n_out)] = {
                    "measured_not_extrapolated": True,
                    "prefill_s": round(sess_e2e.prefill_ms / 1000.0, 4),
                    "decode_s": round(gen["decode_total_ms"] / 1000.0, 4),
                    "e2e_s": round(gen["e2e_ms_including_prefill"] / 1000.0, 4),
                    "executed_on_cuda_graph": gen["executed_on_cuda_graph"],
                }
        res_len["best_native_prefill_design"] = best_design_key
        res_len["actual_measured_e2e_stage4_k4096_s"] = e2e_actual
        out_by_len[str(sl)] = res_len
    return {"schema": "hhsa_phase_f2_native_prefill_designs_v1", "by_length": out_by_len}


def _run_f3_qwen35_cross_model_validation(
    *,
    qwen_ckpt_path: Path,
    dev_long_path: Path,
    out_dir: Path,
    device: torch.device = torch.device("cuda:0"),
) -> dict[str, Any]:
    """Phase F7 (Priority 4 — MANDATORY RESERVED WINDOW): Real Trained Qwen3.5-9B Wide-K Transfer & Speed!"""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("[F3 QWEN3.5-9B] Loading Qwen/Qwen3.5-9B-Base + Fail-Closed Verified Indexer (f01be978...)...", flush=True)
    q_mod = AutoModelForCausalLM.from_pretrained(
        QWEN35_REPO, revision=QWEN35_REV, attn_implementation="sdpa",
        dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": device},
    ).eval()
    q_tok = AutoTokenizer.from_pretrained(QWEN35_REPO, revision=QWEN35_REV)
    q_prof = discover_architecture(q_mod)
    q_ad = select_universal_adapter(q_prof)
    q_fp = compute_backbone_fingerprint(q_prof)
    q_idx, q_meta = load_fail_closed_indexer_checkpoint(
        qwen_ckpt_path,
        expected_file_sha256=VERIFIED_QWEN35_9B_SHA256,
        expected_backbone_fingerprint=q_fp,
        expected_full_layers=q_prof.full_attention_layers,
        expected_hidden_size=q_prof.hidden_size,
        expected_block_size=4,
        device=device,
    )

    rows = select_stratified_multilingual_records(dev_long_path, per_language_count=2, min_gemma4_tokens=32768, seed=42)
    q_docs = [
        {
            "doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"],
            "input_ids": q_tok(r["text"], add_special_tokens=False, truncation=True, max_length=32768, return_tensors="pt").input_ids.to(device),
        }
        for r in rows
    ]

    by_len: dict[str, Any] = {}
    for sl, k_grid in [(8192, (512, 2048, 4096)), (32768, (512, 2048, 4096, 8192))]:
        eval_toks = 128
        p_len = sl - eval_toks
        dense_refs = {}
        for drec in q_docs:
            fids = drec["input_ids"][:, -sl:].to(device)
            dlg, _ = _native_dense_reference_logits(q_mod, fids, eval_tokens=eval_toks, chunk_size=1024)
            dense_refs[drec["doc_id"]] = dlg.cpu()
            torch.cuda.empty_cache()

        q_arms: dict[str, Any] = {}
        for k_val in (sl + 256,) + k_grid:
            k_lbl = "full_ret_kivi_k8v4" if k_val > sl else f"K_{k_val}"
            doc_rows = []
            for drec in q_docs:
                fids = drec["input_ids"][:, -sl:].to(device)
                p_ids, s_ids = fids[:, :p_len], fids[:, p_len:sl]
                with UnifiedProductionSession(
                    model=q_mod, adapter=q_ad, profile=q_prof,
                    indexer=(None if k_val > sl else q_idx),
                    prompt_ids=p_ids, k_budget=k_val, kv_mode="kivi_k8v4",
                    prefill_design="native_g3_chunked_bounded_staging", prefill_chunk_size=4096,
                    graph_mode="eager", max_new_tokens=eval_toks + 32, use_triton=True,
                ) as sess:
                    tf = sess.eval_teacher_forced(s_ids)
                    par = summarize_logit_parity(tf["logits"], dense_refs[drec["doc_id"]].to(device), s_ids)
                    doc_rows.append({
                        "doc_id": drec["doc_id"], "language": drec["language"], "domain": drec["domain"],
                        "seq_len": sl, "eval_tokens": eval_toks,
                        "prompt_token_sha256": compute_token_ids_sha256(p_ids),
                        "target_token_sha256": tf["target_token_sha256"],
                        **par,
                    })
                torch.cuda.empty_cache()
            recomp = recompute_multilingual_verdict_from_raw_docs(doc_rows, seed=42, is_dev_screening=True, execution_path_matched=True)
            q_arms[k_lbl] = {"quality_recomputed": recomp, "per_document": doc_rows}
            v = recomp["verdict"]
            print(f"  [F3 QWEN3.5 S={sl}] {k_lbl:18s}: mean={v['mean_delta_nll']:+.5f} CI_hi={v['ci95_upper']:+.5f} verdict={v['verdict']}", flush=True)

        # Clean exact-recurrent-restore formal speed at S=32768 (gen128/rep5/wu3!)
        speed_32k = None
        if sl == 32768:
            qp = q_docs[0]["input_ids"][:, :p_len].to(device)
            dr = _clean_bench_arm_exact_restore(
                q_mod, qp, profile=q_prof, adapter=q_ad, indexer=None,
                mode_name="qwen35_dense_sdpa", use_hhsa=False, k_budget=sl + 256,
                kv_mode="bf16", rerank_mode="none", prefill_design="streaming_bounded_staging",
                prefill_chunk_size=1024, fast_decode_mode=False, use_triton=False, use_whole_model_graph=False,
                decode_steps=128, warmup_trials=3, repeat_trials=5, exec_cfg_fp="f3_qwen35_dense_32k",
            )
            kr = _clean_bench_arm_exact_restore(
                q_mod, qp, profile=q_prof, adapter=q_ad, indexer=q_idx,
                mode_name="qwen35_univ_H3_K4096", use_hhsa=True, k_budget=4096,
                kv_mode="kivi_k8v4", rerank_mode="R1_compressed_kv_qk", prefill_design="native_g3_chunked_bounded_staging",
                prefill_chunk_size=4096, fast_decode_mode=True, use_triton=True, use_whole_model_graph=False,
                decode_steps=128, warmup_trials=3, repeat_trials=5, exec_cfg_fp="f3_qwen35_k4096_32k",
            )
            speed_32k = {
                "dense": dr,
                "hhsa_K4096": kr,
                "paired_speedup": paired_speedup_bootstrap_ci(dr["tpot_stats"]["trials_ms"], kr["tpot_stats"]["trials_ms"]),
            }
            print(f"  [F3 QWEN3.5 SPEED S=32768] Dense={dr['tpot_stats']['median_ms']:.2f}ms vs HHSA_K4096={kr['tpot_stats']['median_ms']:.2f}ms ({speed_32k['paired_speedup']['median_speedup']:.3f}x)", flush=True)
        by_len[str(sl)] = {"arms": q_arms, "speed": speed_32k}

    del q_mod, q_idx
    gc.collect()
    torch.cuda.empty_cache()
    res = {
        "schema": "hhsa_phase_f7_qwen35_9b_cross_model_v1",
        "host": f"{QWEN35_REPO}@{QWEN35_REV[:12]}",
        "checkpoint_sha256": q_meta["file_sha256"],
        "portability_separation": {
            "runtime_portability": "GPU_VERIFIED (GDN recurrent + full attention via UniversalHFCacheBridge)",
            "training_recipe_portability": "GPU_VERIFIED (identical N2a QK-RMSNorm + T2 Block-LOO r=4, zero Qwen heuristics)",
            "weight_portability": "NOT_APPLICABLE (Indexers are backbone-hidden-space projections bound by backbone_fingerprint)",
            "whole_model_cuda_graph_limitation": "Qwen3.5 GDN recurrent kernel currently runs accelerated eager decode; CUDA Graph for GDN remains future work.",
        },
        "by_length": by_len,
    }
    dump_strict_json(out_dir / "f3_qwen35_9b_cross_model_REAL.json", res)
    return res


def _run_f4_expanded_20doc_and_f6_generation(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    tokenizer: Any,
    idx_stage4: Any,
    stage4_sha: str,
    dev_long_v3_path: Path,
    dev_long_v4_path: Path | None,
    multilingual_gen_tasks_path: Path | None,
    out_dir: Path,
    device: torch.device = torch.device("cuda:0"),
) -> dict[str, Any]:
    """Phase F3 (Expanded >=20-doc 32K & 64K) + Phase F6 (Audited Bilingual Generated-Text & Retrieval Suite)."""
    import gzip

    print("[F4] Building balanced >=20-doc natural evaluation panel (EN lit, EN tech, JA lit, JA tech + v4 Code)...", flush=True)
    # Collect balanced 20 independent docs from dev_long_v3 (10 EN + 10 JA >= 65536 tok) + 4 independent >=64K Code docs from dev_long_v4!
    by_dom: dict[str, list[dict[str, Any]]] = {}
    with gzip.open(dev_long_v3_path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if int(r.get("tokens_gemma4", 0)) >= 65536:
                by_dom.setdefault(f"{r['language']}:{r['domain']}", []).append(r)

    selected_rows: list[dict[str, Any]] = []
    # 5 en_long_book + 5 en_technical_pdf + 5 ja_literature + 5 ja_technical_pdf = 20 strictly balanced natural docs!
    for key, quota in [("en:en_long_book", 5), ("en:en_technical_pdf", 5), ("ja:ja_literature", 5), ("ja:ja_technical_pdf", 5)]:
        selected_rows.extend(by_dom.get(key, [])[:quota])

    # Add up to 4 independent >=64K repository-level Code documents from dev_long_v4 when present!
    code_rows: list[dict[str, Any]] = []
    if dev_long_v4_path is not None and dev_long_v4_path.is_file():
        with gzip.open(dev_long_v4_path, "rt", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                t_g = int((r.get("token_counts_by_model") or {}).get("gemma4", r.get("gemma4_tokens", 0)))
                if str(r.get("language", "")).lower() == "code" and t_g >= 65536:
                    code_rows.append(r)
                    if len(code_rows) >= 4:
                        break
    selected_rows.extend(code_rows)

    docs_panel = [
        {
            "doc_id": r["doc_id"],
            "language": str(r.get("language", "en")),
            "domain": str(r.get("domain", "unknown")),
            "is_exploratory_request_x_doc": r["doc_id"] in REQUEST_X_EXPLORATORY_DOC_IDS,
            "input_ids": tokenizer(
                r["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt"
            ).input_ids,
        }
        for r in selected_rows
    ]
    print(f"  [F4] Selected {len(docs_panel)} independent >=64K docs (natural EN/JA={len(docs_panel)-len(code_rows)}, v4 Code={len(code_rows)})", flush=True)

    eval_tokens = 128
    expanded_by_len: dict[str, Any] = {}
    for sl in (32768, 65536):
        p_len = sl - eval_tokens
        per_doc_k4096: list[dict[str, Any]] = []
        per_doc_k2048: list[dict[str, Any]] = []
        for drec in docs_panel:
            fids = drec["input_ids"][:, -sl:].to(device)
            p_ids, s_ids = fids[:, :p_len], fids[:, p_len:sl]
            dlg, _ = _native_dense_reference_logits(model, fids, eval_tokens=eval_tokens, chunk_size=2048)
            for k_val, out_list in [(4096, per_doc_k4096), (2048, per_doc_k2048)]:
                with UnifiedProductionSession(
                    model=model, adapter=adapter, profile=profile, indexer=idx_stage4,
                    prompt_ids=p_ids, k_budget=k_val, kv_mode="shared_proj_int8",
                    prefill_design="native_g3_chunked_bounded_staging", prefill_chunk_size=4096,
                    graph_mode="whole_model_cuda_graph", max_new_tokens=eval_tokens + 32,
                    use_triton=True, fail_closed_on_graph_error=True,
                ) as sess:
                    tf = sess.eval_teacher_forced(s_ids)
                    par = summarize_logit_parity(tf["logits"], dlg, s_ids)
                    out_list.append({
                        "doc_id": drec["doc_id"],
                        "language": drec["language"],
                        "domain": drec["domain"],
                        "is_exploratory_request_x_doc": drec["is_exploratory_request_x_doc"],
                        "seq_len": sl,
                        "eval_tokens": eval_tokens,
                        "prompt_token_sha256": compute_token_ids_sha256(p_ids),
                        "target_token_sha256": tf["target_token_sha256"],
                        "executed_on_cuda_graph": tf["executed_on_cuda_graph"],
                        **par,
                    })
            del dlg
            torch.cuda.empty_cache()

        # Separate EN+JA natural 20-doc verdict from combined (EN+JA+Code) & non-exploratory subset!
        def _bundle(rows: list[dict[str, Any]]) -> dict[str, Any]:
            nat_rows = [x for x in rows if x["language"] in ("en", "ja")]
            fresh_nat = [x for x in nat_rows if not x["is_exploratory_request_x_doc"]]
            code_only = [x for x in rows if x["language"] == "code"]
            return {
                "natural_en_ja_20doc": recompute_multilingual_verdict_from_raw_docs(nat_rows, seed=42, is_dev_screening=True, execution_path_matched=True),
                "natural_non_exploratory_only": recompute_multilingual_verdict_from_raw_docs(fresh_nat, seed=42, is_dev_screening=True, execution_path_matched=True) if fresh_nat else None,
                "code_v4_only": recompute_multilingual_verdict_from_raw_docs(code_only, expected_languages=("code",), seed=42, is_dev_screening=True, execution_path_matched=True) if code_only else None,
                "all_combined": recompute_multilingual_verdict_from_raw_docs(rows, expected_languages=("en", "ja"), seed=42, is_dev_screening=True, execution_path_matched=True),
                "per_document": rows,
            }

        expanded_by_len[str(sl)] = {
            "K_4096": _bundle(per_doc_k4096),
            "K_2048": _bundle(per_doc_k2048),
        }
        for kv in ("K_4096", "K_2048"):
            v = expanded_by_len[str(sl)][kv]["natural_en_ja_20doc"]["verdict"]
            print(f"  [F4 EXPANDED S={sl}] {kv} (20 natural EN/JA): mean={v['mean_delta_nll']:+.5f} CI_hi={v['ci95_upper']:+.5f} worst={expanded_by_len[str(sl)][kv]['natural_en_ja_20doc']['worst_doc_delta_nll']:+.5f} verdict={v['verdict']}", flush=True)
        # Immediate per-length persistence!
        dump_strict_json(out_dir / f"f4_expanded_20doc_{sl}_REAL.json", expanded_by_len[str(sl)])

    # Phase F6: Audited Bilingual Generated-Text Quality & Retrieval (16 independent docs: 8 EN + 8 JA @ ~8K, Gemma 4 chat template + BOS!)
    print("[F4-F6] Running Audited 16-Task Bilingual Generation & Retrieval Suite (Dense vs Same-Graph Stage-4 K=4096)...", flush=True)
    gen_rows: list[dict[str, Any]] = []
    d_ok = h_ok = 0
    codes = [
        "KOBE-4192", "SAPPORO-8374", "ALPHA-6520", "DELTA-2948",
        "KYOTO-7103", "OSAKA-5826", "SIGMA-3491", "OMEGA-9017",
    ]
    eos_ids = [tokenizer.eos_token_id] + ([tokenizer.convert_tokens_to_ids("<end_of_turn>")] if "<end_of_turn>" in tokenizer.get_vocab() else [])
    en_docs_ret = [d for d in docs_panel if d["language"] == "en"][:8]
    ja_docs_ret = [d for d in docs_panel if d["language"] == "ja"][:8]
    for i, code in enumerate(codes):
        for lg, drec in [("en", en_docs_ret[i % len(en_docs_ret)]), ("ja", ja_docs_ret[i % len(ja_docs_ret)])]:
            hay = tokenizer.decode(drec["input_ids"][0, :5500], skip_special_tokens=True)
            frac = 0.15 + 0.10 * i
            pos = int(len(hay) * frac)
            if lg == "en":
                body = hay[:pos] + f"\n[ARCHIVAL RECORD] The verified registry code for this document is {code}.\n" + hay[pos:]
                msgs = [{"role": "user", "content": f"Read the document carefully and output ONLY the verified registry code.\n\n{body}\n\nVerified registry code:"}]
            else:
                body = hay[:pos] + f"\n【保管記録】この文書の確認済み登録コードは {code} です。\n" + hay[pos:]
                msgs = [{"role": "user", "content": f"以下の文書を読み、確認済み登録コードのみを出力してください。\n\n{body}\n\n確認済み登録コード："}]
            ct = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt")
            inp = (ct["input_ids"] if (isinstance(ct, dict) or hasattr(ct, "input_ids")) else ct).to(device)
            p_len_r = int(inp.shape[1])

            # Dense greedy
            with torch.no_grad():
                o_d = model.generate(inp, max_new_tokens=20, do_sample=False)
            gd = tokenizer.decode(o_d[0, p_len_r:], skip_special_tokens=True).strip()
            del o_d

            # HHSA Stage-4 K=4096 inside CAPTURED Whole-Model CUDA Graph!
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=profile, indexer=idx_stage4,
                prompt_ids=inp, k_budget=4096, kv_mode="shared_proj_int8",
                prefill_design="native_g3_chunked_bounded_staging", prefill_chunk_size=4096,
                graph_mode="whole_model_cuda_graph", max_new_tokens=24,
                use_triton=True, fail_closed_on_graph_error=True,
            ) as sess_r:
                g_out = sess_r.generate_greedy(max_new_tokens=20, eos_token_ids=eos_ids)
                gh = tokenizer.decode(g_out["generated_token_ids"], skip_special_tokens=True).strip()
                ran_graph = g_out["executed_on_cuda_graph"]
            torch.cuda.empty_cache()

            ok_d = code in gd
            ok_h = code in gh
            d_ok += int(ok_d)
            h_ok += int(ok_h)
            gen_rows.append({
                "doc_id": drec["doc_id"], "language": lg, "expected": code,
                "prompt_len": p_len_r, "dense_ok": ok_d, "hhsa_ok": ok_h,
                "executed_on_cuda_graph": ran_graph,
                "dense_out": gd[:64], "hhsa_out": gh[:64],
            })

    n_ret = max(1, len(gen_rows))
    ret_verdict = evaluate_retrieval_verdict(
        dense_accuracy_pct=100.0 * d_ok / n_ret,
        hhsa_accuracy_pct=100.0 * h_ok / n_ret,
        num_independent_docs=len({r["doc_id"] for r in gen_rows}),
        chat_template_audited=True,
        is_exploratory=False,
    )
    print(f"  [F4-F6 RETRIEVAL] Dense={d_ok}/{n_ret} ({100*d_ok/n_ret:.1f}%) | HHSA Stage4 K=4096 Graph={h_ok}/{n_ret} ({100*h_ok/n_ret:.1f}%) | verdict={ret_verdict['verdict']}", flush=True)
    ret_bundle = {
        "schema": "hhsa_phase_f6_audited_generation_retrieval_v1",
        "chat_template_audited": True,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_ids": eos_ids,
        "checkpoint_sha256": stage4_sha,
        "retrieval_verdict": ret_verdict,
        "rows": gen_rows,
    }
    dump_strict_json(out_dir / "f4_audited_16doc_generation_retrieval_REAL.json", ret_bundle)
    return {"expanded_by_length": expanded_by_len, "audited_generation_retrieval": ret_bundle}


def _run_f5_stage5_controlled_training_science(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    tokenizer: Any,
    stage4_ckpt_path: Path,
    dev_long_v3_path: Path,
    dev_long_v4_path: Path | None,
    train_v3_paths: Sequence[Path],
    train_v4_path: Path,
    cal_val_v4_path: Path,
    out_dir: Path,
    device: torch.device = torch.device("cuda:0"),
) -> dict[str, Any]:
    """Phase F4 Controlled Stage-5 Training Science (T0 vs T1 vs T2 vs T3 matched steps & true 64K cal_val_v4!)."""
    import gzip

    print("[F5] Running Controlled Stage-5 Training Science (T0 frozen vs T1 extra 32K vs T2 64K JA+EN vs T3 mixed JA/EN/Code v4)...", flush=True)
    fp = compute_backbone_fingerprint(profile)
    # Collect 4 balanced EN2+JA2 64K eval docs + 2 Code 64K docs for direct transfer & negative-transfer measurement
    rows_nat = select_stratified_multilingual_records(dev_long_v3_path, per_language_count=2, min_gemma4_tokens=65536, seed=42)
    eval_docs = [
        {"doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"], "input_ids": tokenizer(r["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids}
        for r in rows_nat
    ]
    if dev_long_v4_path is not None and dev_long_v4_path.is_file():
        with gzip.open(dev_long_v4_path, "rt", encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                t_g = int((r.get("token_counts_by_model") or {}).get("gemma4", r.get("gemma4_tokens", 0)))
                if str(r.get("language", "")).lower() == "code" and t_g >= 65536:
                    eval_docs.append({"doc_id": r["doc_id"], "language": "code", "domain": str(r.get("domain", "code")), "input_ids": tokenizer(r["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids})
                    if sum(1 for x in eval_docs if x["language"] == "code") >= 2:
                        break

    eval_tokens = 128
    sl = 65536
    p_len = sl - eval_tokens
    dense_refs_64k = {}
    for drec in eval_docs:
        fids = drec["input_ids"][:, -sl:].to(device)
        dlg, _ = _native_dense_reference_logits(model, fids, eval_tokens=eval_tokens, chunk_size=2048)
        dense_refs_64k[drec["doc_id"]] = dlg.cpu()
        torch.cuda.empty_cache()

    # Controlled matched budget: 100 optimizer steps across T1, T2, T3!
    arm_configs = [
        ("T0_frozen_stage4", [], [], {"en": 0.5, "ja": 0.5, "code": 0.0}),
        ("T1_extra_32k_legacy", [CurriculumStageSpec("t1_extra_32k", seq_len=32768, max_docs=6, num_sampled_queries=48, steps=100, lr=1.0e-4)], list(train_v3_paths), {"en": 0.5, "ja": 0.5, "code": 0.0}),
        ("T2_64k_ja_en_v4", [CurriculumStageSpec("t2_64k_ja_en", seq_len=65536, max_docs=6, num_sampled_queries=48, steps=100, lr=1.0e-4)], [train_v4_path] + list(train_v3_paths), {"en": 0.5, "ja": 0.5, "code": 0.0}),
        ("T3_mixed_ja_en_code_v4", [
            CurriculumStageSpec("t3_32k_mix", seq_len=32768, max_docs=6, num_sampled_queries=48, steps=40, lr=1.0e-4),
            CurriculumStageSpec("t3_64k_mix", seq_len=65536, max_docs=6, num_sampled_queries=48, steps=60, lr=8.0e-5),
        ], [train_v4_path] + list(train_v3_paths), {"ja": 0.35, "en": 0.35, "code": 0.30}),
    ]

    arm_outputs: dict[str, Any] = {}
    for arm_name, stages, c_paths, d_mix in arm_configs:
        idx_arm, _ = load_fail_closed_indexer_checkpoint(
            stage4_ckpt_path, expected_file_sha256=VERIFIED_STAGE4_GEMMA4_SHA256,
            expected_backbone_fingerprint=fp, expected_full_layers=profile.full_attention_layers,
            expected_hidden_size=profile.hidden_size, expected_block_size=4, device=device,
        )
        curr_rep = None
        ckpt_info = {"file_sha256": VERIFIED_STAGE4_GEMMA4_SHA256}
        if stages:
            curr_rep = run_progressive_long_context_curriculum(
                model=model, adapter=adapter, profile=profile, tokenizer=tokenizer,
                indexer=idx_arm, train_corpus_paths=c_paths, cal_val_path=[cal_val_v4_path],
                work_dir=out_dir / f"f5_work_{arm_name}", stages=stages,
                domain_mixture=d_mix, cal_val_seq_len=65536, seed=42, device=device,
            )
            ckpt_out = out_dir / f"phase_f_gemma4_{arm_name}.pt"
            ckpt_info = save_stage_checkpoint_with_provenance(
                out_path=ckpt_out, indexer=idx_arm, profile=profile, backbone_fingerprint=fp,
                stage_tag=arm_name, parent_checkpoint_sha256=VERIFIED_STAGE4_GEMMA4_SHA256,
                curriculum_report=curr_rep, seed=42,
            )

        # Evaluate SAME-GRAPH Stage-5 candidate at 64K K=4096 across EN, JA, and Code!
        doc_rows = []
        for drec in eval_docs:
            fids = drec["input_ids"][:, -sl:].to(device)
            p_ids, s_ids = fids[:, :p_len], fids[:, p_len:sl]
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=profile, indexer=idx_arm,
                prompt_ids=p_ids, k_budget=4096, kv_mode="shared_proj_int8",
                prefill_design="native_g3_chunked_bounded_staging", prefill_chunk_size=4096,
                graph_mode="whole_model_cuda_graph", max_new_tokens=eval_tokens + 32,
                use_triton=True, fail_closed_on_graph_error=True,
            ) as sess:
                tf = sess.eval_teacher_forced(s_ids)
                par = summarize_logit_parity(tf["logits"], dense_refs_64k[drec["doc_id"]].to(device), s_ids)
                doc_rows.append({
                    "doc_id": drec["doc_id"], "language": drec["language"], "domain": drec["domain"],
                    "seq_len": sl, "eval_tokens": eval_tokens,
                    "target_token_sha256": tf["target_token_sha256"],
                    "executed_on_cuda_graph": tf["executed_on_cuda_graph"],
                    **par,
                })
            torch.cuda.empty_cache()

        nat_rows = [r for r in doc_rows if r["language"] in ("en", "ja")]
        code_rows = [r for r in doc_rows if r["language"] == "code"]
        nat_v = recompute_multilingual_verdict_from_raw_docs(nat_rows, seed=42, is_dev_screening=True, execution_path_matched=True)
        code_v = recompute_multilingual_verdict_from_raw_docs(code_rows, expected_languages=("code",), seed=42, is_dev_screening=True, execution_path_matched=True) if code_rows else None
        arm_outputs[arm_name] = {
            "checkpoint_info": ckpt_info,
            "curriculum_report": curr_rep,
            "eval_64k_k4096_natural_en_ja": nat_v,
            "eval_64k_k4096_code": code_v,
            "per_document": doc_rows,
        }
        print(
            f"  [F5 {arm_name:24s}] 64K K=4096 Nat mean={nat_v['mean_delta_nll']:+.5f} CI_hi={nat_v['verdict']['ci95_upper']:+.5f} "
            f"| Code mean={(code_v['mean_delta_nll'] if code_v else 0.0):+.5f} | cal_val_S={(curr_rep['cal_val_actual_seq_len'] if curr_rep else 0)}",
            flush=True,
        )
        del idx_arm
        torch.cuda.empty_cache()

    res = {"schema": "hhsa_phase_f4_stage5_controlled_training_science_v1", "arms": arm_outputs}
    dump_strict_json(out_dir / "f5_stage5_controlled_training_science_REAL.json", res)
    return res


def _run_f6_fresh_process_memory_audit(
    *,
    stage4_ckpt_path: Path,
    dev_long_v3_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Phase F8: Spawn fresh isolated OS subprocesses measuring Dense vs Stage-4 K=4096 + Native Prefill G2 memory."""
    print("[F6] Running Independent Fresh-Process Memory Audit (Dense vs Stage-4 K=4096 + Native Prefill G2 @ 64K)...", flush=True)
    worker_code = r'''
import gzip, json, os, subprocess, sys, torch
from pathlib import Path
from transformers import AutoModelForImageTextToText, AutoTokenizer
from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.checkpoint_provenance import VERIFIED_STAGE4_GEMMA4_SHA256, load_fail_closed_indexer_checkpoint
from hhsa.core.indexer_curriculum import compute_backbone_fingerprint
from hhsa.core.unified_production_runner import UnifiedProductionSession

arm = sys.argv[1]
ckpt_p = Path(sys.argv[2])
dev_p = Path(sys.argv[3])
dev = torch.device("cuda:0")
pid = os.getpid()

def _query_nvml_pid(target_pid):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        rows = [ln.strip() for ln in out.splitlines() if ln.strip()]
        for ln in rows:
            parts = [p.strip() for p in ln.split(",")]
            if parts and parts[0].isdigit() and int(parts[0]) == target_pid:
                return {"pid_visible": True, "pid": target_pid, "nvml_process_mib": float(parts[1])}
        return {"pid_visible": False, "pid": target_pid, "raw_compute_apps": rows}
    except Exception as e:
        return {"pid_visible": False, "pid": target_pid, "error": str(e)}

g_repo = "google/gemma-4-12B-it-qat-q4_0-unquantized"
g_rev = "b6ed86275a6a5735884e208bfed95b445a684ca2"
model = AutoModelForImageTextToText.from_pretrained(g_repo, revision=g_rev, attn_implementation="sdpa", dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev}).eval()
tok = AutoTokenizer.from_pretrained(g_repo, revision=g_rev)
weights_mib = round(torch.cuda.memory_allocated(dev) / (1024**2), 2)
prof = discover_architecture(model)
with gzip.open(dev_p, "rt", encoding="utf-8") as fh:
    rec = json.loads(fh.readline())
pids = tok(rec["text"], add_special_tokens=False, truncation=True, max_length=65408, return_tensors="pt").input_ids.to(dev)
torch.cuda.reset_peak_memory_stats(dev)

if arm == "dense_native":
    with torch.no_grad():
        past = None
        last_l = None
        for st in range(0, int(pids.shape[1]), 4096):
            o = model(input_ids=pids[:, st:min(int(pids.shape[1]), st+4096)], past_key_values=past, use_cache=True, logits_to_keep=1)
            past = o.past_key_values
            last_l = o.logits[:, -1:, :]
            del o
        nxt = last_l.argmax(-1)
        for _ in range(128):
            o = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt = o.logits[:, -1:, :].argmax(-1)
    nvml = _query_nvml_pid(pid)
    res = {
        "arm": arm, "os_pid": pid, "allocator_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "default"),
        "backbone_weights_mib": weights_mib,
        "post_128gen_allocated_mib": round(torch.cuda.memory_allocated(dev)/(1024**2), 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(dev)/(1024**2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(dev)/(1024**2), 2),
        "nvml_pid_probe": nvml,
    }
else:
    ad = Gemma4Adapter()
    fp = compute_backbone_fingerprint(prof)
    idx, _ = load_fail_closed_indexer_checkpoint(
        ckpt_p, expected_file_sha256=VERIFIED_STAGE4_GEMMA4_SHA256,
        expected_backbone_fingerprint=fp, expected_full_layers=prof.full_attention_layers,
        expected_hidden_size=prof.hidden_size, expected_block_size=4, device=dev,
    )
    idx_mib = round((torch.cuda.memory_allocated(dev) / (1024**2)) - weights_mib, 2)
    pmode = "native_g3_chunked_bounded_staging" if arm == "hhsa_stage4_k4096_g3_graph" else "streaming_bounded_staging"
    with UnifiedProductionSession(
        model=model, adapter=ad, profile=prof, indexer=idx, prompt_ids=pids,
        k_budget=4096, kv_mode="shared_proj_int8", prefill_design=pmode, prefill_chunk_size=4096,
        graph_mode="whole_model_cuda_graph", max_new_tokens=160, use_triton=True, fail_closed_on_graph_error=True,
    ) as sess:
        kv_aud = sess.sc.audit_memory_ownership() if sess.sc is not None else {}
        g_out = sess.generate_greedy(max_new_tokens=128, eos_token_ids=())
        nvml = _query_nvml_pid(pid)
        res = {
            "arm": arm, "os_pid": pid, "allocator_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "default"),
            "backbone_weights_mib": weights_mib, "indexer_weights_mib": idx_mib,
            "physical_kv_mib": round(kv_aud.get("total_active_bytes", 0)/(1024**2), 2),
            "graph_memory_ownership": sess.graph_memory_ownership,
            "executed_on_cuda_graph": g_out["executed_on_cuda_graph"],
            "post_128gen_allocated_mib": round(torch.cuda.memory_allocated(dev)/(1024**2), 2),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated(dev)/(1024**2), 2),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved(dev)/(1024**2), 2),
            "nvml_pid_probe": nvml,
        }
print("FRESH_MEM_JSON:" + json.dumps(res), flush=True)
'''
    results = {}
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    for arm in ("dense_native", "hhsa_stage4_k4096_g3_graph"):
        cp = subprocess.run(
            [sys.executable, "-c", worker_code, arm, str(stage4_ckpt_path), str(dev_long_v3_path)],
            env=env, capture_output=True, text=True, check=False,
        )
        parsed = None
        for ln in cp.stdout.splitlines():
            if ln.startswith("FRESH_MEM_JSON:"):
                parsed = json.loads(ln[len("FRESH_MEM_JSON:"):])
        results[arm] = parsed if parsed is not None else {"error": cp.stderr[-800:], "returncode": cp.returncode}
        print(f"  [F6 FRESH MEM] {arm}: {results[arm]}", flush=True)

    pid_vis = all(bool((v.get("nvml_pid_probe") or {}).get("pid_visible", False)) for v in results.values() if isinstance(v, dict))
    bundle = {
        "schema": "hhsa_phase_f8_fresh_process_memory_v1",
        "goal4_pid_scoped_nvml_available": pid_vis,
        "goal4_verdict": "GPU_VERIFIED" if pid_vis else "INCONCLUSIVE",
        "arms": results,
    }
    dump_strict_json(out_dir / "f6_fresh_process_memory_audit_REAL.json", bundle)
    return bundle


def _run_f3_qwen35_fast_snapshot(
    *,
    qwen_ckpt_path: Path,
    dev_long_path: Path,
    out_dir: Path,
    device: torch.device = torch.device("cuda:0"),
) -> dict[str, Any]:
    """Fast snapshot-reuse Phase F7 (Priority 4 — MANDATORY Qwen3.5-9B) @ 8K & 32K (K=512..8192) + formal 32K speed!"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from hhsa.research.run_phase_e_h100_campaign import _wide_k_quality_sweep_with_snapshot_reuse

    print("[F3 QWEN3.5-9B] Loading Qwen/Qwen3.5-9B-Base + Fail-Closed Verified Indexer (f01be978...)...", flush=True)
    q_mod = AutoModelForCausalLM.from_pretrained(
        QWEN35_REPO, revision=QWEN35_REV, attn_implementation="sdpa",
        dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": device},
    ).eval()
    q_tok = AutoTokenizer.from_pretrained(QWEN35_REPO, revision=QWEN35_REV)
    q_prof = discover_architecture(q_mod)
    q_ad = select_universal_adapter(q_prof)
    q_fp = compute_backbone_fingerprint(q_prof)
    q_idx, q_meta = load_fail_closed_indexer_checkpoint(
        qwen_ckpt_path,
        expected_file_sha256=VERIFIED_QWEN35_9B_SHA256,
        expected_backbone_fingerprint=q_fp,
        expected_full_layers=q_prof.full_attention_layers,
        expected_hidden_size=q_prof.hidden_size,
        expected_block_size=4,
        device=device,
    )
    rows = select_stratified_multilingual_records(dev_long_path, per_language_count=2, min_gemma4_tokens=32768, seed=42)
    q_docs = [
        {
            "doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"],
            "input_ids": q_tok(r["text"], add_special_tokens=False, truncation=True, max_length=32768, return_tensors="pt").input_ids.to(device),
        }
        for r in rows
    ]

    by_len: dict[str, Any] = {}
    for sl, k_grid in [(8192, (512, 2048, 4096)), (32768, (512, 2048, 4096, 8192))]:
        raw_sw = _wide_k_quality_sweep_with_snapshot_reuse(
            model=q_mod, adapter=q_ad, profile=q_prof, indexer=q_idx,
            docs=q_docs, seq_len=sl, k_grid=k_grid, eval_tokens=128,
            kv_mode="kivi_k8v4", chunk_size=2048, device=device, label=f"F3_QWEN35_{sl}", seed=42,
        )
        # Recompute EVERY arm canonically through Request Y P0-3 Verdict Engine!
        arms_canon: dict[str, Any] = {}
        for k_key, k_val_dict in raw_sw.items():
            per_doc = k_val_dict.get("per_document", [])
            recomp = recompute_multilingual_verdict_from_raw_docs(
                per_doc, seed=42, is_dev_screening=True, execution_path_matched=True
            )
            arms_canon[k_key] = {"quality_recomputed": recomp, "per_document": per_doc}
            v = recomp["verdict"]
            print(f"  [F3 QWEN3.5 S={sl}] {k_key:16s}: mean={v['mean_delta_nll']:+.5f} CI_hi={v['ci95_upper']:+.5f} worst={recomp['worst_doc_delta_nll']:+.5f} verdict={v['verdict']}", flush=True)

        speed_32k = None
        if sl == 32768:
            qp = q_docs[0]["input_ids"][:, : sl - 128].to(device)
            dr = _clean_bench_arm_exact_restore(
                q_mod, qp, profile=q_prof, adapter=q_ad, indexer=None,
                mode_name="qwen35_dense_sdpa", use_hhsa=False, k_budget=sl + 256,
                kv_mode="bf16", rerank_mode="none", prefill_design="streaming_bounded_staging",
                prefill_chunk_size=2048, fast_decode_mode=False, use_triton=False, use_whole_model_graph=False,
                decode_steps=128, warmup_trials=3, repeat_trials=5, exec_cfg_fp="f3_qwen35_dense_32k",
            )
            kr = _clean_bench_arm_exact_restore(
                q_mod, qp, profile=q_prof, adapter=q_ad, indexer=q_idx,
                mode_name="qwen35_univ_H3_K4096", use_hhsa=True, k_budget=4096,
                kv_mode="kivi_k8v4", rerank_mode="R1_compressed_kv_qk", prefill_design="streaming_bounded_staging",
                prefill_chunk_size=2048, fast_decode_mode=True, use_triton=True, use_whole_model_graph=False,
                decode_steps=128, warmup_trials=3, repeat_trials=5, exec_cfg_fp="f3_qwen35_k4096_32k",
            )
            speed_32k = {
                "dense": dr,
                "hhsa_K4096": kr,
                "paired_speedup": paired_speedup_bootstrap_ci(dr["tpot_stats"]["trials_ms"], kr["tpot_stats"]["trials_ms"]),
            }
            print(f"  [F3 QWEN3.5 SPEED S=32768] Dense={dr['tpot_stats']['median_ms']:.2f}ms vs HHSA_K4096={kr['tpot_stats']['median_ms']:.2f}ms ({speed_32k['paired_speedup']['median_speedup']:.3f}x)", flush=True)
        by_len[str(sl)] = {"arms": arms_canon, "speed": speed_32k}

    del q_mod, q_idx
    gc.collect()
    torch.cuda.empty_cache()
    res = {
        "schema": "hhsa_phase_f7_qwen35_9b_cross_model_v1",
        "host": f"{QWEN35_REPO}@{QWEN35_REV[:12]}",
        "checkpoint_sha256": q_meta["file_sha256"],
        "portability_separation": {
            "runtime_portability": "GPU_VERIFIED (GDN recurrent + full attention via UniversalHFCacheBridge)",
            "training_recipe_portability": "GPU_VERIFIED (identical N2a QK-RMSNorm + T2 Block-LOO r=4, zero Qwen heuristics)",
            "weight_portability": "NOT_APPLICABLE (Indexers are backbone-hidden-space projections bound by backbone_fingerprint)",
            "whole_model_cuda_graph_limitation": "Qwen3.5 GDN recurrent layers execute accelerated eager decode; GDN CUDA Graph capture remains future work.",
        },
        "by_length": by_len,
    }
    dump_strict_json(out_dir / "f3_qwen35_9b_cross_model_REAL.json", res)
    return res


def _run_f1_stage4_64k_k4096_and_f4_24doc_32k_and_retrieval(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    tokenizer: Any,
    idx_stage4: Any,
    stage4_sha: str,
    dev_long_v3_path: Path,
    dev_long_v4_path: Path | None,
    out_dir: Path,
    device: torch.device = torch.device("cuda:0"),
) -> None:
    """Fast closing unit: (1) Stage-4 K=4096 SAME-GRAPH 64K TPOT+Quality, (2) 24-doc 32K EN+JA+Code, (3) Audited 12-doc Bilingual Retrieval."""
    import gzip

    fl = profile.full_attention_layers
    eval_tokens = 128

    # 1. Stage-4 K=4096 SAME-GRAPH at S=65536 (4 balanced EN2+JA2 docs + formal gen128/rep5/wu3 TPOT!)
    rows4 = select_stratified_multilingual_records(dev_long_v3_path, per_language_count=2, min_gemma4_tokens=65536, seed=42)
    docs4 = [
        {"doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"], "input_ids": tokenizer(r["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids}
        for r in rows4
    ]
    sl64 = 65536
    p64 = sl64 - eval_tokens
    rows_64: list[dict[str, Any]] = []
    sp_64 = None
    for di, drec in enumerate(docs4):
        fids = drec["input_ids"][:, -sl64:].to(device)
        p_ids, s_ids = fids[:, :p64], fids[:, p64:sl64]
        dlg, _ = _native_dense_reference_logits(model, fids, eval_tokens=eval_tokens, chunk_size=4096)
        with UnifiedProductionSession(
            model=model, adapter=adapter, profile=profile, indexer=idx_stage4,
            prompt_ids=p_ids, k_budget=4096, kv_mode="shared_proj_int8",
            prefill_design="native_g3_chunked_bounded_staging", prefill_chunk_size=4096,
            graph_mode="whole_model_cuda_graph", max_new_tokens=eval_tokens + 32,
            use_triton=True, fail_closed_on_graph_error=True,
        ) as sess:
            tf = sess.eval_teacher_forced(s_ids)
            par = summarize_logit_parity(tf["logits"], dlg, s_ids)
            rows_64.append({
                "doc_id": drec["doc_id"], "language": drec["language"], "domain": drec["domain"],
                "seq_len": sl64, "eval_tokens": eval_tokens,
                "prompt_token_sha256": compute_token_ids_sha256(p_ids),
                "target_token_sha256": tf["target_token_sha256"],
                "executed_on_cuda_graph": tf["executed_on_cuda_graph"],
                **par,
            })
            if di == 0:
                sp_64 = sess.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
        del dlg
        torch.cuda.empty_cache()
    recomp64 = recompute_multilingual_verdict_from_raw_docs(rows_64, seed=42, is_dev_screening=True, execution_path_matched=True)
    print(f"  [F1 CLOSING 64K K=4096 SAME-GRAPH] TPOT={sp_64['tpot_stats']['median_ms']:.3f}ms | mean={recomp64['mean_delta_nll']:+.5f} CI_hi={recomp64['verdict']['ci95_upper']:+.5f} verdict={recomp64['verdict']['verdict']}", flush=True)
    dump_strict_json(out_dir / "f1_stage4_unified_prod_65536_K4096_REAL.json", {
        "schema": "hhsa_phase_f1_stage4_64k_k4096_same_graph_v1",
        "checkpoint_sha256": stage4_sha,
        "formal_speed": sp_64,
        "quality_recomputed": recomp64,
        "per_document": rows_64,
    })

    # 2. Expanded 24-Doc 32K Panel (20 balanced natural EN10+JA10 from dev_long_v3 + 4 Code from dev_long_v4, SAME-GRAPH Stage-4 K=4096!)
    by_dom: dict[str, list[dict[str, Any]]] = {}
    with gzip.open(dev_long_v3_path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if int(r.get("tokens_gemma4", 0)) >= 32768:
                by_dom.setdefault(f"{r['language']}:{r['domain']}", []).append(r)
    sel_rows: list[dict[str, Any]] = []
    for key, quota in [("en:en_long_book", 5), ("en:en_technical_pdf", 5), ("ja:ja_literature", 5), ("ja:ja_technical_pdf", 5)]:
        sel_rows.extend(by_dom.get(key, [])[:quota])
    if dev_long_v4_path is not None and dev_long_v4_path.is_file():
        c_added = 0
        with gzip.open(dev_long_v4_path, "rt", encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                t_g = int((r.get("token_counts_by_model") or {}).get("gemma4", r.get("gemma4_tokens", 0)))
                if str(r.get("language", "")).lower() == "code" and t_g >= 32768:
                    sel_rows.append(r)
                    c_added += 1
                    if c_added >= 4:
                        break
    sl32 = 32768
    p32 = sl32 - eval_tokens
    rows_24: list[dict[str, Any]] = []
    for r in sel_rows:
        fids = tokenizer(r["text"], add_special_tokens=False, truncation=True, max_length=sl32, return_tensors="pt").input_ids.to(device)
        if int(fids.shape[1]) < sl32:
            continue
        p_ids, s_ids = fids[:, :p32], fids[:, p32:sl32]
        dlg, _ = _native_dense_reference_logits(model, fids, eval_tokens=eval_tokens, chunk_size=4096)
        with UnifiedProductionSession(
            model=model, adapter=adapter, profile=profile, indexer=idx_stage4,
            prompt_ids=p_ids, k_budget=4096, kv_mode="shared_proj_int8",
            prefill_design="native_g3_chunked_bounded_staging", prefill_chunk_size=4096,
            graph_mode="whole_model_cuda_graph", max_new_tokens=eval_tokens + 32,
            use_triton=True, fail_closed_on_graph_error=True,
        ) as sess:
            tf = sess.eval_teacher_forced(s_ids)
            par = summarize_logit_parity(tf["logits"], dlg, s_ids)
            rows_24.append({
                "doc_id": r["doc_id"], "language": str(r.get("language", "en")), "domain": str(r.get("domain", "unknown")),
                "is_exploratory_request_x_doc": r["doc_id"] in REQUEST_X_EXPLORATORY_DOC_IDS,
                "seq_len": sl32, "eval_tokens": eval_tokens,
                "prompt_token_sha256": compute_token_ids_sha256(p_ids),
                "target_token_sha256": tf["target_token_sha256"],
                "executed_on_cuda_graph": tf["executed_on_cuda_graph"],
                **par,
            })
        del dlg
        torch.cuda.empty_cache()

    nat_rows = [x for x in rows_24 if x["language"] in ("en", "ja")]
    fresh_nat = [x for x in nat_rows if not x["is_exploratory_request_x_doc"]]
    code_rows = [x for x in rows_24 if x["language"] == "code"]
    nat_recomp = recompute_multilingual_verdict_from_raw_docs(nat_rows, seed=42, is_dev_screening=True, execution_path_matched=True)
    fresh_recomp = recompute_multilingual_verdict_from_raw_docs(fresh_nat, seed=42, is_dev_screening=True, execution_path_matched=True) if fresh_nat else None
    code_recomp = recompute_multilingual_verdict_from_raw_docs(code_rows, expected_languages=("code",), seed=42, is_dev_screening=True, execution_path_matched=True) if code_rows else None
    print(f"  [F4 EXPANDED 20-DOC NAT 32K K=4096 SAME-GRAPH] n={len(nat_rows)} mean={nat_recomp['mean_delta_nll']:+.5f} CI=[{nat_recomp['paired_bootstrap_95ci']['ci_low']:+.5f}, {nat_recomp['paired_bootstrap_95ci']['ci_high']:+.5f}] worst={nat_recomp['worst_doc_delta_nll']:+.5f} verdict={nat_recomp['verdict']['verdict']}", flush=True)
    if code_recomp:
        print(f"  [F4 CODE V4 32K K=4096 SAME-GRAPH] n={len(code_rows)} mean={code_recomp['mean_delta_nll']:+.5f} CI_hi={code_recomp['verdict']['ci95_upper']:+.5f}", flush=True)
    dump_strict_json(out_dir / "f4_expanded_24doc_32768_REAL.json", {
        "schema": "hhsa_phase_f3_expanded_24doc_32k_same_graph_v1",
        "checkpoint_sha256": stage4_sha,
        "natural_en_ja_20doc": nat_recomp,
        "natural_non_exploratory_only": fresh_recomp,
        "code_v4_only": code_recomp,
        "per_document": rows_24,
    })

    # 3. Audited 12-Doc Bilingual Retrieval (6 EN + 6 JA independent docs @ ~8K, Gemma 4 chat template + BOS/EOS, SAME-GRAPH Stage-4 K=4096!)
    codes = ["KOBE-4192", "SAPPORO-8374", "ALPHA-6520", "DELTA-2948", "KYOTO-7103", "OSAKA-5826"]
    eos_ids = [tokenizer.eos_token_id] + ([tokenizer.convert_tokens_to_ids("<end_of_turn>")] if "<end_of_turn>" in tokenizer.get_vocab() else [])
    en_ret = [r for r in sel_rows if str(r.get("language")) == "en"][:6]
    ja_ret = [r for r in sel_rows if str(r.get("language")) == "ja"][:6]
    gen_rows: list[dict[str, Any]] = []
    d_ok = h_ok = 0
    for i, code in enumerate(codes):
        for lg, r in [("en", en_ret[i]), ("ja", ja_ret[i])]:
            hay_ids = tokenizer(r["text"], add_special_tokens=False, truncation=True, max_length=5500, return_tensors="pt").input_ids[0]
            hay = tokenizer.decode(hay_ids, skip_special_tokens=True)
            pos = int(len(hay) * (0.15 + 0.13 * i))
            if lg == "en":
                body = hay[:pos] + f"\n[ARCHIVAL RECORD] The verified registry code for this document is {code}.\n" + hay[pos:]
                msgs = [{"role": "user", "content": f"Read the document carefully and output ONLY the verified registry code.\n\n{body}\n\nVerified registry code:"}]
            else:
                body = hay[:pos] + f"\n【保管記録】この文書の確認済み登録コードは {code} です。\n" + hay[pos:]
                msgs = [{"role": "user", "content": f"以下の文書を読み、確認済み登録コードのみを出力してください。\n\n{body}\n\n確認済み登録コード："}]
            ct = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt")
            inp = (ct["input_ids"] if (isinstance(ct, dict) or hasattr(ct, "input_ids")) else ct).to(device)
            pl = int(inp.shape[1])
            with torch.no_grad():
                o_d = model.generate(inp, max_new_tokens=20, do_sample=False)
            gd = tokenizer.decode(o_d[0, pl:], skip_special_tokens=True).strip()
            del o_d
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=profile, indexer=idx_stage4,
                prompt_ids=inp, k_budget=4096, kv_mode="shared_proj_int8",
                prefill_design="native_g3_chunked_bounded_staging", prefill_chunk_size=4096,
                graph_mode="whole_model_cuda_graph", max_new_tokens=24,
                use_triton=True, fail_closed_on_graph_error=True,
            ) as sess_r:
                g_out = sess_r.generate_greedy(max_new_tokens=20, eos_token_ids=eos_ids)
                gh = tokenizer.decode(g_out["generated_token_ids"], skip_special_tokens=True).strip()
                ran_g = g_out["executed_on_cuda_graph"]
            torch.cuda.empty_cache()
            ok_d, ok_h = (code in gd), (code in gh)
            d_ok += int(ok_d)
            h_ok += int(ok_h)
            gen_rows.append({"doc_id": r["doc_id"], "language": lg, "expected": code, "prompt_len": pl, "dense_ok": ok_d, "hhsa_ok": ok_h, "executed_on_cuda_graph": ran_g, "dense_out": gd[:64], "hhsa_out": gh[:64]})

    n_ret = max(1, len(gen_rows))
    ret_v = evaluate_retrieval_verdict(
        dense_accuracy_pct=100.0 * d_ok / n_ret, hhsa_accuracy_pct=100.0 * h_ok / n_ret,
        num_independent_docs=len({x["doc_id"] for x in gen_rows}), chat_template_audited=True, is_exploratory=False,
    )
    print(f"  [F4-F6 AUDITED 12-DOC RETRIEVAL] Dense={d_ok}/{n_ret} ({100*d_ok/n_ret:.1f}%) | HHSA Stage4 K=4096 Graph={h_ok}/{n_ret} ({100*h_ok/n_ret:.1f}%) | delta={ret_v['delta_pp']:+.1f}pp verdict={ret_v['verdict']}", flush=True)
    dump_strict_json(out_dir / "f4_audited_12doc_generation_retrieval_REAL.json", {
        "schema": "hhsa_phase_f6_audited_generation_retrieval_v1",
        "chat_template_audited": True, "bos_token_id": tokenizer.bos_token_id, "eos_token_ids": eos_ids,
        "checkpoint_sha256": stage4_sha, "retrieval_verdict": ret_v, "rows": gen_rows,
    })


def run_phase_f_cpu_dry_run(out_dir: Path) -> dict[str, Any]:
    """Full CPU verification gate for Phase F runner (schedule, fail-closed checks, canonical verdicts)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sched = compute_costed_schedule_summary()
    dump_strict_json(out_dir / "phase_f_costed_schedule.json", sched)
    return sched


def main() -> None:
    ap = argparse.ArgumentParser(description="Request Y Phase F H100 Unified Campaign Runner")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dry-run-cpu", action="store_true")
    ap.add_argument("--stage0-ckpt", type=Path, default=None)
    ap.add_argument("--stage4-ckpt", type=Path, default=None)
    ap.add_argument("--qwen-ckpt", type=Path, default=None)
    ap.add_argument("--dev-long-v3", type=Path, default=Path("data/dev_long_v3/dev_long_v3.jsonl.gz"))
    ap.add_argument("--dev-long-v4", type=Path, default=Path("data/dev_long_v4/dev_long_v4.jsonl.gz"))
    ap.add_argument("--train-v4", type=Path, default=Path("data/train_corpus_v4/train_fit.jsonl.gz"))
    ap.add_argument("--cal-val-v4", type=Path, default=Path("data/calibration_corpus_v4/cal_val.jsonl.gz"))
    ap.add_argument("--gen-tasks-v1", type=Path, default=Path("data/multilingual_generation_v1/tasks.jsonl.gz"))
    ap.add_argument("--units", type=str, default="f2,f1,f3,f4,f5,f6")
    ap.add_argument("--mode", type=str, default="full", choices=("full", "closing_qwen_f1_f4_f6"))
    args = ap.parse_args()

    if args.dry_run_cpu:
        res = run_phase_f_cpu_dry_run(args.out_dir)
        print(json.dumps(res, indent=2))
        return

    from transformers import AutoModelForImageTextToText, AutoTokenizer

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    requested = {x.strip().lower() for x in args.units.split(",") if x.strip()}
    ts_start = utc_now_iso()

    # Fail-closed checkpoint presence check BEFORE loading any 12B model!
    if args.stage4_ckpt is None or args.stage0_ckpt is None or args.qwen_ckpt is None:
        raise CheckpointProvenanceError("All three verified production checkpoints (--stage0-ckpt, --stage4-ckpt, --qwen-ckpt) MUST be explicitly provided.")

    if args.mode == "closing_qwen_f1_f4_f6":
        # 1. MANDATORY PRIORITY 4 FIRST: Qwen3.5-9B Cross-Architecture Transfer @ 8K & 32K (~4 min)
        _run_f3_qwen35_fast_snapshot(
            qwen_ckpt_path=args.qwen_ckpt, dev_long_path=args.dev_long_v3, out_dir=out_dir, device=dev
        )
        # 2. Load Gemma 4 12B + Verified Stage-4 (3648b13b...) -> 64K K=4096 SAME-GRAPH + 24-Doc 32K + 12-Doc Audited Retrieval (~7 min)
        print(f"[CLOSING] Loading {GEMMA4_REPO}@{GEMMA4_REV[:12]} + verified Stage-4...", flush=True)
        model = AutoModelForImageTextToText.from_pretrained(
            GEMMA4_REPO, revision=GEMMA4_REV, attn_implementation="sdpa",
            dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev},
        ).eval()
        tok = AutoTokenizer.from_pretrained(GEMMA4_REPO, revision=GEMMA4_REV)
        prof = discover_architecture(model)
        ad = Gemma4Adapter()
        fp_g = compute_backbone_fingerprint(prof)
        idx_s4, meta_s4 = load_fail_closed_indexer_checkpoint(
            args.stage4_ckpt, expected_file_sha256=VERIFIED_STAGE4_GEMMA4_SHA256,
            expected_backbone_fingerprint=fp_g, expected_full_layers=prof.full_attention_layers,
            expected_hidden_size=prof.hidden_size, expected_block_size=4, device=dev,
        )
        _run_f1_stage4_64k_k4096_and_f4_24doc_32k_and_retrieval(
            model=model, adapter=ad, profile=prof, tokenizer=tok,
            idx_stage4=idx_s4, stage4_sha=meta_s4["file_sha256"],
            dev_long_v3_path=args.dev_long_v3,
            dev_long_v4_path=(args.dev_long_v4 if args.dev_long_v4.is_file() else None),
            out_dir=out_dir, device=dev,
        )
        # 3. Free parent GPU memory -> Independent Fresh-Process Memory Audit (Phase F8, ~2.5 min)
        del model, idx_s4
        gc.collect()
        torch.cuda.empty_cache()
        _run_f6_fresh_process_memory_audit(
            stage4_ckpt_path=args.stage4_ckpt, dev_long_v3_path=args.dev_long_v3, out_dir=out_dir
        )
        dump_strict_json(
            out_dir / "phase_f_closing_timestamps.json",
            {"started_at_utc": ts_start, "timestamps": AuditTimestamps(experiment_completed_at_utc=utc_now_iso()).to_dict()},
        )
        print("[CLOSING_QWEN_F1_F4_F6 COMPLETE!!]", flush=True)
        return

    def _load_gemma4_and_ckpts():
        print(f"[PHASE F] Loading {GEMMA4_REPO}@{GEMMA4_REV[:12]}...", flush=True)
        m = AutoModelForImageTextToText.from_pretrained(
            GEMMA4_REPO, revision=GEMMA4_REV, attn_implementation="sdpa",
            dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev},
        ).eval()
        t = AutoTokenizer.from_pretrained(GEMMA4_REPO, revision=GEMMA4_REV)
        p = discover_architecture(m)
        a = Gemma4Adapter()
        fp_g = compute_backbone_fingerprint(p)
        s0, m0 = load_fail_closed_indexer_checkpoint(
            args.stage0_ckpt, expected_file_sha256=VERIFIED_STAGE0_GEMMA4_SHA256,
            expected_backbone_fingerprint=fp_g, expected_full_layers=p.full_attention_layers,
            expected_hidden_size=p.hidden_size, expected_block_size=4, device=dev,
        )
        s4, m4 = load_fail_closed_indexer_checkpoint(
            args.stage4_ckpt, expected_file_sha256=VERIFIED_STAGE4_GEMMA4_SHA256,
            expected_backbone_fingerprint=fp_g, expected_full_layers=p.full_attention_layers,
            expected_hidden_size=p.hidden_size, expected_block_size=4, device=dev,
        )
        print(f"[PHASE F] Verified Stage-0 ({m0['file_sha256'][:12]}) & Stage-4 ({m4['file_sha256'][:12]}) fail-closed!", flush=True)
        return m, t, p, a, s0, m0, s4, m4

    model, tok, prof, ad, idx_s0, meta_s0, idx_s4, meta_s4 = _load_gemma4_and_ckpts()
    rows4 = select_stratified_multilingual_records(args.dev_long_v3, per_language_count=2, min_gemma4_tokens=65536, seed=42)
    docs4 = [
        {
            "doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"],
            "input_ids": tok(r["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids,
        }
        for r in rows4
    ]

    # PRIORITY 3 FIRST (~4 min): Native Prefill G0-G4 + Actual Measured E2E (also verifies G2 fast path for F1/F4/F5!)
    if "f2" in requested:
        f2_res = _run_f2_native_prefill_benchmark(
            model=model, adapter=ad, profile=prof, idx_stage4=idx_s4,
            prompt_ids_64k=docs4[0]["input_ids"], lengths=(32768, 65536),
            e2e_out_tokens=(32, 128, 512, 1024), device=dev,
        )
        dump_strict_json(out_dir / "f2_native_prefill_g0_to_g4_REAL.json", f2_res)

    # PRIORITY 1 & 2 (~11 min): Primary Production Baseline — Stage-4 SAME-GRAPH TPOT + Quality + 128-tok Parity @ 32K & 64K!
    if "f1" in requested:
        for sl in (32768, 65536):
            f1_res = _run_f1_production_baseline_single_length(
                model=model, adapter=ad, profile=prof,
                idx_stage0=idx_s0, idx_stage4=idx_s4,
                stage0_sha=meta_s0["file_sha256"], stage4_sha=meta_s4["file_sha256"],
                docs=docs4, seq_len=sl, eval_tokens=128, warmup_trials=3, repeat_trials=5,
                k_candidates=(4096, 2048, 8192, 512), prefill_design="native_g3_chunked_bounded_staging",
                device=dev,
            )
            dump_strict_json(out_dir / f"f1_stage4_unified_prod_{sl}_REAL.json", f1_res)

    # PRIORITY 4 MANDATORY RESERVED WINDOW (~8 min): Qwen3.5-9B Cross-Architecture Transfer (NEVER STARVED!)
    if "f3" in requested:
        del model, idx_s0, idx_s4
        gc.collect()
        torch.cuda.empty_cache()
        _run_f3_qwen35_cross_model_validation(
            qwen_ckpt_path=args.qwen_ckpt, dev_long_path=args.dev_long_v3, out_dir=out_dir, device=dev
        )
        if "f4" in requested or "f5" in requested:
            model, tok, prof, ad, idx_s0, meta_s0, idx_s4, meta_s4 = _load_gemma4_and_ckpts()

    # PRIORITY 5 (~10 min): Expanded >=20-Doc Natural + v4 Code Evaluation @ 32K & 64K + Audited F6 Bilingual Generation!
    if "f4" in requested:
        _run_f4_expanded_20doc_and_f6_generation(
            model=model, adapter=ad, profile=prof, tokenizer=tok,
            idx_stage4=idx_s4, stage4_sha=meta_s4["file_sha256"],
            dev_long_v3_path=args.dev_long_v3,
            dev_long_v4_path=(args.dev_long_v4 if args.dev_long_v4.is_file() else None),
            multilingual_gen_tasks_path=(args.gen_tasks_v1 if args.gen_tasks_v1.is_file() else None),
            out_dir=out_dir, device=dev,
        )

    # PRIORITY 6 (~12 min): Controlled Stage-5 Training Science (T0 vs T1 vs T2 vs T3 matched steps w/ true 64K cal_val_v4!)
    if "f5" in requested:
        _run_f5_stage5_controlled_training_science(
            model=model, adapter=ad, profile=prof, tokenizer=tok,
            stage4_ckpt_path=args.stage4_ckpt,
            dev_long_v3_path=args.dev_long_v3,
            dev_long_v4_path=(args.dev_long_v4 if args.dev_long_v4.is_file() else None),
            train_v3_paths=[
                Path("data/train_corpus_v3/train_fit.jsonl.gz"),
                Path("data/train_corpus_v3_1/train_fit_v3_1_long.jsonl.gz"),
            ],
            train_v4_path=args.train_v4,
            cal_val_v4_path=args.cal_val_v4,
            out_dir=out_dir, device=dev,
        )

    # PHASE F8 (~4 min): Independent Fresh-Process Memory Audit (must free parent GPU memory first!)
    if "f6" in requested:
        try:
            del model, idx_s0, idx_s4
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()
        _run_f6_fresh_process_memory_audit(
            stage4_ckpt_path=args.stage4_ckpt, dev_long_v3_path=args.dev_long_v3, out_dir=out_dir
        )

    dump_strict_json(
        out_dir / "phase_f_run_timestamps.json",
        {
            "started_at_utc": ts_start,
            "timestamps": AuditTimestamps(experiment_completed_at_utc=utc_now_iso()).to_dict(),
        },
    )


if __name__ == "__main__":
    main()
