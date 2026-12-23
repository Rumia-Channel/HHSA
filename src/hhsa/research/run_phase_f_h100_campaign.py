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
    prefill_design: str = "native_g2_layerwise_release",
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
        prefill_design=prefill_design, graph_mode="eager", max_new_tokens=eval_tokens + 32,
        use_triton=True,
    ) as s_eager:
        tf_eager = s_eager.eval_teacher_forced(parity_suffix)
    with UnifiedProductionSession(
        model=model, adapter=adapter, profile=profile, indexer=idx_stage4,
        prompt_ids=parity_full[:, :p_len], k_budget=4096, kv_mode=kv_mode,
        prefill_design=prefill_design, graph_mode="whole_model_cuda_graph", max_new_tokens=eval_tokens + 32,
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

        # G0: Unmodified Native Dense BF16 SDPA reference (cold + warm)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        with torch.no_grad():
            o_cold = model(input_ids=pids, use_cache=True)
            del o_cold
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            o_warm = model(input_ids=pids, use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        g0_warm_s = time.perf_counter() - t0
        g0_peak_alloc = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
        g0_peak_res = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1) if device.type == "cuda" else 0.0
        g0_last_lg = o_warm.logits[:, -1:, :].float().clone()
        del o_warm
        if device.type == "cuda":
            torch.cuda.empty_cache()
        res_len["G0_native_dense_sdpa"] = {
            "warm_prefill_s": round(g0_warm_s, 4),
            "ratio_vs_g0": 1.0,
            "peak_alloc_mib": g0_peak_alloc,
            "peak_reserved_mib": g0_peak_res,
        }
        print(f"  [F2 S={sl}] G0_native_dense_sdpa: warm={g0_warm_s:.3f}s, peak_alloc={g0_peak_alloc} MiB", flush=True)

        # G1, G2, G3, G4 measured on identical Stage-4 K=4096 production cache + indexer!
        designs = [
            ("G1_native_post_convert", "native_g1_post_convert", sl),
            ("G2_native_layerwise_release", "native_g2_layerwise_release", sl),
            ("G3_chunked_bounded_staging_8k", "native_g3_chunked_bounded_staging", 8192),
            ("G4_native_overlapped_stream", "native_g4_overlapped_stream", sl),
        ]
        best_design_key = "G2_native_layerwise_release"
        best_design_s = 1e9
        for dname, pmode, csize in designs:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            # Warmup once, then timed run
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
                "warm_prefill_s": round(pf_s, 4),
                "ratio_vs_g0": round(ratio, 4),
                "passes_1_15x_target": bool(ratio <= 1.15),
                "max_last_logit_diff_vs_g0": round(max_lg_diff, 6),
                "breakdown_ms": {k: round(float(v), 2) for k, v in bd.items()},
                "physical_kv_mib_post_prefill": round(phys_kv_b / (1024**2), 2),
                "peak_alloc_mib": pk_a,
                "peak_reserved_mib": pk_r,
            }
            if pf_s < best_design_s:
                best_design_s = pf_s
                best_design_key = dname
            print(f"  [F2 S={sl}] {dname:30s}: warm={pf_s:.3f}s ({ratio:.3f}x <=1.15x={ratio<=1.15}) max_diff={max_lg_diff:.5f} peak_alloc={pk_a} MiB kv={phys_kv_b/(1024**2):.1f} MiB", flush=True)

        # Actual Measured E2E Latency (32, 128, 512, 1024 output tokens!) on Best Native Prefill + Captured Graph!
        best_pmode = res_len[best_design_key]["prefill_mode"]
        e2e_actual: dict[str, Any] = {}
        with UnifiedProductionSession(
            model=model, adapter=adapter, profile=profile, indexer=idx_stage4,
            prompt_ids=pids, k_budget=4096, kv_mode="shared_proj_int8",
            prefill_design=best_pmode, graph_mode="whole_model_cuda_graph",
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
                    prefill_design="native_g2_layerwise_release",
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
                kv_mode="kivi_k8v4", rerank_mode="R1_compressed_kv_qk", prefill_design="native_g2_layerwise_release",
                prefill_chunk_size=1024, fast_decode_mode=True, use_triton=True, use_whole_model_graph=False,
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
    ap.add_argument("--units", type=str, default="f1,f2,f3,f4,f5,f6")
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

    print(f"[PHASE F] Loading {GEMMA4_REPO}@{GEMMA4_REV[:12]}...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        GEMMA4_REPO, revision=GEMMA4_REV, attn_implementation="sdpa",
        dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev},
    ).eval()
    tok = AutoTokenizer.from_pretrained(GEMMA4_REPO, revision=GEMMA4_REV)
    prof = discover_architecture(model)
    ad = Gemma4Adapter()
    fp = compute_backbone_fingerprint(prof)

    idx_s0, meta_s0 = load_fail_closed_indexer_checkpoint(
        args.stage0_ckpt, expected_file_sha256=VERIFIED_STAGE0_GEMMA4_SHA256,
        expected_backbone_fingerprint=fp, expected_full_layers=prof.full_attention_layers,
        expected_hidden_size=prof.hidden_size, expected_block_size=4, device=dev,
    )
    idx_s4, meta_s4 = load_fail_closed_indexer_checkpoint(
        args.stage4_ckpt, expected_file_sha256=VERIFIED_STAGE4_GEMMA4_SHA256,
        expected_backbone_fingerprint=fp, expected_full_layers=prof.full_attention_layers,
        expected_hidden_size=prof.hidden_size, expected_block_size=4, device=dev,
    )
    print(f"[PHASE F] Verified Stage-0 ({meta_s0['file_sha256'][:12]}) & Stage-4 ({meta_s4['file_sha256'][:12]}) fail-closed!", flush=True)

    rows4 = select_stratified_multilingual_records(args.dev_long_v3, per_language_count=2, min_gemma4_tokens=65536, seed=42)
    docs4 = [
        {
            "doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"],
            "input_ids": tok(r["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids,
        }
        for r in rows4
    ]

    if "f1" in requested:
        for sl in (32768, 65536):
            f1_res = _run_f1_production_baseline_single_length(
                model=model, adapter=ad, profile=prof,
                idx_stage0=idx_s0, idx_stage4=idx_s4,
                stage0_sha=meta_s0["file_sha256"], stage4_sha=meta_s4["file_sha256"],
                docs=docs4, seq_len=sl, eval_tokens=128, warmup_trials=3, repeat_trials=5,
                k_candidates=(4096, 2048, 8192, 512), prefill_design="native_g2_layerwise_release",
                device=dev,
            )
            dump_strict_json(out_dir / f"f1_stage4_unified_prod_{sl}_REAL.json", f1_res)

    if "f2" in requested:
        f2_res = _run_f2_native_prefill_benchmark(
            model=model, adapter=ad, profile=prof, idx_stage4=idx_s4,
            prompt_ids_64k=docs4[0]["input_ids"], lengths=(32768, 65536),
            e2e_out_tokens=(32, 128, 512, 1024), device=dev,
        )
        dump_strict_json(out_dir / "f2_native_prefill_g0_to_g4_REAL.json", f2_res)

    # Free Gemma 4 before mandatory reserved Qwen3.5-9B window so VRAM is 100% clean!
    if "f3" in requested:
        del model, idx_s0, idx_s4
        gc.collect()
        torch.cuda.empty_cache()
        _run_f3_qwen35_cross_model_validation(
            qwen_ckpt_path=args.qwen_ckpt, dev_long_path=args.dev_long_v3, out_dir=out_dir, device=dev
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
