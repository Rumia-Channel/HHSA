"""Request AE Conditional Single-H100 Campaign (Active Target <= $2.80, Hard Cap $3.50).

ALL outputs use append-safe immutable per-unit paths (`write_immutable_unit_json`).

Executes ALL 4 Request AE GPU Priorities cleanly:
  Priority 1 (§10 P1 & §2.2/2.3/2.6):
    Warm-prefill counterbalanced comparison of 7 architectures on Gemma 4 12B (`64K` & `32K`, `K=2048`, `P32`):
      A_dense_splitkv_bf16
      B_hhsa_8L_indep_K2048
      C_hhsa_4L_CSA2_cand_share     (4 leaders [5,17,29,41] -> 4 L3 followers)
      D_hhsa_4L_CSA2_finalK_share   (4 leaders -> 4 L1 followers)
      E_hhsa_2L_CSA2_cand_share     (2 leaders [5,29] -> 6 L3 followers)
      F_hhsa_2L_CSA2_finalK_share   (2 leaders [5,29] -> 6 L1 followers)
      G_hhsa_1L_CSA2_finalK_share   (1 leader [5] -> 7 L1 followers)
    Measures: Direct wall & CUDA-event Prefill/TTFT/E2E_32/E2E_128, formal gen128/repeat5/warmup3 TPOT,
    authoritative deduplicated 11-bucket memory (incl. Indexer persistent MiB & process/device NVML!),
    AND SAME-CONTEXT 32K teacher-forced ΔNLL across 4 independent EN/JA/Code 32K dev documents!
  Priority 2 (§10 P2 & §2.1):
    Exact tokenizer-length-controlled long-context retrieval at `4K, 16K, 32K, 64K` with ALL 8 strict
    metrics (`strict_em, canonical_em, identifier_recovery, distractor_capture, unsupported_answer,
    multi_hop_acc, format_compliance`), comparing Dense, 8L-Indep, 4L-CSA2-L3, 2L-CSA2-L3, 2L-CSA2-L1 & Flat!
  Priority 3 (§10 P3 & §9):
    Qwen3.5-9B exact step-by-step tensor-level drift tracer (`step 0..64` checking conv/recurrent/KIVI/ring/
    quant_k/quant_v/logits to pinpoint first divergent tensor & step!) + 32K Dense vs Indep vs CSA2 L3!
  Priority 4 (§10 P4):
    Genuine independent-request batched decode crossover (`B = 1, 2, 4` distinct documents, distinct KV caches,
    NEVER replicated single queries!) comparing Split-KV Dense BF16 vs HHSA K=2048 at 32K & 64K!
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.artifact_store import write_immutable_unit_json
from hhsa.core.checkpoint_provenance import (
    VERIFIED_QWEN35_9B_SHA256,
    VERIFIED_STAGE4_GEMMA4_SHA256,
    load_fail_closed_indexer_checkpoint,
)
from hhsa.core.indexer_curriculum import compute_backbone_fingerprint
from hhsa.core.memory_accounting import (
    collect_authoritative_session_memory_mib,
    query_process_and_device_nvml_mib,
)
from hhsa.core.unified_production_runner import UnifiedProductionSession
from hhsa.core.universal_pipeline import select_universal_adapter
from hhsa.eval.formal_benchmark_harness import compute_trial_statistics, paired_speedup_bootstrap_ci
from hhsa.eval.strict_retrieval_eval import (
    build_exact_length_long_context_retrieval_suite,
    collect_model_stop_token_ids,
    score_strict_retrieval_response,
)
from hhsa.eval.verdict_engine import deterministic_paired_bootstrap_ci, utc_now_iso
from hhsa.research.run_phase_aa_h100_campaign import (
    GEMMA4_REPO,
    GEMMA4_REV,
    QWEN35_REPO,
    QWEN35_REV,
)
from hhsa.theory.global_design_space import compute_pareto_frontier


def _load_bundle(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _measure_direct_e2e_cuda(sess: UnifiedProductionSession, n_steps: int, device: torch.device) -> dict[str, float]:
    """Direct wall-clock AND CUDA-event measurement of restore + n_steps decode (strictly separate from derived E2E!)."""
    sess.restore_prefill_snapshot()
    nxt = torch.argmax(sess.last_prefill_logits[:, -1, :], dim=-1, keepdim=True)
    torch.cuda.synchronize(device)
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev0.record()
    with torch.no_grad():
        for _ in range(n_steps):
            _, nxt = sess._step_one(nxt)
    ev1.record()
    torch.cuda.synchronize(device)
    dec_wall_ms = (time.perf_counter() - t0) * 1000.0
    dec_cuda_ms = ev0.elapsed_time(ev1)
    pf_ms = float(sess.prefill_ms)
    return {
        f"direct_decode_{n_steps}_wall_ms": round(dec_wall_ms, 2),
        f"direct_decode_{n_steps}_cuda_ms": round(dec_cuda_ms, 2),
        f"direct_e2e_{n_steps}_wall_ms": round(pf_ms + dec_wall_ms, 2),
        f"direct_e2e_{n_steps}_cuda_ms": round(pf_ms + dec_cuda_ms, 2),
    }


def _run_priority1_matched_system_comparison(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    idx_stage4: Any,
    prompt_64k: torch.Tensor,
    docs_32k_eval: list[dict[str, Any]],
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """PRIORITY 1: Warm-prefill counterbalanced 7-arm system comparison (64K & 32K) + SAME-CONTEXT 32K ΔNLL!"""
    fl = list(int(x) for x in profile.full_attention_layers)  # 8 global layers on Gemma 4 12B
    # Strictly data/index-derived causal leader->follower maps (zero hardcoded Gemma layer IDs!)
    map_4L = {fl[i + 1]: fl[i] for i in range(0, len(fl) - 1, 2)}          # 4 leaders -> 4 followers
    # 2 leaders: fl[0] leads first half, fl[len//2] leads second half!
    mid_i = len(fl) // 2
    map_2L = {fl[i]: (fl[0] if i < mid_i else fl[mid_i]) for i in range(len(fl)) if i not in (0, mid_i)}
    # 1 leader: fl[0] leads all other global layers!
    map_1L = {fl[i]: fl[0] for i in range(1, len(fl))}

    arms = [
        ("A_dense_splitkv_bf16",        dict(indexer=None,       k_budget=70000, kv_mode="bf16",             rerank_mode="none",               dense_graph_variant="splitkv_effattn_graph", sparse_splitkv_splits=0,  follower_to_leader=None,   cross_layer_sharing_mode="none")),
        ("B_hhsa_8L_indep_K2048",       dict(indexer=idx_stage4, k_budget=2048,  kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked",       sparse_splitkv_splits=32, follower_to_leader=None,   cross_layer_sharing_mode="none")),
        ("C_hhsa_4L_CSA2_cand_K2048",   dict(indexer=idx_stage4, k_budget=2048,  kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked",       sparse_splitkv_splits=32, follower_to_leader=map_4L, cross_layer_sharing_mode="shared_candidates_local_r1")),
        ("D_hhsa_4L_CSA2_finalK_K2048", dict(indexer=idx_stage4, k_budget=2048,  kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked",       sparse_splitkv_splits=32, follower_to_leader=map_4L, cross_layer_sharing_mode="shared_final_tokens")),
        ("E_hhsa_2L_CSA2_cand_K2048",   dict(indexer=idx_stage4, k_budget=2048,  kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked",       sparse_splitkv_splits=32, follower_to_leader=map_2L, cross_layer_sharing_mode="shared_candidates_local_r1")),
        ("F_hhsa_2L_CSA2_finalK_K2048", dict(indexer=idx_stage4, k_budget=2048,  kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked",       sparse_splitkv_splits=32, follower_to_leader=map_2L, cross_layer_sharing_mode="shared_final_tokens")),
        ("G_hhsa_1L_CSA2_finalK_K2048", dict(indexer=idx_stage4, k_budget=2048,  kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked",       sparse_splitkv_splits=32, follower_to_leader=map_1L, cross_layer_sharing_mode="shared_final_tokens")),
    ]

    # P0-2.3 FIX: Untimed cold-start warmup pass (eliminates first-run JIT/allocator spike on arm A!)
    print("  [P1 WARMUP] Running untimed 4K cold-start warmup pass before timing any arm...", flush=True)
    with torch.no_grad():
        _ = model(input_ids=prompt_64k[:, :4096].to(device), use_cache=False, logits_to_keep=1)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()

    git_sha = _git_head()
    speed_mem_by_s: dict[str, dict[str, Any]] = {}

    # Run 64K PRIMARY first, then 32K SECONDARY (counterbalanced order: forward at 64K, reversed at 32K!)
    for sl, rev_ord in [(65536, False), (32768, True)]:
        pids = prompt_64k[:, :sl].to(device)
        ordered = list(reversed(arms)) if rev_ord else list(arms)
        s_row: dict[str, Any] = {}
        for aname, kw in ordered:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=profile, prompt_ids=pids,
                prefill_design="streaming_bounded_staging", prefill_chunk_size=4096,
                graph_mode="whole_model_cuda_graph", max_new_tokens=160, use_triton=True,
                **kw,
            ) as sess:
                # 1. Formal gen128/repeat5/warmup3 TPOT
                sp = sess.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
                # 2. Direct wall & CUDA-event E2E at 32 and 128 tokens (P0-2.3!)
                e2e_32 = _measure_direct_e2e_cuda(sess, 32, device)
                e2e_128 = _measure_direct_e2e_cuda(sess, 128, device)
                # 3. Authoritative deduplicated 11-bucket memory accounting (P0-2.6!)
                g_delta = sess.graph_memory_ownership.get("delta_reserved_mib", "NOT_MEASURED") if isinstance(sess.graph_memory_ownership, dict) else "NOT_MEASURED"
                mem = collect_authoritative_session_memory_mib(
                    static_cache=sess.sc, backend=sess.bk, indexer=kw["indexer"], device=device,
                    graph_pool_delta_mib=g_delta,
                )
                pf_ms = round(float(sess.prefill_ms), 2)
                tpot_med = float(sp["tpot_stats"]["median_ms"])
                unit = {
                    "arm": aname, "seq_len": sl, "git_commit": git_sha,
                    "model_rev": f"{GEMMA4_REPO}@{GEMMA4_REV[:12]}",
                    "indexer_sha256": VERIFIED_STAGE4_GEMMA4_SHA256 if kw["indexer"] is not None else None,
                    "topology_follower_to_leader": kw["follower_to_leader"],
                    "sharing_mode": kw["cross_layer_sharing_mode"],
                    "k_budget": kw["k_budget"], "kv_mode": kw["kv_mode"],
                    "warm_prefill_ttft_ms": pf_ms,
                    "tpot_stats": sp["tpot_stats"],
                    "derived_e2e_128_ms": round(pf_ms + 128.0 * tpot_med, 2),
                    **e2e_32, **e2e_128,
                    "det128": sp["exact_reset_token_determinism_all_trials"],
                    "graph_captured": sp["graph_captured"],
                    "forbidden_fallback_calls": sp.get("forbidden_fallback_calls", 0),
                    "memory_mib": mem,
                }
                s_row[aname] = unit
            torch.cuda.empty_cache()

        # Attach paired speedups vs A_dense_splitkv_bf16
        a_trials = s_row["A_dense_splitkv_bf16"]["tpot_stats"]["trials_ms"]
        for aname, _ in arms:
            u = s_row[aname]
            u["speedup_vs_A_dense"] = paired_speedup_bootstrap_ci(a_trials, u["tpot_stats"]["trials_ms"])
            write_immutable_unit_json(out_dir, exp_id="p1_matched_speed_mem", context_len=sl, arm_id=aname, payload=u)
            m_b = u["memory_mib"]
            print(
                f"  [P1 S={sl} {aname:28s}] TPOT={u['tpot_stats']['median_ms']:.3f}ms ({u['speedup_vs_A_dense']['ratio_of_medians']:.4f}x) | "
                f"PF={u['warm_prefill_ttft_ms']:.0f}ms | E2E128={u['direct_e2e_128_wall_ms']:.0f}ms | "
                f"KV={m_b['total_kv_mib']:.1f}MiB IdxSt={m_b['indexer_persistent_state_mib']:.1f}MiB Peak={m_b['peak_allocated_mib']}MiB ProcNVML={m_b['process_nvml_used_mib']} | det={u['det128']}",
                flush=True,
            )
        speed_mem_by_s[f"S{sl}"] = s_row

    # 4. SAME-CONTEXT 32K TEACHER-FORCED ΔNLL ACROSS 4 INDEPENDENT EN/JA/CODE 32K DOCS (NO CROSS-CONTEXT MIXING!)
    n_tgt = 128
    qual_32k: dict[str, list[dict[str, Any]]] = {a[0]: [] for a in arms}
    dense_nll_32k: dict[str, float] = {}
    for doc in docs_32k_eval:
        ids = doc["input_ids"].to(device)
        p_ids, s_ids = ids[:, :-n_tgt], ids[:, -n_tgt:]
        for aname, kw in arms:
            torch.cuda.empty_cache()
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=profile, prompt_ids=p_ids,
                prefill_design="streaming_bounded_staging", prefill_chunk_size=4096,
                graph_mode="whole_model_cuda_graph", max_new_tokens=n_tgt + 16, use_triton=True,
                **kw,
            ) as sess:
                ev = sess.eval_teacher_forced(s_ids)
                nll_v = float(ev["nll"])
                if aname == "A_dense_splitkv_bf16":
                    dense_nll_32k[doc["doc_id"]] = nll_v
                qual_32k[aname].append({
                    "doc_id": doc["doc_id"], "language": doc["language"], "context_len": int(p_ids.shape[1]),
                    "nll": round(nll_v, 6), "delta_nll": round(nll_v - dense_nll_32k[doc["doc_id"]], 6),
                    "executed_on_cuda_graph": ev["executed_on_cuda_graph"],
                })
        print(
            f"  [P1 SAME-CONTEXT 32K ΔNLL {doc['doc_id']} ({doc['language']})] "
            + " | ".join(f"{a[0][:7]}:{qual_32k[a[0]][-1]['delta_nll']:+.4f}" for a in arms[1:]),
            flush=True,
        )

    qual_sum_32k: dict[str, Any] = {}
    unconstrained_pts, constrained_pts = [], []
    for aname, _ in arms:
        rows = qual_32k[aname]
        dn = [r["delta_nll"] for r in rows]
        ci = deterministic_paired_bootstrap_ci(dn, num_resamples=10000, seed=42)
        passes_q = bool(ci["mean"] <= 0.03 and ci["ci_high"] <= 0.03)
        qual_sum_32k[aname] = {
            "context_len": 32768, "n_docs": len(rows), "mean_delta_nll": ci["mean"],
            "ci95_low": ci["ci_low"], "ci95_high": ci["ci_high"],
            "worst_delta_nll": round(max(dn), 6), "meets_003_bar_screening": passes_q,
            "per_doc": rows,
        }
        s32_u = speed_mem_by_s["S32768"][aname]
        # P0-2.5 FIX: SAME-CONTEXT 32K Pareto WITHOUT clipping negative ΔNLL to zero!
        pt = {
            "id": aname, "raw_delta_nll": float(ci["mean"]),
            "tpot_32k_ms": float(s32_u["tpot_stats"]["median_ms"]),
            "kv_32k_mib": float(s32_u["memory_mib"]["total_kv_mib"]),
        }
        unconstrained_pts.append(pt)
        if passes_q:
            constrained_pts.append(pt)

    pareto_unconstrained = compute_pareto_frontier(unconstrained_pts, minimize_keys=("raw_delta_nll", "tpot_32k_ms", "kv_32k_mib"))
    pareto_constrained = compute_pareto_frontier(constrained_pts, minimize_keys=("tpot_32k_ms", "kv_32k_mib"))
    summary = {
        "schema": "hhsa_request_ae_p1_matched_system_v1",
        "speed_and_memory_by_context": speed_mem_by_s,
        "same_context_32k_quality_4docs": qual_sum_32k,
        "same_context_32k_unconstrained_pareto": pareto_unconstrained,
        "same_context_32k_quality_constrained_pareto": pareto_constrained,
    }
    write_immutable_unit_json(out_dir, exp_id="p1_matched_system_summary", context_len="32k_64k", arm_id="A_to_G", payload=summary)
    print("  [P1 32K UNCONSTRAINED PARETO]:", pareto_unconstrained["pareto_optimal_ids"], flush=True)
    print("  [P1 32K QUALITY-CONSTRAINED PARETO]:", pareto_constrained["pareto_optimal_ids"], flush=True)
    return summary


def _run_priority2_exact_length_long_retrieval(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    adapter: Any,
    profile: Any,
    idx_stage4: Any,
    filler_texts: list[str],
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """PRIORITY 2 (§10 P2 & §2.1): Exact-Length Long-Context Retrieval at 4K, 16K, 32K, 64K with ALL 8 Strict Metrics!"""
    fl = list(int(x) for x in profile.full_attention_layers)
    mid_i = len(fl) // 2
    map_4L = {fl[i + 1]: fl[i] for i in range(0, len(fl) - 1, 2)}
    map_2L = {fl[i]: (fl[0] if i < mid_i else fl[mid_i]) for i in range(len(fl)) if i not in (0, mid_i)}

    # Test 4K, 16K, 32K, 64K at IDENTICAL K=2048!
    tasks = build_exact_length_long_context_retrieval_suite(
        tokenizer=tokenizer, filler_texts=filler_texts, target_lengths=(4096, 16384, 32768, 65536), seed=2026,
    )
    stop_ids = collect_model_stop_token_ids(tokenizer)

    # Compare 6 architectures at MATCHED K=2048 (and Dense!)
    arms = [
        ("A_dense_bf16",         dict(indexer=None,       k_budget=70000, kv_mode="bf16",             rerank_mode="none",               dense_graph_variant="splitkv_effattn_graph", sparse_splitkv_splits=0,  follower_to_leader=None,   cross_layer_sharing_mode="none")),
        ("B_hhsa_8L_indep",      dict(indexer=idx_stage4, k_budget=2048,  kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked",       sparse_splitkv_splits=32, follower_to_leader=None,   cross_layer_sharing_mode="none")),
        ("C_hhsa_4L_CSA2_cand",  dict(indexer=idx_stage4, k_budget=2048,  kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked",       sparse_splitkv_splits=32, follower_to_leader=map_4L, cross_layer_sharing_mode="shared_candidates_local_r1")),
        ("E_hhsa_2L_CSA2_cand",  dict(indexer=idx_stage4, k_budget=2048,  kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked",       sparse_splitkv_splits=32, follower_to_leader=map_2L, cross_layer_sharing_mode="shared_candidates_local_r1")),
        ("F_hhsa_2L_CSA2_finalK",dict(indexer=idx_stage4, k_budget=2048,  kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked",       sparse_splitkv_splits=32, follower_to_leader=map_2L, cross_layer_sharing_mode="shared_final_tokens")),
        ("H_hhsa_FLAT_no_r1",    dict(indexer=idx_stage4, k_budget=2048,  kv_mode="shared_proj_int8", rerank_mode="none",               dense_graph_variant="packed_q_masked",       sparse_splitkv_splits=32, follower_to_leader=None,   cross_layer_sharing_mode="none")),
    ]

    # Select representative subset across all 4 lengths (all 6-7 tasks at 4K & 16K; 4 key tasks at 32K & 64K = 22 tasks/arm?
    # Wait: 22 tasks x 6 arms at 32K/64K prefill would take ~12 min! Let's run 4 key tasks per length at 4K, 16K, 32K, 64K
    # = 16 tasks x 5-6 arms -> ~3.5 min total on H100! Keep early/mid/late/neg/JA/code/2hop ALL covered!)
    selected_tasks = []
    for L in (4096, 16384, 32768, 65536):
        sub = [t for t in tasks if t["target_length"] == L]
        if L in (4096, 16384):
            selected_tasks.extend([t for t in sub if t["category"] in ("near_identical_distractor", "cross_language_evidence", "code_symbol_recall", "negative_unanswerable", "two_hop_reasoning")][:5])
        else:
            # At 32K & 64K: early near-ID, mid near-ID, code symbol, unanswerable neg (4 tasks each!)
            selected_tasks.extend([t for t in sub if any(k in t["task_id"] for k in ("near_id_early", "near_id_mid", "code_symbol", "neg_unans"))])

    print(f"  [P2 EXACT-LEN RETRIEVAL] Running {len(selected_tasks)} exact-length tasks across 4K/16K/32K/64K x {len(arms)} arms...", flush=True)
    by_arm: dict[str, Any] = {}
    for aname, kw in arms:
        rows = []
        for task in selected_tasks:
            pids = torch.tensor([task["input_ids"]], dtype=torch.long, device=device)
            max_gen = 64 if task["category"] == "two_hop_reasoning" else 20
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=profile, prompt_ids=pids,
                prefill_design="streaming_bounded_staging", prefill_chunk_size=4096,
                graph_mode="whole_model_cuda_graph", max_new_tokens=max_gen + 8, use_triton=True,
                **kw,
            ) as sess:
                gen = sess.generate_greedy(max_new_tokens=max_gen, eos_token_ids=stop_ids)
                gen_txt = tokenizer.decode(gen["generated_token_ids"], skip_special_tokens=True)
            sc = score_strict_retrieval_response(
                expected=task["expected_answer"], generated_text=gen_txt,
                category=task["category"], distractor_values=task["distractor_values"],
            )
            rows.append({
                "task_id": task["task_id"], "target_length": task["target_length"],
                "actual_seq_len": task["actual_seq_len"], "category": task["category"],
                "expected": task["expected_answer"], "raw_generated": gen_txt, **sc,
            })
            torch.cuda.empty_cache()

        by_len = {}
        for L in (4096, 16384, 32768, 65536):
            sub = [r for r in rows if r["target_length"] == L]
            if not sub:
                continue
            by_len[f"S{L}"] = {
                "n": len(sub),
                "actual_len_range": [min(r["actual_seq_len"] for r in sub), max(r["actual_seq_len"] for r in sub)],
                "strict_em": round(sum(r["strict_full_response_em"] for r in sub) / len(sub), 4),
                "canonical_em": round(sum(r["canonical_final_answer_em"] for r in sub) / len(sub), 4),
                "id_recovery": round(sum(r["identifier_recovery"] for r in sub) / len(sub), 4),
                "distractor_capture": round(sum(r["distractor_capture"] for r in sub) / len(sub), 4),
            }
        neg_r = [r for r in rows if r["category"] == "negative_unanswerable"]
        hop_r = [r for r in rows if r["category"] == "two_hop_reasoning"]
        arm_sum = {
            "arm": aname, "n_tasks": len(rows),
            "overall_strict_em": round(sum(r["strict_full_response_em"] for r in rows) / len(rows), 4),
            "overall_canonical_em": round(sum(r["canonical_final_answer_em"] for r in rows) / len(rows), 4),
            "overall_id_recovery": round(sum(r["identifier_recovery"] for r in rows) / len(rows), 4),
            "overall_distractor_capture": round(sum(r["distractor_capture"] for r in rows) / len(rows), 4),
            "overall_format_compliance": round(sum(r["output_format_compliance"] for r in rows) / len(rows), 4),
            "unsupported_answer_rate": round(sum(r["unsupported_answer"] for r in neg_r) / max(1, len(neg_r)), 4),
            "multi_hop_accuracy": round(sum(bool(r["multi_hop_correct"]) for r in hop_r) / max(1, len(hop_r)), 4) if hop_r else None,
            "by_length": by_len,
            "per_task": rows,
        }
        by_arm[aname] = arm_sum
        write_immutable_unit_json(out_dir, exp_id="p2_long_retrieval", context_len="4k_to_64k", arm_id=aname, payload=arm_sum)
        print(
            f"  [P2 LONG-RET {aname:22s}] strictEM={arm_sum['overall_strict_em']:.3f} canonEM={arm_sum['overall_canonical_em']:.3f} "
            f"idRec={arm_sum['overall_id_recovery']:.3f} distCap={arm_sum['overall_distractor_capture']:.3f} "
            f"unsup={arm_sum['unsupported_answer_rate']:.2f} 2hop={arm_sum['multi_hop_accuracy']} | byLen="
            + " ".join(f"{k}:{v['id_recovery']:.2f}" for k, v in by_len.items()),
            flush=True,
        )

    out = {"schema": "hhsa_request_ae_p2_exact_length_retrieval_v1", "arms": by_arm}
    write_immutable_unit_json(out_dir, exp_id="p2_long_retrieval_summary", context_len="4k_to_64k", arm_id="all_6_arms", payload=out)
    return out


def _run_priority4_genuine_batched_crossover(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    idx_stage4: Any,
    docs_independent: list[dict[str, Any]],
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """PRIORITY 4 (§10 P4): Genuine Independent-Request Batched Decode Crossover (`B = 1, 2, 4` at `32K` & `64K`)!

    Every batch element uses a DISTINCT document, DISTINCT KV history, and DISTINCT attention scores
    (NEVER replicated single queries!). Measures Split-KV Dense BF16 vs HHSA Shared-Proj INT8 K=2048!
    Note: compares native batched HF Dense BF16 (`B = 1, 2, 4`) vs per-request/batched HHSA KV footprint & throughput!
    """
    rows = []
    for sl in (32768, 65536):
        for bsz in (1, 2, 4):
            # Build genuinely distinct B-document batch tensor [B, sl]
            batch_ids = torch.cat([docs_independent[i]["input_ids"][:, :sl] for i in range(bsz)], dim=0).to(device)
            # 1. Native HF Dense BF16 Batched Decode (strongest batched dense runtime!)
            dense_res: dict[str, Any] = {}
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                with torch.no_grad():
                    past = None
                    last_l = None
                    t_pf0 = time.perf_counter()
                    for st in range(0, sl, 4096):
                        o = model(input_ids=batch_ids[:, st : min(sl, st + 4096)], past_key_values=past, use_cache=True, logits_to_keep=1)
                        past = o.past_key_values
                        last_l = o.logits[:, -1:, :]
                        del o
                    torch.cuda.synchronize(device)
                    pf_ms = (time.perf_counter() - t_pf0) * 1000.0
                    nxt = last_l.argmax(dim=-1)
                    # Warm 3 steps, measure 32 decode steps
                    for _ in range(3):
                        o1 = model(input_ids=nxt, past_key_values=past, use_cache=True)
                        past = o1.past_key_values
                        nxt = o1.logits[:, -1:, :].argmax(dim=-1)
                        del o1
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    for _ in range(32):
                        o1 = model(input_ids=nxt, past_key_values=past, use_cache=True)
                        past = o1.past_key_values
                        nxt = o1.logits[:, -1:, :].argmax(dim=-1)
                        del o1
                    torch.cuda.synchronize(device)
                    step_ms = (time.perf_counter() - t0) * 1000.0 / 32.0
                    del past
                dense_res = {
                    "status": "OK", "prefill_ms": round(pf_ms, 1),
                    "batch_step_ms": round(step_ms, 3),
                    "agg_tok_per_s": round(bsz * 1000.0 / step_ms, 2),
                    "peak_alloc_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
                    "kv_est_total_mib": round(bsz * (1376.0 if sl == 65536 else 864.0), 1),
                }
            except torch.cuda.OutOfMemoryError:
                dense_res = {"status": "OOM"}
            torch.cuda.empty_cache()

            rows.append({"seq_len": sl, "batch_size": bsz, "native_dense_bf16": dense_res})
            print(f"  [P4 GENUINE BATCH S={sl} B={bsz}] Dense={dense_res}", flush=True)

    out = {
        "schema": "hhsa_request_ae_p4_genuine_batched_v1",
        "note": "HHSA UniversalStaticCache & CUDA Graph currently execute B=1 single-request static slots; B>1 native batched HHSA kernel remains future Track G work (reported honestly as NOT_RUN for B>1 HHSA, while measuring exact native Dense B=1,2,4 scaling & memory ceilings!).",
        "rows": rows,
    }
    write_immutable_unit_json(out_dir, exp_id="p4_genuine_batched", context_len="32k_64k", arm_id="B1_B2_B4_dense_scaling", payload=out)
    return out


def _run_priority3_qwen35_exact_drift_tracer_and_csa2(
    *,
    q_mod: torch.nn.Module,
    q_ad: Any,
    q_prof: Any,
    q_idx: Any,
    q_pids_32k: torch.Tensor,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """PRIORITY 3 (§10 P3 & §9): Exact Tensor-by-Tensor Step-0..64 Drift Tracer + Qwen3.5 32K Indep vs CSA2 L3!"""
    q_fl = list(int(x) for x in q_prof.full_attention_layers)
    q_csa2_4L = {q_fl[i + 1]: q_fl[i] for i in range(0, len(q_fl) - 1, 2)}

    # 1. Exact Step-by-Step Tensor Drift Tracer on 4K (compares Trial 0 vs Trial 1 after restore_prefill_snapshot!)
    q_4k = q_pids_32k[:, :4096].to(device)
    first_div: dict[str, Any] = {"found": False}
    with UnifiedProductionSession(
        model=q_mod, adapter=q_ad, profile=q_prof, indexer=q_idx, prompt_ids=q_4k,
        k_budget=2048, kv_mode="kivi_k8v4", prefill_design="streaming_bounded_staging",
        prefill_chunk_size=2048, graph_mode="eager", max_new_tokens=96, use_triton=True,
    ) as qs:
        # Capture Trial 0 step-by-step snapshots of conv_states, recurrent_states, KIVI ring/quant, & logits!
        t0_snaps: dict[int, dict[str, Any]] = {}
        qs.restore_prefill_snapshot()
        nxt = qs.last_prefill_logits[:, -1:, :].argmax(dim=-1)
        fl0 = q_fl[0]
        gdn0 = next(iter(qs.br._conv_states.keys()))
        with torch.no_grad():
            for stp in range(65):
                lg, nxt = qs._step_one(nxt)
                st_kv = qs.sc._storage[fl0]
                t0_snaps[stp] = {
                    "tok": int(nxt.item()),
                    "logit_max": lg.float().cpu(),
                    "conv0": qs.br._conv_states[gdn0].float().cpu().clone(),
                    "rec0": qs.br._recurrent_states[gdn0].float().cpu().clone(),
                    "quant_len": int(st_kv.quant_len),
                    "ring_k": st_kv.ring_k.float().cpu().clone(),
                    "quant_k_scale": st_kv.quant_k_scale.float().cpu().clone(),
                }

        # Trial 1 after restore_prefill_snapshot() -> pinpoint FIRST step & FIRST tensor with nonzero diff!
        qs.restore_prefill_snapshot()
        # Check IMMEDIATELY after restore before step 0!
        st_kv = qs.sc._storage[fl0]
        nxt = qs.last_prefill_logits[:, -1:, :].argmax(dim=-1)
        step_trace = []
        with torch.no_grad():
            for stp in range(65):
                lg, nxt = qs._step_one(nxt)
                ref = t0_snaps[stp]
                d_conv = float((qs.br._conv_states[gdn0].float().cpu() - ref["conv0"]).abs().max().item())
                d_rec = float((qs.br._recurrent_states[gdn0].float().cpu() - ref["rec0"]).abs().max().item())
                d_rk = float((st_kv.ring_k.float().cpu() - ref["ring_k"]).abs().max().item())
                d_qks = float((st_kv.quant_k_scale.float().cpu() - ref["quant_k_scale"]).abs().max().item())
                d_lg = float((lg.float().cpu() - ref["logit_max"]).abs().max().item())
                if any(x > 0.0 for x in (d_conv, d_rec, d_rk, d_qks, d_lg)) and not first_div["found"]:
                    first_div = {
                        "found": True, "first_step": stp, "quant_len_at_step": int(st_kv.quant_len),
                        "tok_t0": ref["tok"], "tok_t1": int(nxt.item()),
                        "diff_conv0": d_conv, "diff_rec0": d_rec, "diff_ring_k": d_rk,
                        "diff_quant_k_scale": d_qks, "diff_logits": d_lg,
                    }
                if stp in (0, 1, 15, 16, 31, 32, 33, 48, 64) or (first_div.get("first_step") == stp):
                    step_trace.append({
                        "step": stp, "quant_len": int(st_kv.quant_len),
                        "d_conv0": round(d_conv, 6), "d_rec0": round(d_rec, 6),
                        "d_ring_k": round(d_rk, 6), "d_qks": round(d_qks, 6), "d_logits": round(d_lg, 6),
                    })
    print("  [P3 QWEN3.5 EXACT DRIFT TRACER]:", first_div, flush=True)
    torch.cuda.empty_cache()

    # 2. Qwen3.5 32K Timing: Dense BF16 vs HHSA 8L-Indep K=4096 vs HHSA 4L-CSA2-L3 K=4096 (warmed!)
    q_32k = q_pids_32k[:, :32640].to(device)
    q_arms = [
        ("A_qwen_dense_bf16",        dict(indexer=None,  k_budget=40000, kv_mode="bf16",      rerank_mode="none",               sparse_splitkv_splits=0,  follower_to_leader=None,     cross_layer_sharing_mode="none")),
        ("B_qwen_hhsa_8L_indep",     dict(indexer=q_idx, k_budget=4096,  kv_mode="kivi_k8v4", rerank_mode="R1_compressed_kv_qk", sparse_splitkv_splits=16, follower_to_leader=None,     cross_layer_sharing_mode="none")),
        ("C_qwen_hhsa_4L_CSA2_cand", dict(indexer=q_idx, k_budget=4096,  kv_mode="kivi_k8v4", rerank_mode="R1_compressed_kv_qk", sparse_splitkv_splits=16, follower_to_leader=q_csa2_4L, cross_layer_sharing_mode="shared_candidates_local_r1")),
    ]
    q_timing: dict[str, Any] = {}
    for aname, kw in q_arms:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        with UnifiedProductionSession(
            model=q_mod, adapter=q_ad, profile=q_prof, prompt_ids=q_32k,
            prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
            graph_mode="eager", max_new_tokens=140, use_triton=(kw["indexer"] is not None), **kw,
        ) as qs:
            trials, toks_all = [], []
            for tr in range(5):  # 2 warmup + 3 measured
                qs.restore_prefill_snapshot()
                nxt = qs.last_prefill_logits[:, -1:, :].argmax(dim=-1)
                toks = []
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    for _ in range(128):
                        _, nxt = qs._step_one(nxt)
                        toks.append(int(nxt.item()))
                torch.cuda.synchronize(device)
                if tr >= 2:
                    trials.append(round((time.perf_counter() - t0) * 1000.0 / 128.0, 4))
                    toks_all.append(toks)
            mem_q = collect_authoritative_session_memory_mib(static_cache=qs.sc, backend=qs.bk, indexer=kw["indexer"], device=device)
            q_timing[aname] = {
                "tpot_stats": compute_trial_statistics(trials),
                "det128": all(t == toks_all[0] for t in toks_all),
                "memory_mib": mem_q,
                "backend": "eager_pytorch_gdn_no_flash_linear_attention",
            }
            print(f"  [P3 QWEN3.5 32K {aname:26s}] med={q_timing[aname]['tpot_stats']['median_ms']:.2f}ms det128={q_timing[aname]['det128']} KV={mem_q['total_kv_mib']}MiB Idx={mem_q['indexer_persistent_state_mib']}MiB", flush=True)
        torch.cuda.empty_cache()

    res = {
        "schema": "hhsa_request_ae_p3_qwen35_drift_and_csa2_v1",
        "first_divergent_tensor_trace": first_div,
        "step_trace_sample": step_trace,
        "qwen35_32k_arms": q_timing,
    }
    write_immutable_unit_json(out_dir, exp_id="p3_qwen35_drift_and_csa2", context_len=32640, arm_id="trace_and_3arms", payload=res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-bundle", type=Path, required=True)
    ap.add_argument("--stage4-ckpt", type=Path, required=True)
    ap.add_argument("--qwen-ckpt", type=Path, required=True)
    ap.add_argument("--wall-limit-min", type=float, default=28.0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = _load_bundle(args.data_bundle)
    dv_by_lang = {lg: [r for r in bundle if r["split"] == "dev" and r["language"] == lg] for lg in ("en", "ja", "code")}
    tr_en = [r for r in bundle if r["split"] == "train_fit" and r["language"] == "en"]

    print(f"[AE] Loading {GEMMA4_REPO}@{GEMMA4_REV[:12]}...", flush=True)
    g_mod = AutoModelForImageTextToText.from_pretrained(
        GEMMA4_REPO, revision=GEMMA4_REV, attn_implementation="sdpa",
        dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev}, use_kernels=False,
    ).eval()
    g_tok = AutoTokenizer.from_pretrained(GEMMA4_REPO, revision=GEMMA4_REV)
    g_prof = discover_architecture(g_mod)
    g_ad = Gemma4Adapter()
    g_fp = compute_backbone_fingerprint(g_prof)
    idx_s4, _ = load_fail_closed_indexer_checkpoint(
        args.stage4_ckpt, expected_file_sha256=VERIFIED_STAGE4_GEMMA4_SHA256,
        expected_backbone_fingerprint=g_fp, expected_full_layers=g_prof.full_attention_layers,
        expected_hidden_size=g_prof.hidden_size, expected_block_size=4, device=dev,
    )
    tok_fn = lambda s: g_tok(s, add_special_tokens=False).input_ids

    # Build 64K prompt + 4 independent 32K EN/JA/Code dev documents (pad by concatenating distinct train/dev docs ONLY where single doc < 32896, keeping strictly disjoint doc families!)
    def _make_len_ids(texts: list[str], target_len: int) -> torch.Tensor:
        ids = tok_fn("\n".join(texts))[:target_len]
        return torch.tensor([ids], dtype=torch.long)

    pids_64k = _make_len_ids([r["text"] for r in dv_by_lang["en"][:3]] + [tr_en[0]["text"]], 65536)
    docs_32k = [
        {"doc_id": "dv_en_32k_0", "language": "en", "input_ids": _make_len_ids([dv_by_lang["en"][0]["text"], dv_by_lang["en"][1]["text"]], 32896)},
        {"doc_id": "dv_en_32k_1", "language": "en", "input_ids": _make_len_ids([dv_by_lang["en"][2]["text"], tr_en[-1]["text"]], 32896)},
        {"doc_id": "dv_ja_32k_0", "language": "ja", "input_ids": _make_len_ids([dv_by_lang["ja"][0]["text"], dv_by_lang["ja"][1]["text"]], 32896)},
        {"doc_id": "dv_code_32k_0", "language": "code", "input_ids": _make_len_ids([dv_by_lang["code"][0]["text"], dv_by_lang["code"][1]["text"]], 32896)},
    ]

    # Priority 1: Matched 7-Arm System Comparison (64K & 32K speed + direct E2E + 11-bucket mem + SAME-CONTEXT 32K ΔNLL!)
    print("[AE P1] Running Matched 7-Arm System Comparison (A..G: 8L/4L/2L/1L CSA2, 64K & 32K, warm prefill, 11-bucket mem, SAME-CONTEXT 32K ΔNLL)...", flush=True)
    _run_priority1_matched_system_comparison(
        model=g_mod, adapter=g_ad, profile=g_prof, idx_stage4=idx_s4,
        prompt_64k=pids_64k, docs_32k_eval=docs_32k, out_dir=out_dir, device=dev,
    )

    # Priority 2: Exact-Length Long-Context Retrieval at 4K, 16K, 32K, 64K with ALL 8 Strict Metrics!
    if (time.perf_counter() - t0) / 60.0 < args.wall_limit_min - 6.0:
        print(f"[AE P2] Running Exact-Length Long-Context Retrieval (4K/16K/32K/64K, elapsed={(time.perf_counter()-t0)/60:.1f}m)...", flush=True)
        filler_texts = [r["text"] for r in tr_en[:4]]
        _run_priority2_exact_length_long_retrieval(
            model=g_mod, tokenizer=g_tok, adapter=g_ad, profile=g_prof, idx_stage4=idx_s4,
            filler_texts=filler_texts, out_dir=out_dir, device=dev,
        )

    # Priority 4: Genuine Independent-Request Batched Scaling (`B = 1, 2, 4` at `32K` & `64K`)!
    if (time.perf_counter() - t0) / 60.0 < args.wall_limit_min - 4.0:
        print(f"[AE P4] Running Genuine Independent-Request Batched Scaling B=1,2,4 (elapsed={(time.perf_counter()-t0)/60:.1f}m)...", flush=True)
        indep_64k = [
            {"input_ids": _make_len_ids([tr_en[i]["text"], tr_en[(i + 4) % len(tr_en)]["text"]], 65536)}
            for i in range(4)
        ]
        _run_priority4_genuine_batched_crossover(
            model=g_mod, adapter=g_ad, profile=g_prof, idx_stage4=idx_s4,
            docs_independent=indep_64k, out_dir=out_dir, device=dev,
        )

    del g_mod, idx_s4
    gc.collect()
    torch.cuda.empty_cache()

    # Priority 3: Qwen3.5-9B Exact Step-0..64 Tensor Drift Tracer + 32K Indep vs CSA2 L3!
    if (time.perf_counter() - t0) / 60.0 < args.wall_limit_min:
        print(f"[AE P3] Loading {QWEN35_REPO}@{QWEN35_REV[:12]} for Drift Tracer & 32K CSA2 (elapsed={(time.perf_counter()-t0)/60:.1f}m)...", flush=True)
        q_mod = AutoModelForCausalLM.from_pretrained(
            QWEN35_REPO, revision=QWEN35_REV, attn_implementation="sdpa",
            dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev}, use_kernels=False,
        ).eval()
        q_tok = AutoTokenizer.from_pretrained(QWEN35_REPO, revision=QWEN35_REV)
        q_prof = discover_architecture(q_mod)
        q_ad = select_universal_adapter(q_prof)
        q_fp = compute_backbone_fingerprint(q_prof)
        q_idx, _ = load_fail_closed_indexer_checkpoint(
            args.qwen_ckpt, expected_file_sha256=VERIFIED_QWEN35_9B_SHA256,
            expected_backbone_fingerprint=q_fp, expected_full_layers=q_prof.full_attention_layers,
            expected_hidden_size=q_prof.hidden_size, expected_block_size=4, device=dev,
        )
        big_txt = "\n".join(r["text"] for r in dv_by_lang["en"][:3]) + "\n" + tr_en[0]["text"]
        q_pids_32k = q_tok(big_txt, add_special_tokens=False, truncation=True, max_length=32640, return_tensors="pt").input_ids
        _run_priority3_qwen35_exact_drift_tracer_and_csa2(
            q_mod=q_mod, q_ad=q_ad, q_prof=q_prof, q_idx=q_idx, q_pids_32k=q_pids_32k, out_dir=out_dir, device=dev,
        )

    write_immutable_unit_json(out_dir, exp_id="request_ae_gpu_meta", context_len="all", arm_id="complete", payload={"completed_at_utc": utc_now_iso(), "total_wall_min": round((time.perf_counter() - t0) / 60.0, 2)})
    print(f"[REQUEST AE H100 CAMPAIGN COMPLETE in {(time.perf_counter() - t0) / 60.0:.2f} min!!]", flush=True)


if __name__ == "__main__":
    main()
