"""Request AD Conditional Single-H100 Campaign (Active Target <= $2.80, Hard Cap $3.50).

ALL outputs use append-safe immutable per-unit paths (`write_immutable_unit_json` — NEVER overwrites!).

Executes ALL 4 Request AD GPU Priorities cleanly:
  Priority 1 (Track F §8 & Track E §7.1 — HIGHEST PRIORITY):
    Same-Configuration Whole-Model CUDA Graph System Validation on Gemma 4 12B (`32K` & `64K`,
    simultaneously measuring 6-doc EN/JA/Code ΔNLL + paired bootstrap CI + formal gen128/repeat5/warmup3
    TPOT + Prefill/TTFT/E2E + Physical KV + Peak Alloc/Reserved + NVML + True Graph-Level Marginal Ablations):
      A_dense_splitkv_bf16
      B_hhsa_P32_K4096
      C_hhsa_P32_K2048
      D_hhsa_P32_K2048_CSA2_L3_cand_share    (4 leaders -> 4 followers, local R1, skips follower Stage-1!)
      E_hhsa_P32_K2048_CSA2_L1_finalK_share  (4 leaders -> 4 followers, skips follower Stage-1 + R1 + TopK!)
      F_hhsa_P32_K2048_FLAT_no_r1            (simplified flat sparse, skips R1!)
  Priority 2 (Track C §5.4 — Repaired Native Chat-Template Generated-Answer Retrieval Benchmark):
    12-task validated suite (positive controls, near-identical distractors, negative NOT_FOUND, 2-hop)
    formatted with Gemma 4 12B-IT's actual `apply_chat_template(enable_thinking=False)` & strict offsets,
    verifying Dense positive controls first, then evaluating A, B, C, D, F on the SAME deployed session!
  Priority 3 (Track C §5.1-5.2 — P0-2.1 & P0-2.2 Fixed Training Science):
    - P3A: Language-stratified (exact 2 EN + 2 JA + 2 Code inside EVERY length 2K/4K/8K, 18 disjoint families!)
           × 3 GENUINELY INDEPENDENT SEEDS (distinct init + distinct shuffled order, paired across S0/S1/S2)!
    - P3B: KL-Support Hybrid Comparison (`T0_full`, `T1_student_top_m`, `T2_full+aux_student_top_m`,
           `T3_full_then_student_top_m`, `T4_full+retrieval_margin`)!
  Priority 4 (Track E §2.7 & §9 — Qwen3.5-9B 32K Timing + CSA2 L3 Sharing + Bitwise vs ULP Logit Audit):
    Formal 32K timing & step-by-step logit diff audit (`step 0, 1, 16, 64, 127`) distinguishing token
    determinism vs BF16 ULP accumulation!
"""

from __future__ import annotations

import argparse
import copy
import gc
import gzip
import json
import math
import random
import statistics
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
from hhsa.core.indexer_curriculum import UniversalBlockIndexer, compute_backbone_fingerprint
from hhsa.core.unified_production_runner import UnifiedProductionSession
from hhsa.core.universal_pipeline import select_universal_adapter
from hhsa.data.attention_aware_corpus_v5 import build_near_identical_retrieval_task
from hhsa.eval.formal_benchmark_harness import compute_trial_statistics, paired_speedup_bootstrap_ci
from hhsa.eval.verdict_engine import deterministic_paired_bootstrap_ci, utc_now_iso
from hhsa.research.run_phase_aa_h100_campaign import (
    GEMMA4_REPO,
    GEMMA4_REV,
    QWEN35_REPO,
    QWEN35_REV,
)
from hhsa.research.run_phase_ab_h100_campaign import (
    _capture_doc_layer_features,
    _precompute_teachers_on_gpu,
)
from hhsa.research.run_phase_ac_h100_campaign import (
    _eval_indexer_production_semantics,
    _sample_qpos,
    _select_teacher_tensor,
)
from hhsa.theory.causal_training_factorial import (
    compute_controlled_kl_loss,
    compute_production_block_scores,
    tokenize_and_validate_retrieval_task_strict,
)
from hhsa.theory.global_design_space import compute_pareto_frontier
from hhsa.theory.request_ad_training_and_retrieval import (
    build_language_stratified_length_pools,
    build_validated_chat_retrieval_suite,
    make_paired_seed_init_and_order,
    score_generated_retrieval_response,
)


def _load_bundle(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _get_nvml_used_mib(device: torch.device) -> float | None:
    try:
        free_b, tot_b = torch.cuda.mem_get_info(device)
        return round((tot_b - free_b) / (1024**2), 1)
    except Exception:
        return None


def _train_indexer_with_explicit_order(
    *,
    init_state: dict[str, torch.Tensor],
    step_doc_order: list[int],
    selected_layers: list[int],
    hidden_size: int,
    backbone_fp: str,
    docs: list[dict[int, dict[str, Any]]],
    teacher_name: str,
    kl_support_mode: str,
    device: torch.device,
    aux_student_top_m_weight: float = 0.0,
    retrieval_margin_weight: float = 0.0,
    lr: float = 1.5e-3,
    d_idx: int = 64,
    block_size: int = 4,
    top_m: int = 64,
) -> tuple[UniversalBlockIndexer, dict[str, Any]]:
    idx = UniversalBlockIndexer(
        full_layers=selected_layers, hidden_size=hidden_size, d_idx=d_idx, block_size=block_size,
        backbone_fingerprint=backbone_fp, use_qk_norm=True, use_input_norm=True, temperature_mode="learned",
    ).to(device=device, dtype=torch.float32)
    idx.load_state_dict(copy.deepcopy(init_state))
    idx.train()

    opt = torch.optim.AdamW(idx.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, len(step_doc_order)))
    t0 = time.perf_counter()
    tok_seen, q_seen = 0, 0

    for d_idx_pos in step_doc_order:
        doc = docs[d_idx_pos % len(docs)]
        opt.zero_grad(set_to_none=True)
        loss_acc = torch.tensor(0.0, device=device)
        for lid in selected_layers:
            fd = doc[lid]
            scores = compute_production_block_scores(idx, lid, fd["h_in"], fd["q_pos"], block_size=block_size, pooling_mode="production_mean_of_projected_k")
            tgt = _select_teacher_tensor(fd, teacher_name)
            kl_l, kmeta = compute_controlled_kl_loss(
                student_scores=scores, teacher_raw=tgt, valid_mask=fd["valid_blk"],
                kl_support_mode=kl_support_mode, top_m=top_m,
            )
            l_loss = kl_l
            if aux_student_top_m_weight > 0.0:
                aux_l, _ = compute_controlled_kl_loss(
                    student_scores=scores, teacher_raw=tgt, valid_mask=fd["valid_blk"],
                    kl_support_mode="student_top_m", top_m=top_m,
                )
                l_loss = l_loss + float(aux_student_top_m_weight) * aux_l
            if retrieval_margin_weight > 0.0 and fd["ev_blocks"] and fd["decoy_blocks"]:
                n_b = int(fd["n_blk"])
                ev_b = [b for b in fd["ev_blocks"] if b < n_b]
                dc_b = [b for b in fd["decoy_blocks"] if b < n_b]
                if ev_b and dc_b:
                    sc_last = scores[-1].masked_fill(~fd["valid_blk"][-1], -1e9)
                    pr_last = torch.softmax(sc_last, dim=-1)
                    ev_m = pr_last[ev_b].sum().clamp(min=1e-6)
                    marg = F.relu(1.5 - (sc_last[ev_b].max() - sc_last[dc_b].max()))
                    l_loss = l_loss + float(retrieval_margin_weight) * (-0.5 * ev_m.log() + marg)
            loss_acc = loss_acc + l_loss / len(selected_layers)
            if lid == selected_layers[0]:
                tok_seen += int(fd["h_in"].shape[0])
                q_seen += int(kmeta["supervised_queries"])
        loss_acc.backward()
        torch.nn.utils.clip_grad_norm_(idx.parameters(), 1.0)
        opt.step()
        sched.step()

    idx.eval()
    return idx, {
        "steps": len(step_doc_order),
        "tokens_exposed": tok_seen,
        "queries_supervised": q_seen,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def _run_priority1_same_config_validation(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    idx_stage4: UniversalBlockIndexer,
    eval_docs_6: list[dict[str, Any]],
    prompt_64k: torch.Tensor,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """PRIORITY 1 (Track F §8 & Track E §7.1): SAME-CONFIGURATION Whole-Model CUDA Graph Validation!"""
    fl = list(int(x) for x in profile.full_attention_layers)
    # Causal 2:1 leader->follower map across the 8 global layers (ZERO hardcoded Gemma IDs: pairs fl[2i] -> fl[2i+1]!)
    csa2_map = {fl[i + 1]: fl[i] for i in range(0, len(fl) - 1, 2)}

    arm_specs = [
        ("A_dense_splitkv_bf16", dict(indexer=None, k_budget=70000, kv_mode="bf16", rerank_mode="none", dense_graph_variant="splitkv_effattn_graph", sparse_splitkv_splits=0, follower_to_leader=None, cross_layer_sharing_mode="none")),
        ("B_hhsa_P32_K4096", dict(indexer=idx_stage4, k_budget=4096, kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked", sparse_splitkv_splits=32, follower_to_leader=None, cross_layer_sharing_mode="none")),
        ("C_hhsa_P32_K2048", dict(indexer=idx_stage4, k_budget=2048, kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked", sparse_splitkv_splits=32, follower_to_leader=None, cross_layer_sharing_mode="none")),
        ("D_hhsa_P32_K2048_CSA2_L3_cand_share", dict(indexer=idx_stage4, k_budget=2048, kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked", sparse_splitkv_splits=32, follower_to_leader=csa2_map, cross_layer_sharing_mode="shared_candidates_local_r1")),
        ("E_hhsa_P32_K2048_CSA2_L1_finalK_share", dict(indexer=idx_stage4, k_budget=2048, kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked", sparse_splitkv_splits=32, follower_to_leader=csa2_map, cross_layer_sharing_mode="shared_final_tokens")),
        ("F_hhsa_P32_K2048_FLAT_no_r1", dict(indexer=idx_stage4, k_budget=2048, kv_mode="shared_proj_int8", rerank_mode="none", dense_graph_variant="packed_q_masked", sparse_splitkv_splits=32, follower_to_leader=None, cross_layer_sharing_mode="none")),
    ]

    # 1. Formal Speed, Prefill/TTFT/E2E & Memory on EXACT deployed Whole-Model CUDA Graph at BOTH 32K AND 64K!
    speed_mem_by_s: dict[str, dict[str, Any]] = {}
    for sl in (32768, 65536):
        pids = prompt_64k[:, :sl].to(device)
        s_row: dict[str, Any] = {}
        b2_trials: list[float] | None = None
        for aname, kw in arm_specs:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=profile, prompt_ids=pids,
                prefill_design="streaming_bounded_staging", prefill_chunk_size=4096,
                graph_mode="whole_model_cuda_graph", max_new_tokens=160, use_triton=True,
                **kw,
            ) as sess:
                sp = sess.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
                kv_audit = sess.sc.audit_memory_ownership() if sess.sc is not None else {}
                kv_mib = round(sum(v.get("allocated_bytes", v.get("active_bytes", 0)) for v in kv_audit.get("layers", {}).values()) / (1024**2), 2)
                idx_mib = round(sum(ic.total_bytes_allocated() for ic in sess.bk._inc_indexer_caches.values()) / (1024**2), 2) if (sess.bk and hasattr(next(iter(sess.bk._inc_indexer_caches.values()), None), "total_bytes_allocated")) else "NOT_MEASURED"
                peak_alloc = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
                peak_res = round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
                nvml_mib = _get_nvml_used_mib(device)
                trials = sp["tpot_stats"]["trials_ms"]
                if aname == "A_dense_splitkv_bf16":
                    b2_trials = trials
                tpot_med = float(sp["tpot_stats"]["median_ms"])
                pf_ms = round(float(sess.prefill_ms), 1)
                e2e_128_ms = round(pf_ms + 128.0 * tpot_med, 1)
                unit = {
                    "arm": aname, "seq_len": sl, "csa2_follower_to_leader": kw["follower_to_leader"],
                    "prefill_ttft_ms": pf_ms, "tpot_stats": sp["tpot_stats"], "e2e_128tok_ms": e2e_128_ms,
                    "det128": sp["exact_reset_token_determinism_all_trials"],
                    "graph_captured": sp["graph_captured"],
                    "forbidden_fallback_calls": sp.get("forbidden_fallback_calls", 0),
                    "kernel_ledger": sp.get("kernel_invocation_ledger", {}),
                    "physical_kv_mib": kv_mib, "indexer_cache_mib": idx_mib,
                    "peak_alloc_mib": peak_alloc, "peak_reserved_mib": peak_res, "nvml_used_mib": nvml_mib,
                    "speedup_vs_A_dense": paired_speedup_bootstrap_ci(b2_trials or trials, trials),
                }
                write_immutable_unit_json(out_dir, exp_id="p1_same_cfg_speed_mem", context_len=sl, arm_id=aname, payload=unit)
                s_row[aname] = unit
                print(f"  [P1 SPEED S={sl} {aname:38s}] TPOT={tpot_med:.3f}ms ({unit['speedup_vs_A_dense']['ratio_of_medians']:.4f}x vs Dense) | PF={pf_ms:.0f}ms | KV={kv_mib}MiB | Peak={peak_alloc}MiB | det128={unit['det128']}", flush=True)
            torch.cuda.empty_cache()

        # True Graph-Level Marginal Latency Decomposition (§7.1, NOT eager profiler!)
        t_c = s_row["C_hhsa_P32_K2048"]["tpot_stats"]["median_ms"]
        t_d = s_row["D_hhsa_P32_K2048_CSA2_L3_cand_share"]["tpot_stats"]["median_ms"]
        t_e = s_row["E_hhsa_P32_K2048_CSA2_L1_finalK_share"]["tpot_stats"]["median_ms"]
        t_f = s_row["F_hhsa_P32_K2048_FLAT_no_r1"]["tpot_stats"]["median_ms"]
        t_b = s_row["B_hhsa_P32_K4096"]["tpot_stats"]["median_ms"]
        t_a = s_row["A_dense_splitkv_bf16"]["tpot_stats"]["median_ms"]
        s_row["_true_cuda_graph_marginal_ablation_ms"] = {
            "total_gap_K4096_vs_Dense_ms": round(t_b - t_a, 3),
            "total_gap_K2048_vs_Dense_ms": round(t_c - t_a, 3),
            "marginal_K4096_to_K2048_ms": round(t_b - t_c, 3),
            "marginal_4L_stage1_indexer_and_topC_C_minus_D_ms": round(t_c - t_d, 3),
            "marginal_4L_r1_and_final_topK_D_minus_E_ms": round(t_d - t_e, 3),
            "marginal_8L_r1_vs_flat_C_minus_F_ms": round(t_c - t_f, 3),
            "implied_8L_total_routing_overhead_ms": round(2.0 * (t_c - t_e), 3),
        }
        print(f"  [P1 TRUE GRAPH MARGINAL ABLATION S={sl}]:", s_row["_true_cuda_graph_marginal_ablation_ms"], flush=True)
        speed_mem_by_s[f"S{sl}"] = s_row

    # 2. Same-Configuration Whole-Model CUDA Graph Quality (ΔNLL + Paired Bootstrap CI on 6 independent EN/JA/Code dev docs @ 8192 + 128 target!)
    n_tgt = 128
    qual_per_arm: dict[str, list[dict[str, Any]]] = {a[0]: [] for a in arm_specs}
    dense_nlls_by_doc: dict[str, float] = {}
    for doc in eval_docs_6:
        ids = doc["input_ids"].to(device)
        p_ids = ids[:, :-n_tgt]
        s_ids = ids[:, -n_tgt:]
        for aname, kw in arm_specs:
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
                    dense_nlls_by_doc[doc["doc_id"]] = nll_v
                dnll = round(nll_v - dense_nlls_by_doc[doc["doc_id"]], 6)
                qual_per_arm[aname].append({
                    "doc_id": doc["doc_id"], "language": doc["language"],
                    "nll": round(nll_v, 6), "delta_nll": dnll,
                    "executed_on_cuda_graph": ev["executed_on_cuda_graph"],
                })
        print(
            f"  [P1 SAME-CFG GRAPH ΔNLL {doc['doc_id']} ({doc['language']})] "
            + " | ".join(f"{a[0].split('_')[0]}:{qual_per_arm[a[0]][-1]['delta_nll']:+.4f}" for a in arm_specs[1:]),
            flush=True,
        )

    qual_summary: dict[str, Any] = {}
    pareto_pts: list[dict[str, Any]] = []
    for aname, _ in arm_specs:
        rows = qual_per_arm[aname]
        dnlls = [r["delta_nll"] for r in rows]
        ci = deterministic_paired_bootstrap_ci(dnlls, num_resamples=10000, seed=42)
        qual_summary[aname] = {
            "n_docs": len(rows), "mean_delta_nll": ci["mean"],
            "ci95_low": ci["ci_low"], "ci95_high": ci["ci_high"],
            "worst_delta_nll": round(max(dnlls), 6),
            "meets_screening_003_bar": bool(ci["mean"] <= 0.03 and ci["ci_high"] <= 0.03),
            "per_doc": rows,
        }
        s64 = speed_mem_by_s["S65536"][aname]
        pareto_pts.append({
            "id": aname,
            "delta_nll": max(0.0, float(ci["mean"])),
            "tpot_64k_ms": float(s64["tpot_stats"]["median_ms"]),
            "kv_64k_mib": float(s64["physical_kv_mib"]),
        })

    pareto_64k = compute_pareto_frontier(pareto_pts, minimize_keys=("delta_nll", "tpot_64k_ms", "kv_64k_mib"))
    out = {
        "schema": "hhsa_request_ad_p1_same_config_validation_v1",
        "csa2_follower_to_leader": csa2_map,
        "speed_and_memory_by_context": speed_mem_by_s,
        "quality_8k_6docs_same_cuda_graph": qual_summary,
        "pareto_frontier_64k": pareto_64k,
    }
    write_immutable_unit_json(out_dir, exp_id="p1_same_cfg_summary", context_len="32k_64k", arm_id="all_6_arms", payload=out)
    print("  [P1 SAME-CFG 64K PARETO OPTIMAL]:", pareto_64k["pareto_optimal_ids"], "| Dominated:", pareto_64k["dominated_by"], flush=True)
    return out


def _run_priority2_validated_chat_retrieval(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    adapter: Any,
    profile: Any,
    idx_stage4: UniversalBlockIndexer,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """PRIORITY 2 (§5.4): Validated Native Chat-Template Generated-Answer Retrieval Benchmark!"""
    suite = build_validated_chat_retrieval_suite(tokenizer=tokenizer, max_seq_len=4096, block_size=4, seed=777)
    fl = list(int(x) for x in profile.full_attention_layers)
    csa2_map = {fl[i + 1]: fl[i] for i in range(0, len(fl) - 1, 2)}

    # Evaluate on the SAME deployed UnifiedProductionSession path (K=512 at ~1.5K-2K prompt -> true 25-33% sparse retrieval!)
    arms = [
        ("A_dense_bf16", dict(indexer=None, k_budget=8192, kv_mode="bf16", rerank_mode="none", dense_graph_variant="packed_q_masked", sparse_splitkv_splits=0, follower_to_leader=None, cross_layer_sharing_mode="none")),
        ("B_hhsa_K512_H3R1", dict(indexer=idx_stage4, k_budget=512, kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked", sparse_splitkv_splits=32, follower_to_leader=None, cross_layer_sharing_mode="none")),
        ("C_hhsa_K512_CSA2_L3", dict(indexer=idx_stage4, k_budget=512, kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", dense_graph_variant="packed_q_masked", sparse_splitkv_splits=32, follower_to_leader=csa2_map, cross_layer_sharing_mode="shared_candidates_local_r1")),
        ("D_hhsa_K512_FLAT_no_r1", dict(indexer=idx_stage4, k_budget=512, kv_mode="shared_proj_int8", rerank_mode="none", dense_graph_variant="packed_q_masked", sparse_splitkv_splits=32, follower_to_leader=None, cross_layer_sharing_mode="none")),
    ]
    eos_ids = [tokenizer.eos_token_id]
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        for tok_s in ("<end_of_turn>", "<|eot_id|>", "<eos>"):
            tid = tokenizer.convert_tokens_to_ids(tok_s)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.append(tid)

    results_by_arm: dict[str, Any] = {}
    for aname, kw in arms:
        rows = []
        for task in suite:
            pids = torch.tensor([task["input_ids"]], dtype=torch.long, device=device)
            # Gemma 4 SWA sliding-window ring has W=1024; short positive controls (<1024 tok) use eager mode!
            g_mode = "whole_model_cuda_graph" if int(task["exact_seq_len"]) >= 1024 else "eager"
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=profile, prompt_ids=pids,
                prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                graph_mode=g_mode, max_new_tokens=32, use_triton=True,
                **kw,
            ) as sess:
                gen = sess.generate_greedy(max_new_tokens=24, eos_token_ids=eos_ids)
                gen_txt = tokenizer.decode(gen["generated_token_ids"], skip_special_tokens=True)
            sc = score_generated_retrieval_response(expected=task["expected_answer"], generated_text=gen_txt, category=task["category"])
            rows.append({
                "task_id": task["task_id"], "category": task["category"], "seq_len": task["exact_seq_len"],
                "expected": task["expected_answer"], "generated": gen_txt[:48], **sc,
            })
            torch.cuda.empty_cache()

        by_cat = {}
        for cat in ("positive_control", "near_identical_distractor", "negative_unanswerable", "two_hop_reasoning"):
            sub = [r for r in rows if r["category"] == cat]
            by_cat[cat] = {
                "n": len(sub),
                "exact_match": round(sum(r["generated_exact_match"] for r in sub) / max(1, len(sub)), 4),
                "normalized_em": round(sum(r["normalized_em"] for r in sub) / max(1, len(sub)), 4),
            }
        neg_sub = [r for r in rows if r["category"] == "negative_unanswerable"]
        hop_sub = [r for r in rows if r["category"] == "two_hop_reasoning"]
        summary = {
            "overall_exact_match": round(sum(r["generated_exact_match"] for r in rows) / len(rows), 4),
            "overall_normalized_em": round(sum(r["normalized_em"] for r in rows) / len(rows), 4),
            "positive_control_norm_em": by_cat["positive_control"]["normalized_em"],
            "near_identical_norm_em": by_cat["near_identical_distractor"]["normalized_em"],
            "reasoning_2hop_accuracy": round(sum(r["normalized_em"] for r in hop_sub) / max(1, len(hop_sub)), 4),
            "unsupported_answer_rate": round(sum(r["unsupported_answer"] for r in neg_sub) / max(1, len(neg_sub)), 4),
            "by_category": by_cat,
            "per_task": rows,
        }
        results_by_arm[aname] = summary
        write_immutable_unit_json(out_dir, exp_id="p2_validated_chat_retrieval", context_len=4096, arm_id=aname, payload=summary)
        print(
            f"  [P2 VALIDATED RETRIEVAL {aname:24s}] overall_normEM={summary['overall_normalized_em']:.3f} "
            f"(pos={summary['positive_control_norm_em']:.2f}, nearID={summary['near_identical_norm_em']:.2f}, "
            f"2hop={summary['reasoning_2hop_accuracy']:.2f}, unsup={summary['unsupported_answer_rate']:.2f})",
            flush=True,
        )

    dense_pos_ok = results_by_arm["A_dense_bf16"]["positive_control_norm_em"] >= 0.75
    out = {"schema": "hhsa_request_ad_p2_validated_chat_retrieval_v1", "prompt_format_mode": suite[0]["prompt_format_mode"], "dense_positive_control_verified": dense_pos_ok, "arms": results_by_arm}
    write_immutable_unit_json(out_dir, exp_id="p2_validated_chat_retrieval_summary", context_len=4096, arm_id="all_4_arms", payload=out)
    return out


def _run_priority3_corrected_training_science(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    adapter: Any,
    profile: Any,
    tr_by_lang: dict[str, list[dict[str, Any]]],
    dv_by_lang: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """PRIORITY 3 (§5.1-5.2): Language-Stratified 3-Seed Length Schedule + KL-Support Hybrids (T0..T4)!"""
    fl = list(int(x) for x in profile.full_attention_layers)
    sel_layers = [fl[0], fl[len(fl) // 2], fl[-1]]
    g_fp = compute_backbone_fingerprint(profile)
    tok_fn = lambda s: tokenizer(s, add_special_tokens=False).input_ids
    wo_map: dict[int, torch.Tensor | None] = {}
    layers_mod = getattr(getattr(model, "model", model), "language_model", getattr(model, "model", model)).layers
    for lid in sel_layers:
        wo = getattr(layers_mod[lid].self_attn, "o_proj", None)
        wo_map[lid] = wo.weight[:256, :].detach().float().cpu() if wo is not None else None

    def _cap(ids_list: list[int], ev_b=None, dc_b=None) -> dict[int, dict[str, Any]]:
        t_ids = torch.tensor([ids_list], dtype=torch.long)
        qps = _sample_qpos(len(ids_list), n_q=32)
        if ev_b:
            qps[-1] = len(ids_list) - 1
        raw = _capture_doc_layer_features(model=model, adapter=adapter, selected_layers=sel_layers, input_ids=t_ids, query_positions=qps, device=device)
        return {lid: _precompute_teachers_on_gpu(raw[lid], device=device, block_size=4, ev_blocks=ev_b, decoy_blocks=dc_b) for lid in sel_layers}

    # P3A: Strictly language-stratified (exact 2 EN + 2 JA + 2 Code inside EVERY length 2K, 4K, 8K = 18 disjoint families!)
    strat = build_language_stratified_length_pools(
        docs_by_language=tr_by_lang, tokenize_fn=tok_fn, lengths=(2048, 4096, 8192), per_lang_per_length=2, seed=42,
    )
    print("  [P3A STRATIFIED POOLS VERIFIED]:", strat["lang_counts_by_length"], flush=True)
    p2k = [_cap(r["input_ids"]) for r in strat["pools"][2048]]
    p4k = [_cap(r["input_ids"]) for r in strat["pools"][4096]]
    p8k = [_cap(r["input_ids"]) for r in strat["pools"][8192]]

    # Balanced held-out eval at 2K, 8K, & unseen 16K (2 EN + 2 JA + 2 Code = 6 independent dev families!)
    ev_2k = [_cap(tok_fn(dv_by_lang[lg][i]["text"])[:2048]) for lg in ("en", "ja", "code") for i in range(2)]
    ev_8k = [_cap(tok_fn(dv_by_lang[lg][i]["text"])[:8192]) for lg in ("en", "ja", "code") for i in range(2)]
    ev_16k = [_cap(tok_fn(dv_by_lang[lg][i]["text"])[:16384]) for lg in ("en", "ja", "code") for i in range(2)]

    # 3 GENUINELY INDEPENDENT SEEDS (distinct init_sha256 & distinct order_sha256, paired across S0/S1/S2!)
    seeds = (101, 202, 303)
    sched_results: dict[str, Any] = {"stratification_audit": strat["lang_counts_by_length"], "arms": {}}
    for sname in ("S0_direct_8K", "S1_progressive_2K_4K_8K", "S2_mixed_2K_4K_8K"):
        seed_rows = []
        for sd in seeds:
            if sname == "S0_direct_8K":
                cfg = make_paired_seed_init_and_order(seed=sd, full_layers=sel_layers, hidden_size=profile.hidden_size, d_idx=64, block_size=4, backbone_fp=g_fp, num_docs=len(p8k), num_steps=144)
                idx_tr, tm = _train_indexer_with_explicit_order(init_state=cfg["state_dict"], step_doc_order=cfg["step_doc_order"], selected_layers=sel_layers, hidden_size=profile.hidden_size, backbone_fp=g_fp, docs=p8k, teacher_name="T_QSA_headsum_blkmax", kl_support_mode="full_legal_support", device=device)
            elif sname == "S2_mixed_2K_4K_8K":
                all_m = p2k + p4k + p8k
                cfg = make_paired_seed_init_and_order(seed=sd, full_layers=sel_layers, hidden_size=profile.hidden_size, d_idx=64, block_size=4, backbone_fp=g_fp, num_docs=len(all_m), num_steps=144)
                idx_tr, tm = _train_indexer_with_explicit_order(init_state=cfg["state_dict"], step_doc_order=cfg["step_doc_order"], selected_layers=sel_layers, hidden_size=profile.hidden_size, backbone_fp=g_fp, docs=all_m, teacher_name="T_QSA_headsum_blkmax", kl_support_mode="full_legal_support", device=device)
            else:  # S1_progressive: 48 steps 2K -> 48 steps 4K -> 48 steps 8K using same paired seed init!
                cfg = make_paired_seed_init_and_order(seed=sd, full_layers=sel_layers, hidden_size=profile.hidden_size, d_idx=64, block_size=4, backbone_fp=g_fp, num_docs=len(p2k), num_steps=48)
                idx_1, tm1 = _train_indexer_with_explicit_order(init_state=cfg["state_dict"], step_doc_order=cfg["step_doc_order"], selected_layers=sel_layers, hidden_size=profile.hidden_size, backbone_fp=g_fp, docs=p2k, teacher_name="T_QSA_headsum_blkmax", kl_support_mode="full_legal_support", device=device)
                idx_2, tm2 = _train_indexer_with_explicit_order(init_state=idx_1.state_dict(), step_doc_order=cfg["step_doc_order"], selected_layers=sel_layers, hidden_size=profile.hidden_size, backbone_fp=g_fp, docs=p4k, teacher_name="T_QSA_headsum_blkmax", kl_support_mode="full_legal_support", device=device)
                idx_tr, tm3 = _train_indexer_with_explicit_order(init_state=idx_2.state_dict(), step_doc_order=cfg["step_doc_order"], selected_layers=sel_layers, hidden_size=profile.hidden_size, backbone_fp=g_fp, docs=p8k, teacher_name="T_QSA_headsum_blkmax", kl_support_mode="full_legal_support", device=device)
                tm = {"steps": 144, "tokens_exposed": tm1["tokens_exposed"] + tm2["tokens_exposed"] + tm3["tokens_exposed"], "queries_supervised": tm1["queries_supervised"] + tm2["queries_supervised"] + tm3["queries_supervised"], "wall_s": round(tm1["wall_s"] + tm2["wall_s"] + tm3["wall_s"], 3)}

            seed_rows.append({
                "seed": sd, "init_sha256": cfg["init_sha256"], "order_sha256": cfg["order_sha256"], "train_meta": tm,
                "eval_2K": _eval_indexer_production_semantics(indexer=idx_tr, selected_layers=sel_layers, eval_docs=ev_2k, wo_map=wo_map, device=device, k_blocks=16),
                "eval_8K": _eval_indexer_production_semantics(indexer=idx_tr, selected_layers=sel_layers, eval_docs=ev_8k, wo_map=wo_map, device=device, k_blocks=64),
                "eval_16K_unseen": _eval_indexer_production_semantics(indexer=idx_tr, selected_layers=sel_layers, eval_docs=ev_16k, wo_map=wo_map, device=device, k_blocks=128),
            })
        agg = {}
        for ek in ("eval_2K", "eval_8K", "eval_16K_unseen"):
            vs = [r[ek]["h3_r1_output_rel_l2"] for r in seed_rows]
            ws = [r[ek]["h3_r1_post_wo_rel_l2"] for r in seed_rows]
            agg[ek] = {"mean_l2": round(statistics.fmean(vs), 5), "std_l2": round(statistics.stdev(vs), 5), "mean_wo": round(statistics.fmean(ws), 5), "std_wo": round(statistics.stdev(ws), 5)}
        sched_results["arms"][sname] = {"aggregate_3seeds": agg, "per_seed": seed_rows}
        print(f"  [P3A STRATIFIED 3-SEED {sname:26s}] 2K={agg['eval_2K']['mean_l2']:.4f}±{agg['eval_2K']['std_l2']:.4f} | 8K={agg['eval_8K']['mean_l2']:.4f}±{agg['eval_8K']['std_l2']:.4f} | 16K={agg['eval_16K_unseen']['mean_l2']:.4f}±{agg['eval_16K_unseen']['std_l2']:.4f}", flush=True)
    write_immutable_unit_json(out_dir, exp_id="p3a_stratified_length_3seeds", context_len="2k_8k_16k", arm_id="S0_S1_S2", payload=sched_results)

    # P3B (§5.2): KL-Support Hybrid Comparison (T0..T4) on p4k + strict offset-mapped retrieval!
    ret_tr_v = [tokenize_and_validate_retrieval_task_strict(task=build_near_identical_retrieval_task(task_id=f"ad_rtr_{i}", target_len_chars=8000, num_distractors=10, held_out_template=False, seed=300 + i), tokenizer=tokenizer, max_seq_len=4096) for i in range(4)]
    ret_ev_v = [tokenize_and_validate_retrieval_task_strict(task=build_near_identical_retrieval_task(task_id=f"ad_rev_{i}", target_len_chars=8000, num_distractors=10, held_out_template=True, seed=600 + i), tokenizer=tokenizer, max_seq_len=4096) for i in range(4)]
    ret_tr_d = [_cap(vt["input_ids"], ev_b=vt["evidence_blocks"], dc_b=vt["decoy_blocks"]) for vt in ret_tr_v]
    ret_ev_d = [_cap(vt["input_ids"], ev_b=vt["evidence_blocks"], dc_b=vt["decoy_blocks"]) for vt in ret_ev_v]
    ev_4k = [_cap(tok_fn(dv_by_lang[lg][i]["text"])[:4096]) for lg in ("en", "ja", "code") for i in range(2)]
    mix_pool = p4k + ret_tr_d
    cfg_kl = make_paired_seed_init_and_order(seed=101, full_layers=sel_layers, hidden_size=profile.hidden_size, d_idx=64, block_size=4, backbone_fp=g_fp, num_docs=len(mix_pool), num_steps=144)

    kl_hybrids: dict[str, Any] = {}
    for kname, klm, aux_w, ret_w, two_stage in [
        ("T0_full_KL", "full_legal_support", 0.0, 0.0, False),
        ("T1_student_top_m", "student_top_m", 0.0, 0.0, False),
        ("T2_full_plus_0.3_student_top_m", "full_legal_support", 0.3, 0.0, False),
        ("T3_full_then_student_top_m", "full_legal_support", 0.0, 0.0, True),
        ("T4_full_plus_retrieval_margin", "full_legal_support", 0.0, 1.0, False),
    ]:
        if two_stage:
            i1, _ = _train_indexer_with_explicit_order(init_state=cfg_kl["state_dict"], step_doc_order=cfg_kl["step_doc_order"][:96], selected_layers=sel_layers, hidden_size=profile.hidden_size, backbone_fp=g_fp, docs=mix_pool, teacher_name="T2_block_loo", kl_support_mode="full_legal_support", device=device)
            idx_k, tm_k = _train_indexer_with_explicit_order(init_state=i1.state_dict(), step_doc_order=cfg_kl["step_doc_order"][96:], selected_layers=sel_layers, hidden_size=profile.hidden_size, backbone_fp=g_fp, docs=mix_pool, teacher_name="T2_block_loo", kl_support_mode="student_top_m", device=device, lr=5e-4)
        else:
            idx_k, tm_k = _train_indexer_with_explicit_order(init_state=cfg_kl["state_dict"], step_doc_order=cfg_kl["step_doc_order"], selected_layers=sel_layers, hidden_size=profile.hidden_size, backbone_fp=g_fp, docs=mix_pool, teacher_name="T2_block_loo", kl_support_mode=klm, aux_student_top_m_weight=aux_w, retrieval_margin_weight=ret_w, device=device)
        en_k = _eval_indexer_production_semantics(indexer=idx_k, selected_layers=sel_layers, eval_docs=ev_4k, wo_map=wo_map, device=device)
        er_k = _eval_indexer_production_semantics(indexer=idx_k, selected_layers=sel_layers, eval_docs=ret_ev_d, wo_map=wo_map, device=device)
        kl_hybrids[kname] = {"train_meta": tm_k, "eval_natural_6docs": en_k, "eval_retrieval_4docs": er_k}
        print(f"  [P3B KL HYBRID {kname:32s}] NAT_L2={en_k['h3_r1_output_rel_l2']:.4f} WO={en_k['h3_r1_post_wo_rel_l2']:.4f} | RET_REC={er_k['evidence_block_recall']:.3f} DECOY={er_k['decoy_block_capture_rate']:.3f}", flush=True)
    write_immutable_unit_json(out_dir, exp_id="p3b_kl_support_hybrids", context_len=4096, arm_id="T0_to_T4", payload=kl_hybrids)

    del p2k, p4k, p8k, ev_2k, ev_8k, ev_16k, ev_4k, ret_tr_d, ret_ev_d
    gc.collect()
    torch.cuda.empty_cache()
    return {"p3a_stratified_3seeds": sched_results, "p3b_kl_hybrids": kl_hybrids}


def _run_priority4_qwen35_timing_and_ulp_audit(
    *,
    q_mod: torch.nn.Module,
    q_ad: Any,
    q_prof: Any,
    q_idx: UniversalBlockIndexer,
    q_pids_32k: torch.Tensor,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """PRIORITY 4 (§2.7 & §9): Qwen3.5-9B 32K Timing (Dense vs HHSA K=4096 vs CSA2 L3) + Step-by-Step ULP Audit!"""
    q_fl = list(int(x) for x in q_prof.full_attention_layers)
    # CPU-discovered CSA2 topology: pair leader fl[2i] -> follower fl[2i+1]!
    q_csa2 = {q_fl[i + 1]: q_fl[i] for i in range(0, len(q_fl) - 1, 2)}

    # 1. Step-by-step logit diff audit at 4K (distinguishes token determinism vs BF16 ULP accumulation!)
    q_4k = q_pids_32k[:, :4096].to(device)
    ulp_audit: dict[str, Any] = {}
    with UnifiedProductionSession(
        model=q_mod, adapter=q_ad, profile=q_prof, indexer=q_idx, prompt_ids=q_4k,
        k_budget=2048, kv_mode="kivi_k8v4", prefill_design="streaming_bounded_staging",
        prefill_chunk_size=2048, graph_mode="eager", max_new_tokens=140, use_triton=True,
    ) as qs:
        t0_lgs: dict[int, torch.Tensor] = {}
        t0_toks: list[int] = []
        t1_diffs: dict[int, float] = {}
        t1_toks: list[int] = []
        check_steps = (0, 1, 4, 16, 64, 127)
        for tr in range(2):
            qs.restore_prefill_snapshot()
            nxt = qs.last_prefill_logits[:, -1:, :].argmax(dim=-1)
            with torch.no_grad():
                for stp in range(128):
                    lg, nxt = qs._step_one(nxt)
                    if tr == 0:
                        t0_toks.append(int(nxt.item()))
                        if stp in check_steps:
                            t0_lgs[stp] = lg.float().clone()
                    else:
                        t1_toks.append(int(nxt.item()))
                        if stp in check_steps:
                            t1_diffs[stp] = round(float((lg.float() - t0_lgs[stp]).abs().max().item()), 6)
        ulp_audit = {
            "exact_token_determinism_128": bool(t0_toks == t1_toks),
            "bitwise_logit_equality_128": bool(all(v == 0.0 for v in t1_diffs.values())),
            "max_abs_logit_diff_by_step": {f"step_{k}": v for k, v in t1_diffs.items()},
        }
    torch.cuda.empty_cache()

    # 2. Formal 32K Timing: Dense BF16 vs HHSA K=4096 (det128 verified!)
    q_32k = q_pids_32k[:, :32640].to(device)
    dense_t, hhsa_t = [], []
    dense_toks_all, hhsa_toks_all = [], []
    # 2 warmup + 3 measured (fast & clean, exact snapshot restore!)
    with UnifiedProductionSession(
        model=q_mod, adapter=q_ad, profile=q_prof, indexer=None, prompt_ids=q_32k,
        k_budget=40000, kv_mode="bf16", prefill_design="streaming_bounded_staging",
        prefill_chunk_size=2048, graph_mode="eager", max_new_tokens=140, use_triton=False,
    ) as qd:
        for tr in range(5):
            qd.restore_prefill_snapshot()
            nxt = qd.last_prefill_logits[:, -1:, :].argmax(dim=-1)
            toks = []
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(128):
                    _, nxt = qd._step_one(nxt)
                    toks.append(int(nxt.item()))
            torch.cuda.synchronize(device)
            if tr >= 2:
                dense_t.append(round((time.perf_counter() - t0) * 1000.0 / 128.0, 4))
                dense_toks_all.append(toks)
    torch.cuda.empty_cache()

    with UnifiedProductionSession(
        model=q_mod, adapter=q_ad, profile=q_prof, indexer=q_idx, prompt_ids=q_32k,
        k_budget=4096, kv_mode="kivi_k8v4", prefill_design="streaming_bounded_staging",
        prefill_chunk_size=2048, graph_mode="eager", max_new_tokens=140, use_triton=True,
        sparse_splitkv_splits=16,
    ) as qh:
        for tr in range(5):
            qh.restore_prefill_snapshot()
            nxt = qh.last_prefill_logits[:, -1:, :].argmax(dim=-1)
            toks = []
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(128):
                    _, nxt = qh._step_one(nxt)
                    toks.append(int(nxt.item()))
            torch.cuda.synchronize(device)
            if tr >= 2:
                hhsa_t.append(round((time.perf_counter() - t0) * 1000.0 / 128.0, 4))
                hhsa_toks_all.append(toks)
    torch.cuda.empty_cache()

    res = {
        "schema": "hhsa_request_ad_p4_qwen35_32k_and_ulp_v1",
        "step_by_step_ulp_audit_4k": ulp_audit,
        "qwen35_32k_dense_tpot": compute_trial_statistics(dense_t),
        "qwen35_32k_hhsa_K4096_P16_tpot": compute_trial_statistics(hhsa_t),
        "dense_det128": all(t == dense_toks_all[0] for t in dense_toks_all),
        "hhsa_det128": all(t == hhsa_toks_all[0] for t in hhsa_toks_all),
        "speedup_hhsa_vs_dense": paired_speedup_bootstrap_ci(dense_t, hhsa_t),
        "csa2_discovered_map": q_csa2,
    }
    write_immutable_unit_json(out_dir, exp_id="p4_qwen35_32k_ulp", context_len=32640, arm_id="dense_vs_hhsa_K4096_P16", payload=res)
    print(f"  [P4 QWEN3.5 32K] Dense={res['qwen35_32k_dense_tpot']['median_ms']:.2f}ms (det={res['dense_det128']}) vs HHSA_K4096_P16={res['qwen35_32k_hhsa_K4096_P16_tpot']['median_ms']:.2f}ms (det={res['hhsa_det128']}) | sp={res['speedup_hhsa_vs_dense']['ratio_of_medians']:.4f}x | ULP={ulp_audit['max_abs_logit_diff_by_step']}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-bundle", type=Path, required=True)
    ap.add_argument("--stage4-ckpt", type=Path, required=True)
    ap.add_argument("--qwen-ckpt", type=Path, required=True)
    ap.add_argument("--wall-limit-min", type=float, default=28.0)
    ap.add_argument("--only-p2-p3-p4", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = _load_bundle(args.data_bundle)
    tr_by_lang = {lg: [r for r in bundle if r["split"] == "train_fit" and r["language"] == lg] for lg in ("en", "ja", "code")}
    dv_by_lang = {lg: [r for r in bundle if r["split"] == "dev" and r["language"] == lg] for lg in ("en", "ja", "code")}

    print(f"[AD] Loading {GEMMA4_REPO}@{GEMMA4_REV[:12]}...", flush=True)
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

    big_en = "\n".join(r["text"] for r in dv_by_lang["en"][:3]) + "\n" + tr_by_lang["en"][0]["text"]
    if not args.only_p2_p3_p4:
        # Priority 1: Same-Configuration Whole-Model CUDA Graph Validation (HIGHEST PRIORITY!)
        print("[AD P1] Running Same-Configuration Whole-Model CUDA Graph Validation (6 arms x 32K/64K speed+mem + 6-doc 8K ΔNLL)...", flush=True)
        eval_docs_6 = [
            {"doc_id": f"dv_{lg}_{i}", "language": lg, "input_ids": torch.tensor([tok_fn(dv_by_lang[lg][i]["text"])[:8320]], dtype=torch.long)}
            for lg in ("en", "ja", "code") for i in range(2)
        ]
        pids_64k = g_tok(big_en, add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids
        _run_priority1_same_config_validation(
            model=g_mod, adapter=g_ad, profile=g_prof, idx_stage4=idx_s4,
            eval_docs_6=eval_docs_6, prompt_64k=pids_64k, out_dir=out_dir, device=dev,
        )

    # Priority 2: Validated Native Chat-Template Generated-Answer Retrieval Benchmark!
    if (time.perf_counter() - t0) / 60.0 < args.wall_limit_min - 6.0:
        print(f"[AD P2] Running Validated Native Chat-Template Retrieval Benchmark (elapsed={(time.perf_counter()-t0)/60:.1f}m)...", flush=True)
        _run_priority2_validated_chat_retrieval(
            model=g_mod, tokenizer=g_tok, adapter=g_ad, profile=g_prof, idx_stage4=idx_s4, out_dir=out_dir, device=dev,
        )

    # Priority 3: Corrected Language-Stratified 3-Seed Length Schedule + KL-Support Hybrids!
    if (time.perf_counter() - t0) / 60.0 < args.wall_limit_min - 4.0:
        print(f"[AD P3] Running Corrected Language-Stratified 3-Seed Training & KL Hybrids (elapsed={(time.perf_counter()-t0)/60:.1f}m)...", flush=True)
        _run_priority3_corrected_training_science(
            model=g_mod, tokenizer=g_tok, adapter=g_ad, profile=g_prof,
            tr_by_lang=tr_by_lang, dv_by_lang=dv_by_lang, out_dir=out_dir, device=dev,
        )

    del g_mod, idx_s4
    gc.collect()
    torch.cuda.empty_cache()

    # Priority 4: Qwen3.5-9B 32K Timing + Step-by-Step Bitwise vs ULP Audit!
    if (time.perf_counter() - t0) / 60.0 < args.wall_limit_min:
        print(f"[AD P4] Loading {QWEN35_REPO}@{QWEN35_REV[:12]} (elapsed={(time.perf_counter()-t0)/60:.1f}m)...", flush=True)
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
        q_pids_32k = q_tok(big_en, add_special_tokens=False, truncation=True, max_length=32640, return_tensors="pt").input_ids
        _run_priority4_qwen35_timing_and_ulp_audit(
            q_mod=q_mod, q_ad=q_ad, q_prof=q_prof, q_idx=q_idx, q_pids_32k=q_pids_32k, out_dir=out_dir, device=dev,
        )

    write_immutable_unit_json(out_dir, exp_id="request_ad_gpu_meta", context_len="all", arm_id="complete", payload={"completed_at_utc": utc_now_iso(), "total_wall_min": round((time.perf_counter() - t0) / 60.0, 2)})
    print(f"[REQUEST AD H100 CAMPAIGN COMPLETE in {(time.perf_counter() - t0) / 60.0:.2f} min!!]", flush=True)


if __name__ == "__main__":
    main()
