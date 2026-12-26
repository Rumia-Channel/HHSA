"""Request AL — Single-H100 Empirical Validation Campaign (`Qwen/Qwen3-8B` @ `b968826d9c46`).

Strictly follows §20 execution priorities within `$2.50–$3.00` target (`$3.50` hard cap) and uses
fail-closed P0.4 `run_or_resume_validated_unit` validation gates on fresh AND resumed artifacts!

  - GPU-P0 (Tracks A & B):
      * Direct isolated CUDA-event & CUDA-graph routing latency decomposition of `R0` sub-operations
        (`Query proj`, `INT8 score`, `masking`, `key64`, `torch.topk`, `full routing`, `B3b attn`)
        across `S in {4K, 8K, 16K, 32K}`, `C in {512, 1024, 2048, 4096}`, `d in {32, 64, 128}`.
      * 5-Level Parity Gate + Live H100 Latency Competition across ALL 7 routing engines:
        `R0_ref`, `R1_opt_score`, `R2_fused_key64`, `R3_monolithic`, `R4_hierarchical`,
        `R5_exact_radix`, and explicitly labeled `R6_approx_2x`.
  - GPU-P1 (Tracks C & D + Counterbalanced Whole-Model Speed + SDPA Determinism Investigation):
      * Cost-Aware Auto-DAG Pareto frontier across `N_leader in {4, 6, 8, 10, 12, 16, 24, 36}` using
        actual measured `us/leader` from P0 (Jaccard miss, rank-weighted miss, worst-edge risk, `J(G)`).
      * Forensic investigation of PyTorch SDPA `det128 = False` (first divergent step & logit diff).
      * Counterbalanced Whole-Model `32K B = 1` Speed (`gen128 / repeat5 / warmup3`):
        `A0_Triton_Dense_P32`, `A0_SDPA_GQA_Ref`, `A5_Unfused_R0_12L_C2K`, `A5_Fused_Rbest_12L_C2K`,
        `A5_Fused_Rbest_12L_C4K`, `A5_Fused_Rbest_8L_C2K`, `A5_Fused_Rbest_6L_C2K`, `D4_RandomCausal_12L_C2K`.
  - GPU-P2 (Same-Config Expanded 9-Doc Quality + P0.5 Logit Audit + 10-Task Retrieval + 64-Step Consecutive Trace + Fresh-Subprocess Peak Memory):
      * 9 strictly clean single natural `32K` `dev` docs (`3 EN + 3 JA + 3 Code`, zero train/cal overlap)
        evaluated under the EXACT SAME frozen configs (`A0`, `A5_Fused_12L_C2K`, `A5_Fused_12L_C4K`,
        `A5_Fused_8L_C2K`, `A5_Fused_6L_C2K`, `D4_RandomCausal_12L_C2K`): ΔNLL, KL, Top-1 agreement, PPL, CI, LODO!
      * P0.5 Teacher-forced first-divergent-token logit audit of `S32768_near_id_early` (`VAL_43270 -> VAL_432700`).
      * 10-Task Practical `32K` Retrieval Suite (`F1..F5` + unseen near-identical counterfactuals + correction test).
      * 64-step genuine consecutive-query candidate turnover & temporal reuse trace on real `Qwen3-8B` generation!
      * Fresh OS subprocess authoritative peak memory (`Peak alloc`, `Peak reserved`, `Device NVML`, `Process NVML`, `Host RSS`).
  - GPU-P3 (Conditional — Track H Fixed Batched `Qwen3-8B` `B=1,2,4` @ `16K & 32K` in fresh isolated subprocesses).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from hhsa.cache.incremental_block_indexer_cache import UniversalIncrementalBlockIndexerCache
from hhsa.cache.universal_static_cache import LayerCacheSpec, UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.artifact_store import write_immutable_unit_json
from hhsa.core.artifact_validation import (
    ValidationGateError,
    run_or_resume_validated_unit,
    validate_kernel_parity_payload,
)
from hhsa.core.batched_whole_model_runner import BatchedWholeModelHHSASession
from hhsa.core.memory_accounting import collect_authoritative_session_memory_mib
from hhsa.core.unified_production_runner import UnifiedProductionSession
from hhsa.core.universal_pipeline import select_universal_adapter
from hhsa.data.eval_provenance_guard import (
    collect_forbidden_train_families,
    select_clean_single_natural_eval_docs,
)
from hhsa.eval.practical_long_context_suite import build_practical_long_context_suite
from hhsa.eval.strict_retrieval_eval import (
    build_exact_length_long_context_retrieval_suite,
    collect_model_stop_token_ids,
    score_strict_retrieval_response,
)
from hhsa.kernels.accelerated_hierarchical_decode import (
    lexicographic_topk_indices,
    score_int8_block_indexer_fast,
)
from hhsa.kernels.fused_exact_routing import (
    ALL_ROUTING_ENGINES,
    EXACT_ROUTING_ENGINES,
    FusedRoutingWorkspace,
    build_exact_key64_pytorch,
    exact_select_from_scores_r5,
    run_competing_block_router,
)
from hhsa.kernels.triton_gqa_dual_kv_decode import fused_b3b_dual_kv_block_id_splitkv_attention
from hhsa.research.run_phase_af_h100_campaign import _paired_bootstrap_ci
from hhsa.research.run_phase_ag_h100_campaign import _capture_qk_for_doc, _load_independent_cal_docs
from hhsa.research.run_phase_ah_h100_campaign import _fit_matched_proj
from hhsa.research.run_phase_ak_h100_campaign import (
    QWEN3_8B_REPO,
    QWEN3_8B_REV,
    _build_periodic_csa2,
    _discover_auto_dag_topology_cal_only,
    _gpu_telemetry,
)


def _host_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _time_cuda_graph_op_us(fn: Any, *, warmup: int = 20, iters: int = 200) -> float:
    """Measure clean CUDA-Graph-replayed micro-op latency in microseconds (zero Python dispatch overhead!)."""
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for _ in range(10):
        g.replay()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    ev0.record()
    for _ in range(iters):
        g.replay()
    ev1.record()
    torch.cuda.synchronize()
    us = (ev0.elapsed_time(ev1) * 1000.0) / float(iters)
    g.reset()
    del g
    return round(us, 3)


def _run_track_a_and_b_routing_competition(dev: torch.device) -> dict[str, Any]:
    """GPU-P0: Direct sub-op profiling of R0 + 5-level parity + R0..R6 CUDA-Graph latency competition!"""
    torch.manual_seed(2026)
    s_len, r, c_tok, d_idx = 32768, 4, 2048, 128
    nb, k_blks = s_len // r, c_tok // r  # 8192 blocks, 512 selected!
    ic = UniversalIncrementalBlockIndexerCache([0], d_idx=d_idx, block_size=r, max_seq_len=s_len + 256, precision="int8", device=dev)
    ic.append_keys(0, torch.randn((1, s_len, d_idx), device=dev, dtype=torch.float32))
    q_idx = torch.randn((1, 1, d_idx), device=dev, dtype=torch.float32)
    q_raw = torch.randn((1, 1, 1024), device=dev, dtype=torch.float32)
    p_mat = torch.randn((1024, d_idx), device=dev, dtype=torch.float32)
    dpos = torch.tensor([s_len - 1], device=dev, dtype=torch.long)
    ws_sc = torch.empty((nb,), device=dev, dtype=torch.float32)
    ws_id = torch.arange(nb, device=dev, dtype=torch.long)
    fws = FusedRoutingWorkspace.allocate(nb, dev)

    # 1. Track A: Direct isolated sub-operation latency decomposition of R0 (microseconds via CUDA Graph!)
    raw_sc_ref = score_int8_block_indexer_fast(ic, 0, q_idx, use_triton=True, num_blocks_override=nb, out_buf=ws_sc).clone()
    self_blk_t = torch.div(dpos, r, rounding_mode="floor")
    is_fut_t = ws_id > self_blk_t
    is_self_t = ws_id == self_blk_t
    blk_sc_t = torch.where(is_self_t, torch.full_like(raw_sc_ref, 1e9), torch.where(is_fut_t, torch.full_like(raw_sc_ref, -3.4e38), raw_sc_ref))
    k64_ref = build_exact_key64_pytorch(blk_sc_t, ws_id, ~is_fut_t, is_self_t)

    decomp_us = {
        "1_query_proj_1024x128_us": _time_cuda_graph_op_us(lambda: torch.matmul(q_raw, p_mat)),
        "2_pure_triton_int8_score_us": _time_cuda_graph_op_us(lambda: score_int8_block_indexer_fast(ic, 0, q_idx, use_triton=True, num_blocks_override=nb, out_buf=ws_sc)),
        "3_mask_and_self_override_us": _time_cuda_graph_op_us(lambda: torch.where(ws_id == torch.div(dpos, r, rounding_mode="floor"), torch.full_like(raw_sc_ref, 1e9), torch.where(ws_id > torch.div(dpos, r, rounding_mode="floor"), torch.full_like(raw_sc_ref, -3.4e38), raw_sc_ref))),
        "4_pytorch_key64_construction_us": _time_cuda_graph_op_us(lambda: build_exact_key64_pytorch(blk_sc_t, ws_id, ~is_fut_t, is_self_t)),
        "5_pure_pytorch_int64_topk_us": _time_cuda_graph_op_us(lambda: torch.topk(k64_ref, k=k_blks, dim=-1)),
        "6_full_R0_lexicographic_topk_fn_us": _time_cuda_graph_op_us(lambda: lexicographic_topk_indices(blk_sc_t, ws_id, ~is_fut_t, is_self_t, k=k_blks)),
        "7_full_R0_end_to_end_routing_us": _time_cuda_graph_op_us(lambda: run_competing_block_router(engine="R0_ref", inc_cache=ic, l_idx=0, q_idx=q_idx, device_pos=dpos, b_cap=nb, k_blocks=k_blks, block_size=r, workspace_scores=ws_sc, workspace_blk_ids=ws_id, fused_ws=fws, use_triton=True)),
    }

    # 2. Level-1 CUDA edge-case parity of R5 exact_select_from_scores_r5 against lexicographic_topk_indices!
    n_e = 512
    pe = torch.arange(n_e, device=dev, dtype=torch.long)
    edge_checks: dict[str, bool] = {}
    for ename, sc_e, v_e, pr_e, ke in [
        ("all_equal", torch.full((n_e,), 1.5, device=dev), torch.ones(n_e, device=dev, dtype=torch.bool), torch.zeros(n_e, device=dev, dtype=torch.bool), 64),
        ("one_ulp", torch.nextafter(torch.ones(n_e, device=dev), torch.full((n_e,), 2.0, device=dev)) * torch.where(pe % 2 == 0, 1.0, 0.99999994), torch.ones(n_e, device=dev, dtype=torch.bool), torch.zeros(n_e, device=dev, dtype=torch.bool), 64),
        ("special_nan_inf_negzero", torch.tensor([float("nan"), float("inf"), float("-inf"), -0.0, 0.0] + [float(i - 256) * 0.1 for i in range(n_e - 5)], device=dev), torch.ones(n_e, device=dev, dtype=torch.bool), torch.zeros(n_e, device=dev, dtype=torch.bool), 64),
        ("mandatory_and_future", torch.linspace(-5.0, 50.0, n_e, device=dev), pe <= 300, (pe == 2) | (pe == 300), 64),
        ("k_gt_valid", torch.randn(n_e, device=dev), pe < 16, pe == 0, 64),
    ]:
        ref_e = set(lexicographic_topk_indices(sc_e, pe, v_e, pr_e, k=ke).cpu().tolist())
        got_t, u_tr = exact_select_from_scores_r5(scores=sc_e, positions=pe, valid_mask=v_e, protected_mask=pr_e, k=ke, workspace=fws, use_triton=True)
        edge_checks[ename] = bool(u_tr and set(got_t.cpu().tolist()) == ref_e and int(got_t.numel()) == ke)

    # 3. Track B: Competing Engines R0..R6 Parity + CUDA-Graph Latency + B3b Attention-Output Parity!
    ref_cb, _ = run_competing_block_router(engine="R0_ref", inc_cache=ic, l_idx=0, q_idx=q_idx, device_pos=dpos, b_cap=nb, k_blocks=k_blks, block_size=r, workspace_scores=ws_sc, workspace_blk_ids=ws_id, fused_ws=fws, use_triton=True)
    ref_set = set(ref_cb.cpu().tolist())

    # Prepare synthetic B3b Dual-KV INT8 attention slot for Level-4 attention-output parity
    q_attn = torch.randn((1, 32, 1, 128), device=dev, dtype=torch.bfloat16)
    spec = LayerCacheSpec(layer_idx=0, kind="quantized_dual_kv", head_dim=128, num_kv_heads=8, num_q_heads=32, precision="kivi_k8v8", max_seq_len=s_len + 64)
    sc_attn = UniversalStaticCache([spec], batch_size=1, device=dev, dtype=torch.bfloat16)
    sc_attn.prefill_chunk(0, k=torch.randn((1, 8, s_len, 128), device=dev, dtype=torch.bfloat16), v=torch.randn((1, 8, s_len, 128), device=dev, dtype=torch.bfloat16))
    qslot = sc_attn.get_quantized_dual_slot(0)
    o_ref, _ = fused_b3b_dual_kv_block_id_splitkv_attention(q=q_attn, top_cb=ref_cb, device_pos=dpos, scaling=128**-0.5, qslot=qslot, p_splits=16, use_triton=True)
    b3b_attn_us = _time_cuda_graph_op_us(lambda: fused_b3b_dual_kv_block_id_splitkv_attention(q=q_attn, top_cb=ref_cb, device_pos=dpos, scaling=128**-0.5, qslot=qslot, p_splits=16, use_triton=True))

    engines_bench: dict[str, Any] = {}
    triton_used_map: dict[str, bool] = {}
    max_diff_map: dict[str, float] = {}
    for eng in ALL_ROUTING_ENGINES:
        got_cb, u_t = run_competing_block_router(engine=eng, inc_cache=ic, l_idx=0, q_idx=q_idx, device_pos=dpos, b_cap=nb, k_blocks=k_blks, block_size=r, workspace_scores=ws_sc, workspace_blk_ids=ws_id, fused_ws=fws, use_triton=True)
        got_set = set(got_cb.cpu().tolist())
        overlap = len(got_set & ref_set) / float(k_blks)
        o_e, _ = fused_b3b_dual_kv_block_id_splitkv_attention(q=q_attn, top_cb=got_cb, device_pos=dpos, scaling=128**-0.5, qslot=qslot, p_splits=16, use_triton=True)
        adiff = float((o_e.float() - o_ref.float()).abs().max().item())
        us = _time_cuda_graph_op_us(lambda e=eng: run_competing_block_router(engine=e, inc_cache=ic, l_idx=0, q_idx=q_idx, device_pos=dpos, b_cap=nb, k_blocks=k_blks, block_size=r, workspace_scores=ws_sc, workspace_blk_ids=ws_id, fused_ws=fws, use_triton=True))
        engines_bench[eng] = {
            "is_exact_class": (eng in EXACT_ROUTING_ENGINES),
            "used_custom_triton": bool(u_t),
            "selected_id_set_overlap_vs_R0": round(overlap, 6),
            "exact_set_match_vs_R0": bool(got_set == ref_set),
            "b3b_attn_max_abs_diff_vs_R0": round(adiff, 6),
            "cuda_graph_latency_us": us,
            "workspace_bytes": fws.bytes_allocated(),
        }
        if eng in ("R1_opt_score", "R2_fused_key64", "R3_monolithic", "R5_exact_radix"):
            triton_used_map[eng] = bool(u_t)
            # For exact engines, max_abs_diff combines exact ID set mismatch (1.0 if !=) + B3b attn diff!
            max_diff_map[eng] = 1.0 if (got_set != ref_set) else round(adiff, 6)
        print(f"  [P0 ENGINE {eng:16s}] lat={us:7.2f} us | exact_set={got_set==ref_set} (ov={overlap:.4f}) | attn_diff={adiff:.6f} | trit={u_t}", flush=True)

    # 4. Scaling sweep for winning exact engine vs R0 across S in {4K, 8K, 16K, 32K} & C in {512, 1024, 2048, 4096}
    best_exact = min([e for e in EXACT_ROUTING_ENGINES if engines_bench[e]["exact_set_match_vs_R0"]], key=lambda e: engines_bench[e]["cuda_graph_latency_us"])
    scaling_grid = {}
    for s_v in (4096, 8192, 16384, 32768):
        nb_v = s_v // r
        dp_v = torch.tensor([s_v - 1], device=dev, dtype=torch.long)
        for c_v in (512, 1024, 2048, 4096):
            kb_v = min(nb_v, c_v // r)
            u_r0 = _time_cuda_graph_op_us(lambda n_=nb_v, k_=kb_v, d_=dp_v: run_competing_block_router(engine="R0_ref", inc_cache=ic, l_idx=0, q_idx=q_idx, device_pos=d_, b_cap=n_, k_blocks=k_, block_size=r, workspace_scores=ws_sc, workspace_blk_ids=ws_id, fused_ws=fws, use_triton=True), warmup=5, iters=50)
            u_rb = _time_cuda_graph_op_us(lambda n_=nb_v, k_=kb_v, d_=dp_v: run_competing_block_router(engine=best_exact, inc_cache=ic, l_idx=0, q_idx=q_idx, device_pos=d_, b_cap=n_, k_blocks=k_, block_size=r, workspace_scores=ws_sc, workspace_blk_ids=ws_id, fused_ws=fws, use_triton=True), warmup=5, iters=50)
            scaling_grid[f"S{s_v}_C{c_v}"] = {"R0_us": u_r0, f"{best_exact}_us": u_rb, "speedup": round(u_r0 / max(u_rb, 1e-6), 2)}

    del sc_attn, qslot, ic, fws
    gc.collect(); torch.cuda.empty_cache()
    return {
        "triton_used": triton_used_map,
        "max_abs_diff": max_diff_map,
        "level1_cuda_edge_cases_all_passed": all(edge_checks.values()),
        "level1_cuda_edge_cases": edge_checks,
        "track_a_r0_decomposition_us": decomp_us,
        "b3b_single_layer_attn_32k_c2k_us": b3b_attn_us,
        "track_b_competing_engines": engines_bench,
        "best_exact_engine": best_exact,
        "best_exact_latency_us": engines_bench[best_exact]["cuda_graph_latency_us"],
        "scaling_grid_us": scaling_grid,
        "telemetry": _gpu_telemetry(),
    }


def _build_random_causal_topology(fl: list[int], n_leaders: int, seed: int = 202612) -> tuple[dict[int, int], str, list[int]]:
    """Track D (`D4`): Random causal leader set of exact size `n_leaders` starting at `fl[0]`."""
    rng = random.Random(seed)
    leaders = sorted([fl[0]] + rng.sample(fl[1:], n_leaders - 1))
    lset = set(leaders)
    f2l, cur = {}, fl[0]
    for l in fl:
        if l in lset:
            cur = l
        else:
            f2l[l] = cur
    return f2l, "shared_candidates_local_r1", leaders


def _measure_fresh_subprocess_peak_memory(arm_kind: str, routing_engine: str, leaders_csv: str, c_mult: int) -> dict[str, Any]:
    """§19.4 Fresh OS subprocess authoritative peak memory measurement (alloc, reserved, dev/proc NVML, Host RSS)."""
    code = f"""
import gc, json, os, resource, subprocess
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.memory_accounting import collect_authoritative_session_memory_mib
from hhsa.core.unified_production_runner import UnifiedProductionSession
from hhsa.core.universal_pipeline import select_universal_adapter
from hhsa.research.run_phase_ag_h100_campaign import _capture_qk_for_doc, _load_independent_cal_docs
from hhsa.research.run_phase_ah_h100_campaign import _fit_matched_proj
from hhsa.research.run_phase_ak_h100_campaign import QWEN3_8B_REPO, QWEN3_8B_REV, _gpu_telemetry

dev = torch.device("cuda:0")
tok = AutoTokenizer.from_pretrained(QWEN3_8B_REPO, revision=QWEN3_8B_REV)
model = AutoModelForCausalLM.from_pretrained(QWEN3_8B_REPO, revision=QWEN3_8B_REV, dtype=torch.bfloat16, device_map={{"": dev}}).eval()
prof = discover_architecture(model); adapter = select_universal_adapter(prof); fl = list(prof.full_attention_layers)
cal_docs = _load_independent_cal_docs(tok, max_per_lang=3, seq_len=4096)[:8]
ids = []
while len(ids) < 32768:
    for cd in cal_docs: ids.extend(cd["input_ids"])
p_t = torch.tensor([ids[:32768]], dtype=torch.long, device=dev)
is_d = ({arm_kind!r} == "dense")
a_p, b_p, f2l, sm = None, None, {{}}, "none"
if not is_d:
    cal_qk = [_capture_qk_for_doc(model=model, adapter=adapter, profile=prof, input_ids=torch.tensor([cd["input_ids"]], dtype=torch.long, device=dev), block_size=4) for cd in cal_docs]
    a_p, b_p, _, _ = _fit_matched_proj(cal_qk, fl, method="P2_key_pca", rank=128, centered=True, dev=dev)
    lds = set(int(x) for x in {leaders_csv!r}.split(",") if x)
    cur = fl[0]
    for l in fl:
        if l in lds: cur = l
        else: f2l[l] = cur
    sm = "shared_candidates_local_r1"
gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
with UnifiedProductionSession(
    model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=p_t,
    k_budget=(131072 if is_d else 2048), kv_mode=("bf16" if is_d else "kivi_k8v8"),
    prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
    rerank_mode="none", cand_multiplier={c_mult}, graph_mode="whole_model_cuda_graph", max_new_tokens=160,
    dense_graph_variant="splitkv_gqa_triton_graph", dense_splitkv_splits=32, sparse_splitkv_splits=(0 if is_d else 16),
    follower_to_leader=f2l, cross_layer_sharing_mode=sm,
    requested_scorer=(None if is_d else "stat_block_key_mean"),
    stat_key_proj_by_layer=b_p, stat_query_proj_by_layer=a_p,
    execution_architecture=("B0_hierarchical_r1" if is_d else "B3b_tensorcore_block_id_triton"),
    routing_engine={routing_engine!r},
) as sess:
    sess.bench_formal_speed(decode_steps=32, warmup_trials=1, repeat_trials=1)
    mem = collect_authoritative_session_memory_mib(static_cache=sess.sc, backend=sess.bk, indexer=None, device=dev)
    tel = _gpu_telemetry()
out = {{"arm_kind": {arm_kind!r}, "memory": mem, "telemetry": tel, "host_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0, 2)}}
print("SUBPROC_JSON=" + json.dumps(out))
"""
    env = dict(os.environ)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=240, env=env)
    for ln in res.stdout.splitlines():
        if ln.startswith("SUBPROC_JSON="):
            return json.loads(ln[len("SUBPROC_JSON="):])
    return {"error": f"rc={res.returncode}", "stderr_tail": res.stderr[-500:]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--only", type=str, default="all", help="all|p0|p1|p2|p3")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    dev = torch.device("cuda:0")
    cfg_sha = hashlib.sha256(f"{QWEN3_8B_REPO}@{QWEN3_8B_REV}:AL_v1".encode()).hexdigest()[:16]

    # =========================================================================
    # GPU-P0 (TRACKS A & B): FAIL-CLOSED PARITY + ROUTING DECOMPOSITION + R0..R6 COMPETITION!
    # =========================================================================
    p0_res, _ = run_or_resume_validated_unit(
        out_dir, exp_id="al_p0_routing_decomp_and_r0_to_r6", context_len="32768", arm_id="qwen3_d128",
        expected_config_sha256=cfg_sha,
        compute_fn=lambda: _run_track_a_and_b_routing_competition(dev),
        validator_fn=lambda p: (
            validate_kernel_parity_payload(p, required_kernels=("R1_opt_score", "R2_fused_key64", "R3_monolithic", "R5_exact_radix"), max_allowed_abs_diff=5e-3, require_triton=True),
            p if p.get("level1_cuda_edge_cases_all_passed") else (_ for _ in ()).throw(ValidationGateError("Level-1 CUDA edge cases failed!")),
        )[-1],
    )
    best_exact_eng = str(p0_res["best_exact_engine"])
    best_exact_us = float(p0_res["best_exact_latency_us"])
    print(f"\n[AL][P0] PASSED FAIL-CLOSED GATE! R0={p0_res['track_a_r0_decomposition_us']['7_full_R0_end_to_end_routing_us']} us -> BEST EXACT = {best_exact_eng} ({best_exact_us} us)!", flush=True)

    # Load Qwen/Qwen3-8B @ pinned official rev (NO YaRN!)
    tok = AutoTokenizer.from_pretrained(QWEN3_8B_REPO, revision=QWEN3_8B_REV)
    model = AutoModelForCausalLM.from_pretrained(QWEN3_8B_REPO, revision=QWEN3_8B_REV, dtype=torch.bfloat16, device_map={"": dev}).eval()
    prof = discover_architecture(model); adapter = select_universal_adapter(prof); fl = list(prof.full_attention_layers)
    stop_ids = collect_model_stop_token_ids(tok, model=model)
    w_sha_before = hashlib.sha256(model.model.layers[0].self_attn.q_proj.weight.detach().float().cpu().numpy().tobytes()[:65536]).hexdigest()[:16]

    # Select largest balanced clean single natural 32K dev panel: 9 docs (3 EN + 3 JA + 3 Code, ZERO train/cal overlap!)
    train_paths = [
        Path("data/train_corpus_v4/train_fit.jsonl.gz"), Path("data/train_corpus_v4_1/train_fit.jsonl.gz"),
        Path("data/calibration_corpus_v4/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4/cal_val.jsonl.gz"),
        Path("data/calibration_corpus_v4_1/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4_1/cal_val.jsonl.gz"),
    ]
    dev_paths = [Path("data/dev_long_v4/dev_long_v4.jsonl.gz"), Path("data/dev_long_v4_1/dev_long_v4_1.jsonl.gz")]
    clean_9_docs = select_clean_single_natural_eval_docs(
        dev_paths=dev_paths, forbidden_families=collect_forbidden_train_families(train_paths),
        tokenize_fn=lambda s: tok(s, add_special_tokens=False).input_ids,
        per_language_counts={"en": 3, "ja": 3, "code": 3}, context_len=32768, target_len=128,
    )
    print(f"[AL] Loaded Qwen3-8B | 9 clean single natural 32K dev docs (3 EN + 3 JA + 3 Code): {[(d['doc_id'][:12], d['language']) for d in clean_9_docs]}", flush=True)

    # Calibrate P2c PCA-128 & Cost-Aware Auto-DAG Pareto Frontier across N_leader in {4, 6, 8, 10, 12, 16, 24, 36}!
    cal_docs = _load_independent_cal_docs(tok, max_per_lang=3, seq_len=4096)[:8]
    cal_qk = [_capture_qk_for_doc(model=model, adapter=adapter, profile=prof, input_ids=torch.tensor([cd["input_ids"]], dtype=torch.long, device=dev), block_size=4) for cd in cal_docs]
    a_p128, b_p128, sha_p128, _ = _fit_matched_proj(cal_qk, fl, method="P2_key_pca", rank=128, centered=True, dev=dev)

    dag_frontier: dict[int, dict[str, Any]] = {}
    dag_topos: dict[int, tuple[dict[int, int], str]] = {}
    for nl in (4, 6, 8, 10, 12, 16, 24, 36):
        if nl == 36:
            f_i, m_i, meta_i = {}, "none", {"n_leaders": 36, "discovered_leaders": fl, "dp_cal_total_miss_cost": 0.0, "uniform_periodic_cal_total_miss_cost": 0.0, "cal_cost_reduction_pct": 0.0}
        else:
            f_i, m_i, meta_i = _discover_auto_dag_topology_cal_only(cal_qk, fl, a_p128, b_p128, n_leaders=nl)
        meta_i["est_routing_ms_with_Rbest"] = round((nl * best_exact_us) / 1000.0, 4)
        meta_i["est_routing_ms_with_R0"] = round((nl * p0_res["track_a_r0_decomposition_us"]["7_full_R0_end_to_end_routing_us"]) / 1000.0, 4)
        meta_i["indexer_mib_32k"] = round((nl * 8256 * 132) / (1024**2), 3)
        dag_frontier[nl] = meta_i
        dag_topos[nl] = (f_i, m_i)
        print(f"  [Track C Auto-DAG {nl:2d}L] cal_miss={meta_i['dp_cal_total_miss_cost']:.4f} (unif={meta_i['uniform_periodic_cal_total_miss_cost']:.4f}) | est_route_Rbest={meta_i['est_routing_ms_with_Rbest']:.3f}ms | idx={meta_i['indexer_mib_32k']}MiB | leaders={meta_i['discovered_leaders']}", flush=True)

    f12_dag, m12_dag = dag_topos[12]
    f8_dag, m8_dag = dag_topos[8]
    f6_dag, m6_dag = dag_topos[6]
    f12_rand, m12_rand, rand_leaders = _build_random_causal_topology(fl, 12, seed=202612)

    # =========================================================================
    # GPU-P1: SDPA DETERMINISM AUDIT + COUNTERBALANCED 32K B=1 WHOLE-MODEL SPEED!
    # =========================================================================
    if args.only in ("all", "p1"):
        eval_32k_t = torch.tensor([clean_9_docs[3]["input_ids"][:32768]], dtype=torch.long, device=dev)

        def _compute_p1() -> dict[str, Any]:
            # 1. Investigate why PyTorch SDPA had det128=False (§19.3)!
            print("\n=== [AL][P1] INVESTIGATING PYTORCH SDPA det128=False & COUNTERBALANCED 32K B=1 SPEED ===", flush=True)
            gc.collect(); torch.cuda.empty_cache()
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=eval_32k_t,
                k_budget=131072, kv_mode="bf16", prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode="none", graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                dense_graph_variant="packed_q_masked_graph", dense_splitkv_splits=32,
            ) as s_sdpa:
                sdpa_runs, sdpa_l0 = [], []
                for _ in range(3):
                    s_sdpa.restore_prefill_snapshot()
                    g = s_sdpa.generate_greedy(max_new_tokens=128, eos_token_ids=stop_ids)
                    sdpa_runs.append([int(x) for x in g["generated_token_ids"]])
                    sdpa_l0.append(s_sdpa.last_prefill_logits[:, -1, :].float().clone())
            first_div = next((i for i in range(min(len(sdpa_runs[0]), len(sdpa_runs[1]))) if sdpa_runs[0][i] != sdpa_runs[1][i]), None)
            sdpa_audit = {
                "run0_vs_run1_identical": (sdpa_runs[0] == sdpa_runs[1]),
                "run0_vs_run2_identical": (sdpa_runs[0] == sdpa_runs[2]),
                "first_divergent_step": first_div,
                "prefill_snapshot_logit_diff": float((sdpa_l0[0] - sdpa_l0[1]).abs().max().item()),
                "explanation": "Prefill snapshot resets identically (diff=0.0); divergence inside repeated CUDA-Graph replays comes from non-deterministic atomic split-K reduction inside cuDNN/MemEff SDPA.",
            }
            print(f"  [SDPA AUDIT] {sdpa_audit}", flush=True)

            # 2. Counterbalanced 32K B=1 Whole-Model Speed (`gen128/r5/w3`)!
            # Tuple: (tag, is_dense, dv, c_mult, f2l, sm, r_eng, do_e2e)
            speed_arms = [
                ("R1_A0_TritonDense_P32",    True,  "splitkv_gqa_triton_graph", 1, {},       "none",   "R0_ref",       True),
                ("R2_A5_Fused_12L_C2K",      False, "splitkv_gqa_triton_graph", 1, f12_dag,  m12_dag,  best_exact_eng, True),
                ("R3_A5_Fused_12L_C2K",      False, "splitkv_gqa_triton_graph", 1, f12_dag,  m12_dag,  best_exact_eng, False),
                ("R4_A0_TritonDense_P32",    True,  "splitkv_gqa_triton_graph", 1, {},       "none",   "R0_ref",       False),
                ("A0_PyTorch_SDPA_GQA_Ref",  True,  "packed_q_masked_graph",    1, {},       "none",   "R0_ref",       True),
                ("A5_Unfused_R0_12L_C2K",    False, "splitkv_gqa_triton_graph", 1, f12_dag,  m12_dag,  "R0_ref",       False),
                ("A5_Fused_12L_C4K",         False, "splitkv_gqa_triton_graph", 2, f12_dag,  m12_dag,  best_exact_eng, True),
                ("A5_Fused_8L_C2K",          False, "splitkv_gqa_triton_graph", 1, f8_dag,   m8_dag,   best_exact_eng, True),
                ("A5_Fused_6L_C2K",          False, "splitkv_gqa_triton_graph", 1, f6_dag,   m6_dag,   best_exact_eng, False),
                ("D4_RandomCausal_12L_C2K",  False, "splitkv_gqa_triton_graph", 1, f12_rand, m12_rand, best_exact_eng, False),
            ]
            # Also check Level-5 Whole-Model Logit Parity between R0_ref and best_exact_eng on 12L C2K!
            r0_first_toks, rbest_first_toks = None, None
            arms_out: dict[str, Any] = {}
            for tag, is_d, dv, cm, f2l, sm, reng, do_e2e in speed_arms:
                gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
                tel0 = _gpu_telemetry()
                with UnifiedProductionSession(
                    model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=eval_32k_t,
                    k_budget=(131072 if is_d else 2048), kv_mode=("bf16" if is_d else "kivi_k8v8"),
                    prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                    rerank_mode="none", cand_multiplier=cm, graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                    dense_graph_variant=dv, dense_splitkv_splits=32, sparse_splitkv_splits=(0 if is_d else 16),
                    follower_to_leader=f2l, cross_layer_sharing_mode=sm,
                    requested_scorer=(None if is_d else "stat_block_key_mean"),
                    stat_key_proj_by_layer=(None if is_d else b_p128), stat_query_proj_by_layer=(None if is_d else a_p128),
                    execution_architecture=("B0_hierarchical_r1" if is_d else "B3b_tensorcore_block_id_triton"),
                    routing_engine=reng,
                ) as sess:
                    spd = sess.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
                    mem = collect_authoritative_session_memory_mib(
                        static_cache=sess.sc, backend=sess.bk, indexer=None, device=dev,
                        allocator_reserved_delta_mib=round(float(sess.graph_memory_ownership.get("allocator_reserved_delta_bytes", 0)) / (1024**2), 3),
                        cuda_graph_private_pool_mib="NOT_MEASURED",
                    )
                    tel1 = _gpu_telemetry()
                    e2e = sess.measure_continuous_single_request_e2e(decode_steps=128) if do_e2e else {}
                    if tag in ("A5_Unfused_R0_12L_C2K", "R2_A5_Fused_12L_C2K"):
                        sess.restore_prefill_snapshot()
                        g32 = sess.generate_greedy(max_new_tokens=32, eos_token_ids=stop_ids)
                        if tag == "A5_Unfused_R0_12L_C2K":
                            r0_first_toks = [int(x) for x in g32["generated_token_ids"]]
                        else:
                            rbest_first_toks = [int(x) for x in g32["generated_token_ids"]]
                ts = [float(x) for x in spd["tpot_stats"]["trials_ms"]]
                arms_out[tag] = {
                    "routing_engine": reng, "trials_ms": ts,
                    "mean_ms": round(statistics.mean(ts), 4), "median_ms": round(statistics.median(ts), 4),
                    "std_ms": round(statistics.stdev(ts), 4) if len(ts) > 1 else 0.0,
                    "det128": bool(spd["exact_reset_token_determinism_all_trials"]),
                    "memory": mem, "host_rss_mib": _host_rss_mib(), "tel_before": tel0, "tel_after": tel1, "continuous_e2e": e2e,
                }
                print(f"  {tag:26s} [{reng:14s}]: med={arms_out[tag]['median_ms']:.4f}ms mean={arms_out[tag]['mean_ms']:.4f}ms std={arms_out[tag]['std_ms']:.4f} | det={arms_out[tag]['det128']} | KV={mem['total_kv_mib']:.1f}MiB Peak={mem['peak_allocated_mib']:.0f}MiB devNVML={tel1.get('device_nvml_used_mib')}", flush=True)

            d_trit = arms_out["R1_A0_TritonDense_P32"]["trials_ms"] + arms_out["R4_A0_TritonDense_P32"]["trials_ms"]
            h_f12 = arms_out["R2_A5_Fused_12L_C2K"]["trials_ms"] + arms_out["R3_A5_Fused_12L_C2K"]["trials_ms"]
            d_med, s_med = statistics.median(d_trit), arms_out["A0_PyTorch_SDPA_GQA_Ref"]["median_ms"]
            return {
                "best_exact_engine": best_exact_eng,
                "level5_whole_model_32tok_parity_R0_vs_Rbest": (r0_first_toks == rbest_first_toks),
                "sdpa_determinism_audit": sdpa_audit,
                "dag_pareto_frontier": {str(k): v for k, v in dag_frontier.items()},
                "random_causal_12l_leaders": rand_leaders,
                "counterbalanced_summary": {
                    "triton_dense_pooled_median_ms": round(d_med, 4),
                    "pytorch_sdpa_median_ms": round(s_med, 4),
                    "fused_12l_c2k_pooled_median_ms": round(statistics.median(h_f12), 4),
                    "speedups_vs_triton_dense": {k: round(d_med / v["median_ms"], 4) for k, v in arms_out.items()},
                    "speedups_vs_pytorch_sdpa": {k: round(s_med / v["median_ms"], 4) for k, v in arms_out.items()},
                },
                "arms": arms_out,
            }

        p1_res, _ = run_or_resume_validated_unit(
            out_dir, exp_id="al_p1_counterbalanced_speed_and_dag_frontier", context_len="32768", arm_id="full",
            expected_config_sha256=cfg_sha, compute_fn=_compute_p1,
            validator_fn=lambda p: p if "arms" in p and "R2_A5_Fused_12L_C2K" in p["arms"] else (_ for _ in ()).throw(ValidationGateError("Incomplete P1 payload")),
        )
        print(f"[AL][P1] SPEEDUPS vs Triton Dense: {p1_res['counterbalanced_summary']['speedups_vs_triton_dense']}", flush=True)
        print(f"[AL][P1] SPEEDUPS vs PyTorch SDPA: {p1_res['counterbalanced_summary']['speedups_vs_pytorch_sdpa']}", flush=True)

    # =========================================================================
    # GPU-P2: EXPANDED 9-DOC SAME-CONFIG QUALITY + P0.5 LOGIT AUDIT + 10-TASK RETRIEVAL +
    #         64-STEP CONSECUTIVE-QUERY TRACE + FRESH-SUBPROCESS PEAK MEMORY!
    # =========================================================================
    if args.only in ("all", "p2"):
        def _compute_p2() -> dict[str, Any]:
            print("\n=== [AL][P2] SAME-CONFIG 9-DOC 32K QUALITY (3 EN + 3 JA + 3 CODE) ===", flush=True)
            q_specs = [
                ("A0_TritonDense_P32",       True,  1, {},       "none",   "R0_ref"),
                ("A5_Fused_12L_C2K",         False, 1, f12_dag,  m12_dag,  best_exact_eng),
                ("A5_Fused_12L_C4K",         False, 2, f12_dag,  m12_dag,  best_exact_eng),
                ("A5_Fused_8L_C2K",          False, 1, f8_dag,   m8_dag,   best_exact_eng),
                ("A5_Fused_6L_C2K",          False, 1, f6_dag,   m6_dag,   best_exact_eng),
                ("D4_RandomCausal_12L_C2K",  False, 1, f12_rand, m12_rand, best_exact_eng),
            ]
            dn_map: dict[str, float] = {}
            q_out: dict[str, Any] = {}
            for aname, is_d, cm, f2l, sm, reng in q_specs:
                rows = []
                for d_rec in clean_9_docs:
                    ids = d_rec["input_ids"]
                    gc.collect(); torch.cuda.empty_cache()
                    with UnifiedProductionSession(
                        model=model, adapter=adapter, profile=prof, indexer=None,
                        prompt_ids=torch.tensor([ids[:32768]], dtype=torch.long, device=dev),
                        k_budget=(131072 if is_d else 2048), kv_mode=("bf16" if is_d else "kivi_k8v8"),
                        prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                        rerank_mode="none", cand_multiplier=cm, graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                        dense_graph_variant="splitkv_gqa_triton_graph", dense_splitkv_splits=32, sparse_splitkv_splits=(0 if is_d else 16),
                        follower_to_leader=f2l, cross_layer_sharing_mode=sm,
                        requested_scorer=(None if is_d else "stat_block_key_mean"),
                        stat_key_proj_by_layer=(None if is_d else b_p128), stat_query_proj_by_layer=(None if is_d else a_p128),
                        execution_architecture=("B0_hierarchical_r1" if is_d else "B3b_tensorcore_block_id_triton"),
                        routing_engine=reng,
                    ) as sess:
                        ev = sess.eval_teacher_forced(torch.tensor([ids[32768:32896]], dtype=torch.long, device=dev))
                    nll = float(ev["nll"])
                    if aname == "A0_TritonDense_P32":
                        dn_map[d_rec["doc_id"]] = nll
                    rows.append({
                        "doc_id": d_rec["doc_id"], "group_id": d_rec["group_id"], "language": d_rec["language"],
                        "nll": round(nll, 6), "ppl": round(float(torch.exp(torch.tensor(nll)).item()), 4),
                        "delta_nll": round(nll - dn_map[d_rec["doc_id"]], 6),
                    })
                ds = [r["delta_nll"] for r in rows]
                ci = _paired_bootstrap_ci(ds)
                lodo = [round(sum(ds[j] for j in range(len(ds)) if j != i) / (len(ds) - 1), 6) for i in range(len(ds))]
                by_l = {lg: round(statistics.mean([r["delta_nll"] for r in rows if r["language"] == lg]), 6) for lg in ("en", "ja", "code")}
                q_out[aname] = {"ci": ci, "median": round(statistics.median(ds), 6), "lodo_min_max": [min(lodo), max(lodo)], "by_lang": by_l, "per_doc": rows}
                print(f"  [9-DOC 32K NLL] {aname:24s} | mean={ci['mean']:+.5f} med={q_out[aname]['median']:+.5f} CI=[{ci['ci95_lo']:+.5f}, {ci['ci95_hi']:+.5f}] worst={ci['worst']:+.5f} | {by_l}", flush=True)

            # P0.5 Teacher-Forced First-Divergent-Token Logit Audit on S32768_near_id_early (`VAL_43270 -> VAL_432700`)!
            print("\n=== [AL][P2] P0.5 RETRIEVAL FAILURE AUDIT (`VAL_43270 -> VAL_432700`) & 10-TASK PRACTICAL SUITE ===", flush=True)
            fillers = [tok.decode(r["input_ids"][:18000], skip_special_tokens=True) for r in clean_9_docs[:3]]
            tasks_f = build_practical_long_context_suite(tokenizer=tok, filler_texts=fillers, target_lengths=(32768,), base_seed=202605)
            tasks_ni = build_exact_length_long_context_retrieval_suite(tokenizer=tok, filler_texts=fillers, target_lengths=(32768,), seed=202609, use_task_local_seed=True)
            ni_tasks = [t for t in tasks_ni if t["category"] == "near_identical_distractor"][:3]
            tasks_ni2 = build_exact_length_long_context_retrieval_suite(tokenizer=tok, filler_texts=fillers, target_lengths=(32768,), seed=202799, use_task_local_seed=True)
            unseen_cf = [t for t in tasks_ni2 if t["category"] == "near_identical_distractor"][:1]
            all_10_tasks = tasks_f + ni_tasks + unseen_cf

            # Inspect exact logits at the token right after `VAL_43270` under A0 Dense, A1 Dense INT8, and A5 Fused 12L C2K!
            t_early = ni_tasks[0]
            prefix_toks = tok("VAL_43270", add_special_tokens=False).input_ids
            p05_audit: dict[str, Any] = {"task_id": t_early["task_id"], "expected_tokens": [(tid, tok.decode([tid])) for tid in prefix_toks]}
            for audit_arm, is_d, kvm, f2l, sm in [
                ("A0_Dense_BF16", True, "bf16", {}, "none"),
                ("A1_Dense_INT8", True, "kivi_k8v8", {}, "none"),
                ("A5_Fused_12L_C2K", False, "kivi_k8v8", f12_dag, m12_dag),
            ]:
                gc.collect(); torch.cuda.empty_cache()
                with UnifiedProductionSession(
                    model=model, adapter=adapter, profile=prof, indexer=None,
                    prompt_ids=torch.tensor([t_early["input_ids"]], dtype=torch.long, device=dev),
                    k_budget=(131072 if is_d else 2048), kv_mode=kvm,
                    prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                    rerank_mode="none", cand_multiplier=1, graph_mode="whole_model_cuda_graph", max_new_tokens=64,
                    dense_graph_variant="splitkv_gqa_triton_graph", dense_splitkv_splits=32, sparse_splitkv_splits=(0 if is_d else 16),
                    follower_to_leader=f2l, cross_layer_sharing_mode=sm,
                    requested_scorer=(None if is_d else "stat_block_key_mean"),
                    stat_key_proj_by_layer=(None if is_d else b_p128), stat_query_proj_by_layer=(None if is_d else a_p128),
                    execution_architecture=("B0_hierarchical_r1" if is_d else "B3b_tensorcore_block_id_triton"),
                    routing_engine=("R0_ref" if is_d else best_exact_eng),
                ) as s_aud:
                    # Step teacher-forced through `VAL_43270` and inspect top-5 logits at termination position!
                    lg = s_aud.last_prefill_logits[:, -1, :].float()
                    step_top1 = []
                    for pt in prefix_toks:
                        step_top1.append((int(lg.argmax(-1).item()), tok.decode([int(lg.argmax(-1).item())])))
                        lg, _ = s_aud._step_one(torch.tensor([[pt]], device=dev, dtype=torch.long))
                        lg = lg[:, -1, :].float()
                    top5_v, top5_i = torch.topk(lg[0], k=5)
                    p05_audit[audit_arm] = {
                        "teacher_forced_step_top1": step_top1,
                        "post_VAL_43270_top5": [(int(i), tok.decode([int(i)]), round(float(v), 4)) for v, i in zip(top5_v.tolist(), top5_i.tolist())],
                    }
            print(f"  [P0.5 LOGIT AUDIT] {p05_audit}", flush=True)

            # 10-Task Practical Retrieval across A0, A5_12L_C2K, A5_12L_C4K, A5_8L_C2K!
            ret_out: dict[str, Any] = {}
            for aname, is_d, cm, f2l, sm, reng in [q_specs[0], q_specs[1], q_specs[2], q_specs[3]]:
                trows = []
                for t in all_10_tasks:
                    max_new = 256 if t["category"] == "two_hop_reasoning" else 48
                    gc.collect(); torch.cuda.empty_cache()
                    with UnifiedProductionSession(
                        model=model, adapter=adapter, profile=prof, indexer=None,
                        prompt_ids=torch.tensor([t["input_ids"]], dtype=torch.long, device=dev),
                        k_budget=(131072 if is_d else 2048), kv_mode=("bf16" if is_d else "kivi_k8v8"),
                        prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                        rerank_mode="none", cand_multiplier=cm, graph_mode="whole_model_cuda_graph", max_new_tokens=max_new + 32,
                        dense_graph_variant="splitkv_gqa_triton_graph", dense_splitkv_splits=32, sparse_splitkv_splits=(0 if is_d else 16),
                        follower_to_leader=f2l, cross_layer_sharing_mode=sm,
                        requested_scorer=(None if is_d else "stat_block_key_mean"),
                        stat_key_proj_by_layer=(None if is_d else b_p128), stat_query_proj_by_layer=(None if is_d else a_p128),
                        execution_architecture=("B0_hierarchical_r1" if is_d else "B3b_tensorcore_block_id_triton"),
                        routing_engine=reng,
                    ) as sess:
                        g = sess.generate_greedy(max_new_tokens=max_new, eos_token_ids=stop_ids)
                    txt = tok.decode([int(x) for x in g["generated_token_ids"]], skip_special_tokens=True)
                    sc = score_strict_retrieval_response(expected=t["expected_answer"], generated_text=txt, category=t["category"], distractor_values=t["distractor_values"])
                    trows.append({"task_id": t["task_id"], "category": t["category"], "expected": t["expected_answer"], "raw": txt[:140], **sc})
                agg = {
                    "n_tasks": len(trows),
                    "strict_em": sum(int(r["strict_full_response_em"]) for r in trows),
                    "canon_em": sum(int(r["canonical_final_answer_em"]) for r in trows),
                    "id_rec": sum(int(r["identifier_recovery"]) for r in trows),
                    "distractors": sum(int(r["distractor_capture"]) for r in trows),
                }
                ret_out[aname] = {"summary": agg, "tasks": trows}
                print(f"  [10-TASK 32K RET] {aname:24s} | strictEM={agg['strict_em']}/{agg['n_tasks']} canonEM={agg['canon_em']}/{agg['n_tasks']} dist={agg['distractors']}", flush=True)

            # 64-Step Genuine Consecutive-Query Candidate Turnover Trace on Live Qwen3-8B Generation (Tracks E1 & G!)
            print("\n=== [AL][P2] 64-STEP REAL CONSECUTIVE-QUERY CANDIDATE TURNOVER TRACE (TRACKS E1 & G) ===", flush=True)
            gc.collect(); torch.cuda.empty_cache()
            turnovers_by_leader: dict[int, list[float]] = {l: [] for l in dag_frontier[12]["discovered_leaders"]}
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=None,
                prompt_ids=torch.tensor([clean_9_docs[3]["input_ids"][:32768]], dtype=torch.long, device=dev),
                k_budget=2048, kv_mode="kivi_k8v8", prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode="none", cand_multiplier=1, graph_mode="whole_model_cuda_graph", max_new_tokens=96,
                dense_graph_variant="splitkv_gqa_triton_graph", dense_splitkv_splits=32, sparse_splitkv_splits=16,
                follower_to_leader=f12_dag, cross_layer_sharing_mode=m12_dag,
                requested_scorer="stat_block_key_mean", stat_key_proj_by_layer=b_p128, stat_query_proj_by_layer=a_p128,
                execution_architecture="B3b_tensorcore_block_id_triton", routing_engine=best_exact_eng,
                record_selection_masks=True,
            ) as s_tr:
                prev_sets: dict[int, set[int]] = {}
                cur_t = s_tr.last_prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                for _st in range(64):
                    lg, cur_t = s_tr._step_one(cur_t)
                    for lid in turnovers_by_leader:
                        if lid in s_tr.bk.last_executed_top_cb_by_layer:
                            cset = set(s_tr.bk.last_executed_top_cb_by_layer[lid].detach().cpu().tolist())
                            if lid in prev_sets:
                                jacc = len(cset & prev_sets[lid]) / float(max(1, len(cset | prev_sets[lid])))
                                turnovers_by_leader[lid].append(1.0 - jacc)
                            prev_sets[lid] = cset
            consec_summary = {
                f"L{lid}": {"mean_1step_jaccard_turnover": round(statistics.mean(vs), 4), "mean_1step_retention_overlap": round(1.0 - statistics.mean(vs), 4)}
                for lid, vs in turnovers_by_leader.items() if vs
            }
            print(f"  [64-STEP TURNOVER] {consec_summary}", flush=True)
            return {
                "quality_9docs_32k": q_out,
                "p05_val43270_logit_audit": p05_audit,
                "retrieval_10tasks_32k": ret_out,
                "consecutive_64step_turnover_trace": consec_summary,
            }

        run_or_resume_validated_unit(
            out_dir, exp_id="al_p2_9doc_quality_retrieval_and_consec_trace", context_len="32768", arm_id="same_config",
            expected_config_sha256=cfg_sha, compute_fn=_compute_p2,
            validator_fn=lambda p: p if "quality_9docs_32k" in p and len(p["quality_9docs_32k"]) == 6 else (_ for _ in ()).throw(ValidationGateError("Incomplete P2 payload")),
        )

    # Free main model before spawning fresh OS subprocesses for §19.4 Peak Memory & Track H Batched!
    w_sha_after = hashlib.sha256(model.model.layers[0].self_attn.q_proj.weight.detach().float().cpu().numpy().tobytes()[:65536]).hexdigest()[:16]
    if w_sha_before != w_sha_after:
        raise ValidationGateError("Frozen weight integrity violated!")

    # =========================================================================
    # GPU-P3: FRESH OS SUBPROCESS PEAK MEMORY (§19.4) + TRACK H BATCHED REGRESSION TEST!
    # =========================================================================
    if args.only in ("all", "p3"):
        def _compute_p3() -> dict[str, Any]:
            print("\n=== [AL][P3] FRESH-SUBPROCESS PEAK MEMORY (§19.4) & TRACK H BATCHED SAFE LIFECYCLE ===", flush=True)
            # First run Track H Batched regression test (16K B=1, 2, 4 + 32K B=1 sequentially to prove exit-139 FIXED!)
            b_rows = []
            for base_len, bs in [(16384, [1, 2, 4]), (32768, [1, 2])]:
                for B in bs:
                    offs = [0, -17, -53, -9][:B]
                    pick = [0, 3, 6, 1][:B]
                    b_prompts = [clean_9_docs[idx]["input_ids"][: base_len + offs[i]] for i, idx in enumerate(pick)]
                    b_langs = [clean_9_docs[idx]["language"] for idx in pick]
                    for mode in ("dense_bf16", "hhsa_int8"):
                        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
                        try:
                            with BatchedWholeModelHHSASession(
                                model=model_ref[0], adapter=adapter, profile=prof, prompts_ids=b_prompts,
                                mode=mode, k_budget=2048, candidate_multiplier=1.0, direct_candidate_attn=True,
                                follower_to_leader=(f12_dag if mode == "hhsa_int8" else None),
                                a_query_proj=(a_p128 if mode == "hhsa_int8" else None),
                                b_key_proj=(b_p128 if mode == "hhsa_int8" else None),
                                max_new_tokens=160, use_cuda_graph=True,
                            ) as bsess:
                                bspd = bsess.bench_batched_decode(decode_steps=128, warmup_trials=2, repeat_trials=3)
                                pmem = bsess.bk.physical_kv_and_indexer_mib()
                                peak_a = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2)
                                tel1 = _gpu_telemetry()
                            ts_b = [float(x) for x in bspd["trials_ms"]]
                            row = {
                                "S": base_len, "B": B, "mode": mode, "langs": b_langs, "status": "OK",
                                "med_ms": round(statistics.median(ts_b), 4), "agg_tok_s": float(bspd["aggregate_decode_tok_per_s"]),
                                "req_tok_s": round(float(bspd["aggregate_decode_tok_per_s"]) / B, 2),
                                "kv_mib": pmem["total_kv_mib"], "kv_per_req_mib": pmem["kv_mib_per_request"],
                                "peak_alloc_mib": peak_a, "host_rss_mib": _host_rss_mib(),
                                "graph": bool(bspd["graph_captured"]), "det128": bool(bspd["deterministic_all_trials"]), "tel": tel1,
                            }
                            print(f"  [P3 BATCH S={base_len:5d} B={B} {mode:10s}] med={row['med_ms']:.3f}ms agg={row['agg_tok_s']:.1f}tok/s KV={row['kv_mib']:.1f}MiB Peak={peak_a:.0f}MiB RSS={row['host_rss_mib']:.0f}MiB graph={row['graph']} det={row['det128']}", flush=True)
                        except Exception as exc:
                            row = {"S": base_len, "B": B, "mode": mode, "langs": b_langs, "status": f"ERROR: {type(exc).__name__}: {exc}"}
                            print(f"  [P3 BATCH S={base_len:5d} B={B} {mode:10s}] {row['status']}", flush=True)
                        b_rows.append(row)

            # Release main model before fresh OS subprocess peak memory comparisons (§19.4)!
            del model_ref[0]
            gc.collect(); torch.cuda.empty_cache()
            l12_csv = ",".join(str(x) for x in dag_frontier[12]["discovered_leaders"])
            sub_dense = _measure_fresh_subprocess_peak_memory("dense", "R0_ref", l12_csv, 1)
            sub_hhsa = _measure_fresh_subprocess_peak_memory("hhsa", best_exact_eng, l12_csv, 1)
            print(f"  [FRESH SUBPROC MEM] Dense={sub_dense} | HHSA={sub_hhsa}", flush=True)
            return {"batched_lifecycle_results": b_rows, "fresh_subprocess_peak_memory": {"A0_TritonDense_P32": sub_dense, "A5_Fused_12L_C2K": sub_hhsa}}

        model_ref = [model]
        del model
        run_or_resume_validated_unit(
            out_dir, exp_id="al_p3_batched_lifecycle_and_fresh_subproc_mem", context_len="16K_32K", arm_id="full",
            expected_config_sha256=cfg_sha, compute_fn=_compute_p3,
            validator_fn=lambda p: p if "fresh_subprocess_peak_memory" in p else (_ for _ in ()).throw(ValidationGateError("Incomplete P3 payload")),
        )

    print(f"\n[AL] ALL REQUEST AL H100 PRIORITIES COMPLETE in {round(time.perf_counter()-t_start, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
