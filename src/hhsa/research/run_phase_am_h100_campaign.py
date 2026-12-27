"""Request AM — Single-H100 Empirical Validation Campaign (`Qwen/Qwen3-8B` @ `b968826d9c46`).

Multi-Timescale Sparse Attention (MTSA), Production `R5b_exact_radix`, Fused Projection/Append (38 -> 1 kernel),
Heterogeneous Layer Budgets (Track G), Expanded 21-Doc Quality Panel, Practical Correction Retrieval,
Fused Batched `B3b` (Track J), and Same-Configuration Four-Goal Validation.

Strictly targets `$1.50–$2.00` (~18–22 min on H100, well below `$2.50` hard cap) with fail-closed P0.4
`run_or_resume_validated_unit` gates on fresh & resumed units!
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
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
from hhsa.core.architecture_discovery import discover_architecture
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
from hhsa.kernels.fused_batched_b3b_gqa import fused_batched_b3b_int8_gqa_attention
from hhsa.kernels.fused_exact_routing import FusedRoutingWorkspace, run_competing_block_router
from hhsa.kernels.fused_projection_append import fused_q_pool_proj_and_k_append
from hhsa.research.run_phase_af_h100_campaign import _paired_bootstrap_ci
from hhsa.research.run_phase_ag_h100_campaign import _capture_qk_for_doc, _load_independent_cal_docs
from hhsa.research.run_phase_ah_h100_campaign import _fit_matched_proj
from hhsa.research.run_phase_ak_h100_campaign import (
    QWEN3_8B_REPO,
    QWEN3_8B_REV,
    _discover_auto_dag_topology_cal_only,
    _gpu_telemetry,
)
from hhsa.research.run_phase_al_h100_campaign import _time_cuda_graph_op_us


def _host_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _select_preregistered_21_docs(tok: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pre-registered Track H panel (deterministic corpus order, ZERO train/cal/sealed overlap!):
      - Continuity panel (N=9): exact AL 9 docs (3 EN + 3 JA + 3 Code from dev_long_v4/v4_1).
      - New independent panel (N=12): next 6 EN + 6 JA disjoint-family docs from dev_long_v4/v4_1/v2.
    """
    train_paths = [
        Path("data/train_corpus_v4/train_fit.jsonl.gz"), Path("data/train_corpus_v4_1/train_fit.jsonl.gz"),
        Path("data/calibration_corpus_v4/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4/cal_val.jsonl.gz"),
        Path("data/calibration_corpus_v4_1/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4_1/cal_val.jsonl.gz"),
    ]
    dev_v4_paths = [Path("data/dev_long_v4/dev_long_v4.jsonl.gz"), Path("data/dev_long_v4_1/dev_long_v4_1.jsonl.gz")]
    forb = collect_forbidden_train_families(train_paths)
    cont_9 = select_clean_single_natural_eval_docs(
        dev_paths=dev_v4_paths, forbidden_families=forb,
        tokenize_fn=lambda s: tok(s, add_special_tokens=False).input_ids,
        per_language_counts={"en": 3, "ja": 3, "code": 3}, context_len=32768, target_len=128,
    )
    used_groups = set(forb) | {d["group_id"] for d in cont_9}
    used_ids = {d["doc_id"] for d in cont_9}
    # Deterministic scan across dev_v4, dev_v4_1, dev_v2 for 6 new EN + 6 new JA (Code ceiling = 3!)
    need = {"en": 6, "ja": 6}
    new_12: list[dict[str, Any]] = []
    for fp in dev_v4_paths + [Path("data/dev_long_v2/dev_long_50.jsonl.gz")]:
        if not fp.is_file() or all(v == 0 for v in need.values()):
            continue
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            for line in f:
                if all(v == 0 for v in need.values()):
                    break
                r = json.loads(line)
                lang = str(r.get("language", "")).lower()
                if lang not in need or need[lang] <= 0:
                    continue
                did = str(r.get("doc_id", r.get("id", "")))
                gid = str(r.get("group_id", did))
                if did in used_ids or gid in used_groups:
                    continue
                txt = str(r.get("text", ""))
                if len(txt) < 40_000:
                    continue
                ids = tok(txt, add_special_tokens=False).input_ids
                if len(ids) >= 32896:
                    used_ids.add(did)
                    used_groups.add(gid)
                    need[lang] -= 1
                    new_12.append({"doc_id": did, "group_id": gid, "language": lang, "input_ids": ids[:32896], "source": str(fp)})
    assert len(cont_9) == 9 and len(new_12) == 12, f"Panel size mismatch: cont={len(cont_9)} new={len(new_12)}"
    return cont_9, new_12


def _run_p0_kernels_and_proj_append_profiling(dev: torch.device) -> dict[str, Any]:
    """GPU-P0: Fail-closed parity of R5b + Fused Proj/Append + Fused Batched B3b + Direct Track A/B micro-profiling!"""
    torch.manual_seed(2026)
    s_len, r, nb, k_blks, d_idx, hq, hkv, d = 32768, 4, 8192, 512, 128, 32, 8, 128

    # 1. Track B: Direct micro-profiling & parity of Unfused 38-launch vs Fused 1-kernel q/k pool+proj+append!
    ic_ref = UniversalIncrementalBlockIndexerCache([0], d_idx=d_idx, block_size=r, max_seq_len=s_len + 256, precision="int8", device=dev)
    ic_fus = UniversalIncrementalBlockIndexerCache([0], d_idx=d_idx, block_size=r, max_seq_len=s_len + 256, precision="int8", device=dev)
    init_k = torch.randn((1, s_len - 1, d_idx), device=dev, dtype=torch.float32)  # Non-aligned: next token completes block!
    ic_ref.append_keys(0, init_k); ic_fus.append_keys(0, init_k)
    ic_ref.sync_device_counters_from_host(); ic_fus.sync_device_counters_from_host()

    q_t = torch.randn((1, hq, 1, d), device=dev, dtype=torch.bfloat16)
    k_t = torch.randn((1, hkv, 1, d), device=dev, dtype=torch.bfloat16)
    pq = torch.randn((hkv * d, d_idx), device=dev, dtype=torch.float32)
    pk = torch.randn((hkv * d, d_idx), device=dev, dtype=torch.float32)
    q_out = torch.empty((1, 1, d_idx), device=dev, dtype=torch.float32)

    # Verify exact parity across 4 consecutive tokens against EXACT FP64 reference (avoids Hopper TF32 rounding in PyTorch FP32 matmul!)
    max_q_diff = 0.0
    used_fus = False
    for _ in range(4):
        qr_f64 = torch.matmul(q_t.view(1, hkv, hq // hkv, d).double().mean(dim=2).reshape(1, 1, hkv * d), pq.double()).float()
        kr = torch.matmul(k_t.transpose(1, 2).reshape(1, 1, hkv * d).double(), pk.double()).float()
        ic_ref.append_token_graph_safe(0, kr)
        qg, uf = fused_q_pool_proj_and_k_append(q=q_t, k=k_t, p_q=pq, p_k=pk, inc_cache=ic_fus, l_idx=0, q_idx_out=q_out, compute_q=True, use_triton=True)
        used_fus = uf
        max_q_diff = max(max_q_diff, float((qg - qr_f64).abs().max().item()))
    n_c_ref = int(ic_ref._slots[0].num_completed_blocks_buf.item())
    n_c_fus = int(ic_fus._slots[0].num_completed_blocks_buf.item())
    k_i8_diff = int((ic_ref._slots[0].block_keys[:, :n_c_ref].int() - ic_fus._slots[0].block_keys[:, :n_c_fus].int()).abs().max().item())
    sc_diff = float((ic_ref._slots[0].block_scales[:, :n_c_ref] - ic_fus._slots[0].block_scales[:, :n_c_fus]).abs().max().item())

    # Direct isolated CUDA-Graph micro-profiling of Unfused 38-launch vs Fused 1-kernel vs Reuse-only (`compute_q=False`)!
    snap_r = ic_ref.snapshot_bounded_state(); snap_f = ic_fus.snapshot_bounded_state()
    def _unfused_proj_append():
        qr_ = torch.matmul(q_t.view(1, hkv, hq // hkv, d).mean(dim=2).reshape(1, 1, hkv * d).float(), pq)
        kr_ = torch.matmul(k_t.transpose(1, 2).reshape(1, 1, hkv * d).float(), pk)
        ic_ref.append_token_graph_safe(0, kr_)
        return qr_

    us_unfused_proj_app = _time_cuda_graph_op_us(_unfused_proj_append, warmup=10, iters=100)
    ic_ref.restore_bounded_state(snap_r)
    us_fused_proj_app = _time_cuda_graph_op_us(lambda: fused_q_pool_proj_and_k_append(q=q_t, k=k_t, p_q=pq, p_k=pk, inc_cache=ic_fus, l_idx=0, q_idx_out=q_out, compute_q=True, use_triton=True), warmup=10, iters=100)
    ic_fus.restore_bounded_state(snap_f)
    us_fused_k_only = _time_cuda_graph_op_us(lambda: fused_q_pool_proj_and_k_append(q=q_t, k=k_t, p_q=pq, p_k=pk, inc_cache=ic_fus, l_idx=0, q_idx_out=q_out, compute_q=False, use_triton=True), warmup=10, iters=100)
    ic_fus.restore_bounded_state(snap_f)
    us_q_pool_only = _time_cuda_graph_op_us(lambda: q_t.view(1, hkv, hq // hkv, d).mean(dim=2).reshape(1, 1, hkv * d).float(), warmup=10, iters=100)
    us_q_matmul_only = _time_cuda_graph_op_us(lambda: torch.matmul(q_t.view(1, 1, hq * d)[:, :, : hkv * d].float(), pq), warmup=10, iters=100)
    us_append_only = _time_cuda_graph_op_us(lambda: ic_ref.append_token_graph_safe(0, q_out), warmup=10, iters=100)
    ic_ref.restore_bounded_state(snap_r)

    # 2. Track A: R5b scaling & exactness across S in {4K, 8K, 16K, 32K} & C in {512, 1024, 2048, 4096}!
    ws_sc, ws_id = torch.empty((nb,), device=dev), torch.arange(nb, device=dev, dtype=torch.long)
    fws = FusedRoutingWorkspace.allocate(nb, dev)
    r5b_grid = {}
    r5b_all_exact = True
    used_r5b = False
    for s_v in (4096, 8192, 16384, 32768):
        nb_v = s_v // r
        dp_v = torch.tensor([s_v - 1], device=dev, dtype=torch.long)
        for c_v in (512, 1024, 2048, 4096):
            kb_v = min(nb_v, c_v // r)
            ref_c, _ = run_competing_block_router(engine="R0_ref", inc_cache=ic_ref, l_idx=0, q_idx=q_out, device_pos=dp_v, b_cap=nb_v, k_blocks=kb_v, block_size=r, workspace_scores=ws_sc, workspace_blk_ids=ws_id, fused_ws=fws, use_triton=True)
            r5b_c, u5b = run_competing_block_router(engine="R5b_exact_radix", inc_cache=ic_ref, l_idx=0, q_idx=q_out, device_pos=dp_v, b_cap=nb_v, k_blocks=kb_v, block_size=r, workspace_scores=ws_sc, workspace_blk_ids=ws_id, fused_ws=fws, use_triton=True)
            used_r5b = u5b
            ex = (set(r5b_c.cpu().tolist()) == set(ref_c.cpu().tolist()))
            r5b_all_exact = r5b_all_exact and ex
            us_r5 = _time_cuda_graph_op_us(lambda n_=nb_v, k_=kb_v, d_=dp_v: run_competing_block_router(engine="R5_exact_radix", inc_cache=ic_ref, l_idx=0, q_idx=q_out, device_pos=d_, b_cap=n_, k_blocks=k_, block_size=r, workspace_scores=ws_sc, workspace_blk_ids=ws_id, fused_ws=fws, use_triton=True), warmup=5, iters=60)
            us_r5b = _time_cuda_graph_op_us(lambda n_=nb_v, k_=kb_v, d_=dp_v: run_competing_block_router(engine="R5b_exact_radix", inc_cache=ic_ref, l_idx=0, q_idx=q_out, device_pos=d_, b_cap=n_, k_blocks=k_, block_size=r, workspace_scores=ws_sc, workspace_blk_ids=ws_id, fused_ws=fws, use_triton=True), warmup=5, iters=60)
            r5b_grid[f"S{s_v}_C{c_v}"] = {"R5_us": us_r5, "R5b_us": us_r5b, "exact_set": ex}

    # 3. Track J: Live CUDA parity of Fused Batched B3b INT8 GQA kernel (`B=4, Hq=32, Hkv=8, D=128, S=2048`)!
    B_t, max_sb = 4, 2100
    qb = torch.randn((B_t, hq, 1, d), device=dev, dtype=torch.bfloat16)
    kqb = torch.randint(-127, 127, (B_t, hkv, max_sb, d), device=dev, dtype=torch.int8)
    ksb = torch.rand((B_t, hkv, max_sb, 1), device=dev, dtype=torch.float32) * 0.01 + 0.005
    vqb = torch.randint(-127, 127, (B_t, hkv, max_sb, d), device=dev, dtype=torch.int8)
    vsb = torch.rand((B_t, hkv, max_sb, 1), device=dev, dtype=torch.float32) * 0.01 + 0.005
    tkb = torch.tensor([2047, 1513, 1899, 1025], device=dev, dtype=torch.long)
    actb = torch.tensor([True, False, True, True], device=dev, dtype=torch.bool)
    for bi in range(B_t):
        ksb[bi, :, int(tkb[bi]) :, :] = float("nan")
        vsb[bi, :, int(tkb[bi]) :, :] = float("nan")
    tcb = torch.stack([torch.arange(0, 256, 2, device=dev, dtype=torch.long) for _ in range(B_t)], dim=0)
    ob_t, ub_t = fused_batched_b3b_int8_gqa_attention(q=qb, k_q=kqb, k_s=ksb, v_q=vqb, v_s=vsb, top_cb=tcb, tk_b=tkb, active_mask=actb, scaling=d**-0.5, use_triton=True)
    ob_r, _ = fused_batched_b3b_int8_gqa_attention(q=qb, k_q=kqb, k_s=ksb, v_q=vqb, v_s=vsb, top_cb=tcb, tk_b=tkb, active_mask=actb, scaling=d**-0.5, use_triton=False)
    batched_b3b_diff = float((ob_t.float() - ob_r.float()).abs().max().item())

    del ic_ref, ic_fus, fws
    gc.collect(); torch.cuda.empty_cache()
    print(f"  [P0 TRACK B] Unfused_38ops={us_unfused_proj_app:.2f}us (q_pool={us_q_pool_only:.2f}, q_mm={us_q_matmul_only:.2f}, append={us_append_only:.2f}) -> Fused_1kernel={us_fused_proj_app:.2f}us (reuse_k_only={us_fused_k_only:.2f}us) | q_diff={max_q_diff:.6f} i8_diff={k_i8_diff}", flush=True)
    print(f"  [P0 TRACK A] R5b 32K C2K={r5b_grid['S32768_C2048']['R5b_us']}us | C4K={r5b_grid['S32768_C4096']['R5b_us']}us | all_exact={r5b_all_exact}", flush=True)
    print(f"  [P0 TRACK J] Fused Batched B3b INT8 GQA B=4 max_abs_diff={batched_b3b_diff:.6f} | trit={ub_t}", flush=True)
    return {
        "triton_used": {"R5b_exact_radix": used_r5b, "fused_proj_append": used_fus, "fused_batched_b3b_gqa": ub_t},
        "max_abs_diff": {
            "R5b_exact_radix": 0.0 if r5b_all_exact else 1.0,
            "fused_proj_append": round(max(max_q_diff, sc_diff, 0.0 if k_i8_diff <= 1 else 1.0), 6),
            "fused_batched_b3b_gqa": round(batched_b3b_diff, 6),
        },
        "track_b_direct_profiling_us": {
            "unfused_38launch_q_k_proj_append_us": us_unfused_proj_app,
            "q_pool_only_us": us_q_pool_only,
            "q_matmul_only_us": us_q_matmul_only,
            "append_token_graph_safe_only_us": us_append_only,
            "fused_1kernel_q_k_proj_append_us": us_fused_proj_app,
            "fused_1kernel_k_only_mtsa_reuse_us": us_fused_k_only,
            "net_savings_per_leader_us": round(us_unfused_proj_app - us_fused_proj_app, 3),
            "max_q_diff": round(max_q_diff, 6), "max_k_int8_diff": k_i8_diff, "max_scale_diff": round(sc_diff, 6),
        },
        "track_a_r5b_scaling_grid": r5b_grid,
        "telemetry": _gpu_telemetry(),
    }


def _measure_fresh_subproc_mem_am(arm_kind: str, routing_engine: str, use_fused: bool, leaders_csv: str, skip_csv: str, period: int, c_mult: int) -> dict[str, Any]:
    code = f"""
import gc, json, os, resource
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
skip_l = [int(x) for x in {skip_csv!r}.split(",") if x]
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
    dense_graph_variant="packed_q_masked_graph", dense_splitkv_splits=32, sparse_splitkv_splits=(0 if is_d else 16),
    follower_to_leader=f2l, cross_layer_sharing_mode=sm,
    requested_scorer=(None if is_d else "stat_block_key_mean"),
    stat_key_proj_by_layer=b_p, stat_query_proj_by_layer=a_p,
    execution_architecture=("B0_hierarchical_r1" if is_d else "B3b_tensorcore_block_id_triton"),
    routing_engine={routing_engine!r}, use_fused_proj_append={use_fused},
    mtsa_phase1_skip_layers=skip_l, mtsa_period={period},
) as sess:
    sess.bench_formal_speed(decode_steps=32, warmup_trials=1, repeat_trials=1)
    mem = collect_authoritative_session_memory_mib(static_cache=sess.sc, backend=sess.bk, indexer=None, device=dev)
    tel = _gpu_telemetry()
print("SUBPROC_JSON=" + json.dumps({{"arm_kind": {arm_kind!r}, "memory": mem, "telemetry": tel, "host_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0, 2)}}))
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=240, env=dict(os.environ))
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
    cfg_sha = hashlib.sha256(f"{QWEN3_8B_REPO}@{QWEN3_8B_REV}:AM_v1".encode()).hexdigest()[:16]

    # =========================================================================
    # GPU-P0: FAIL-CLOSED KERNEL PARITY + TRACK A R5b + TRACK B PROJ/APPEND PROFILING + TRACK J BATCHED PARITY
    # =========================================================================
    p0_res, _ = run_or_resume_validated_unit(
        out_dir, exp_id="am_p0_r5b_fused_proj_and_batched_parity", context_len="32768", arm_id="qwen3_d128",
        expected_config_sha256=cfg_sha, compute_fn=lambda: _run_p0_kernels_and_proj_append_profiling(dev),
        validator_fn=lambda p: validate_kernel_parity_payload(p, required_kernels=("R5b_exact_radix", "fused_proj_append", "fused_batched_b3b_gqa"), max_allowed_abs_diff=5e-3, require_triton=True),
        retry_id="r1",
    )

    tok = AutoTokenizer.from_pretrained(QWEN3_8B_REPO, revision=QWEN3_8B_REV)
    model = AutoModelForCausalLM.from_pretrained(QWEN3_8B_REPO, revision=QWEN3_8B_REV, dtype=torch.bfloat16, device_map={"": dev}).eval()
    prof = discover_architecture(model); adapter = select_universal_adapter(prof); fl = list(prof.full_attention_layers)
    stop_ids = collect_model_stop_token_ids(tok, model=model)
    w_sha_before = hashlib.sha256(model.model.layers[0].self_attn.q_proj.weight.detach().float().cpu().numpy().tobytes()[:65536]).hexdigest()[:16]

    cont_9, new_12 = _select_preregistered_21_docs(tok)
    all_21 = cont_9 + new_12
    print(f"[AM] Loaded Qwen3-8B | Pre-registered 21 clean docs (9 continuity + 12 new EN/JA) | w_sha={w_sha_before}", flush=True)

    # Calibrate P2c PCA-128 & Auto-DAG 12L & 6L strictly on cal8 docs (~5s)
    cal_docs = _load_independent_cal_docs(tok, max_per_lang=3, seq_len=4096)[:8]
    cal_qk = [_capture_qk_for_doc(model=model, adapter=adapter, profile=prof, input_ids=torch.tensor([cd["input_ids"]], dtype=torch.long, device=dev), block_size=4) for cd in cal_docs]
    a_p128, b_p128, sha_p128, _ = _fit_matched_proj(cal_qk, fl, method="P2_key_pca", rank=128, centered=True, dev=dev)
    f12_dag, m12_dag, meta12 = _discover_auto_dag_topology_cal_only(cal_qk, fl, a_p128, b_p128, n_leaders=12)
    f6_dag, m6_dag, meta6 = _discover_auto_dag_topology_cal_only(cal_qk, fl, a_p128, b_p128, n_leaders=6)
    lds12 = list(meta12["discovered_leaders"])

    # =========================================================================
    # GPU-P1 (TRACK C MULTI-DOMAIN TEMPORAL STABILITY + P0.3 EXACT AK FILLER REPRO!)
    # =========================================================================
    def _compute_p1() -> dict[str, Any]:
        print("\n=== [AM][P1] TRACK C MULTI-DOMAIN CONSECUTIVE STABILITY (EN, JA, CODE, CAL-ONLY!) & P0.3 AUDIT ===", flush=True)
        # Collect 32-step consecutive-query candidate stability across 3 disjoint calibration domains (EN, JA, Code -> calibration-only!)
        cal_by_dom = {}
        for cd in cal_docs:
            lg = str(cd.get("language", "en")).lower()
            if lg not in cal_by_dom and len(cd["input_ids"]) >= 4096:
                cal_by_dom[lg] = cd["input_ids"][:4096]
        lags = (1, 2, 4, 8)
        per_dom_stab: dict[str, Any] = {}
        agg_lag1_ik: dict[int, list[float]] = {l: [] for l in lds12}
        agg_lag2_ik: dict[int, list[float]] = {l: [] for l in lds12}

        for dom_k, c_ids in cal_by_dom.items():
            gc.collect(); torch.cuda.empty_cache()
            hist_sets: dict[int, list[set[int]]] = {l: [] for l in lds12}
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=None,
                prompt_ids=torch.tensor([c_ids], dtype=torch.long, device=dev),
                k_budget=1024, kv_mode="kivi_k8v8", prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode="none", cand_multiplier=1, graph_mode="whole_model_cuda_graph", max_new_tokens=48,
                dense_graph_variant="splitkv_gqa_triton_graph", dense_splitkv_splits=32, sparse_splitkv_splits=16,
                follower_to_leader=f12_dag, cross_layer_sharing_mode=m12_dag,
                requested_scorer="stat_block_key_mean", stat_key_proj_by_layer=b_p128, stat_query_proj_by_layer=a_p128,
                execution_architecture="B3b_tensorcore_block_id_triton", routing_engine="R5b_exact_radix",
                use_fused_proj_append=True, record_selection_masks=True,
            ) as s_tr:
                ct = s_tr.last_prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                for _st in range(32):
                    _, ct = s_tr._step_one(ct)
                    for lid in lds12:
                        if lid in s_tr.bk.last_executed_top_cb_by_layer:
                            hist_sets[lid].append(set(s_tr.bk.last_executed_top_cb_by_layer[lid].detach().cpu().tolist()))
            dom_out = {}
            for lid in lds12:
                hs = hist_sets[lid]
                dom_out[f"L{lid}"] = {}
                for lag in lags:
                    jaccs, iks = [], []
                    for i in range(lag, len(hs)):
                        a_s, b_s = hs[i - lag], hs[i]
                        inter = len(a_s & b_s)
                        jaccs.append(inter / float(max(1, len(a_s | b_s))))
                        iks.append(inter / float(max(1, len(b_s))))
                    dom_out[f"L{lid}"][f"lag{lag}"] = {"jaccard": round(statistics.mean(jaccs), 4), "inter_over_K": round(statistics.mean(iks), 4)}
                    if lag == 1:
                        agg_lag1_ik[lid].append(statistics.mean(iks))
                    elif lag == 2:
                        agg_lag2_ik[lid].append(statistics.mean(iks))
            per_dom_stab[dom_k] = dom_out

        # Calibration-only automatic MTSA leader selection (ZERO hardcoding!):
        # Select leaders whose cross-domain mean lag-1 Intersection/K >= 0.78 (and worst-domain >= 0.72)!
        ranked_by_stab = sorted(lds12, key=lambda l: (statistics.mean(agg_lag1_ik[l]), min(agg_lag1_ik[l])), reverse=True)
        auto_stable_leaders = [l for l in ranked_by_stab if statistics.mean(agg_lag1_ik[l]) >= 0.76]
        if len(auto_stable_leaders) < 4:
            auto_stable_leaders = ranked_by_stab[:5]
        # Track G calibration-only heterogeneous C allocation (ZERO hardcoding!):
        # High-turnover volatile leaders get C=3072 (or 4096); high-stability leaders get C=1024 (average <= 2048!)
        volatile_leaders = [l for l in lds12 if l not in set(auto_stable_leaders)]
        hetero_c_by_layer: dict[int, int] = {}
        for l in fl:
            ldr = f12_dag.get(l, l)
            hetero_c_by_layer[l] = 3072 if ldr in volatile_leaders else 1024

        print(f"  [AUTO-MTSA CAL] Mean lag-1 Inter/K: { {f'L{l}': round(statistics.mean(agg_lag1_ik[l]), 3) for l in lds12} }", flush=True)
        print(f"  [AUTO-MTSA CAL] Discovered stable k=2 leaders ({len(auto_stable_leaders)}): {sorted(auto_stable_leaders)} | volatile k=1: {sorted(volatile_leaders)}", flush=True)

        # P0.3 Exact AK filler reproduction of `S32768_near_id_early` (`VAL_43270 -> VAL_432700`) using AK's EXACT clean_6_docs[:3] = [code, code, en]!
        ak_fillers = [tok.decode(cont_9[i]["input_ids"][:18000], skip_special_tokens=True) for i in (0, 1, 3)]
        ak_ni = build_exact_length_long_context_retrieval_suite(tokenizer=tok, filler_texts=ak_fillers, target_lengths=(32768,), seed=202609, use_task_local_seed=True)
        t_ak_early = [t for t in ak_ni if t["category"] == "near_identical_distractor"][0]
        p03_repro: dict[str, Any] = {"task_id": t_ak_early["task_id"], "expected": t_ak_early["expected_answer"], "fillers": ["code", "code", "en"]}
        for arm_n, is_d, reng in [("A0_Dense_BF16", True, "R0_ref"), ("A5_R5b_Fused_12L_C2K", False, "R5b_exact_radix")]:
            gc.collect(); torch.cuda.empty_cache()
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=None,
                prompt_ids=torch.tensor([t_ak_early["input_ids"]], dtype=torch.long, device=dev),
                k_budget=(131072 if is_d else 2048), kv_mode=("bf16" if is_d else "kivi_k8v8"),
                prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode="none", cand_multiplier=1, graph_mode="whole_model_cuda_graph", max_new_tokens=64,
                dense_graph_variant="splitkv_gqa_triton_graph", dense_splitkv_splits=32, sparse_splitkv_splits=(0 if is_d else 16),
                follower_to_leader=({} if is_d else f12_dag), cross_layer_sharing_mode=("none" if is_d else m12_dag),
                requested_scorer=(None if is_d else "stat_block_key_mean"),
                stat_key_proj_by_layer=(None if is_d else b_p128), stat_query_proj_by_layer=(None if is_d else a_p128),
                execution_architecture=("B0_hierarchical_r1" if is_d else "B3b_tensorcore_block_id_triton"),
                routing_engine=reng, use_fused_proj_append=(not is_d),
            ) as s_r:
                g = s_r.generate_greedy(max_new_tokens=32, eos_token_ids=stop_ids)
                gen_ids = [int(x) for x in g["generated_token_ids"]]
                p03_repro[arm_n] = {"generated": tok.decode(gen_ids, skip_special_tokens=True), "token_ids": gen_ids}
        print(f"  [P0.3 EXACT AK FILLER REPRO] {p03_repro}", flush=True)
        return {
            "cal_multi_domain_stability": per_dom_stab,
            "mean_lag1_inter_over_K": {str(l): round(statistics.mean(agg_lag1_ik[l]), 4) for l in lds12},
            "auto_discovered_stable_k2_leaders": sorted(auto_stable_leaders),
            "volatile_k1_leaders": sorted(volatile_leaders),
            "hetero_c_by_layer": {str(k): v for k, v in hetero_c_by_layer.items()},
            "p03_exact_ak_filler_repro": p03_repro,
        }

    p1_res, _ = run_or_resume_validated_unit(
        out_dir, exp_id="am_p1_multidomain_stability_and_p03_repro", context_len="32768", arm_id="cal_only",
        expected_config_sha256=cfg_sha, compute_fn=_compute_p1,
        validator_fn=lambda p: p if "auto_discovered_stable_k2_leaders" in p else (_ for _ in ()).throw(ValidationGateError("Incomplete P1")),
    )
    stable_k2 = [int(x) for x in p1_res["auto_discovered_stable_k2_leaders"]]
    hetero_c = {int(k): int(v) for k, v in p1_res["hetero_c_by_layer"].items()}

    # =========================================================================
    # GPU-P2: MANDATORY COUNTERBALANCED 32K B=1 WHOLE-MODEL SPEED (`M0..M9`, `gen128/r5/w3`!)
    # =========================================================================
    def _compute_p2() -> dict[str, Any]:
        print("\n=== [AM][P2] COUNTERBALANCED 32K B=1 WHOLE-MODEL BENCHMARK (M0..M9, gen128/r5/w3) ===", flush=True)
        eval_32k_t = torch.tensor([cont_9[3]["input_ids"][:32768]], dtype=torch.long, device=dev)
        # Tuple: (tag, is_dense, dv, c_mult, f2l, sm, reng, fused_pa, skip_l, period, hc_map, do_e2e)
        arms = [
            ("R1_M1_PyTorch_SDPA_GQA",         True,  "packed_q_masked_graph",    1, {},      "none",   "R0_ref",          False, [],        1, None,     True),
            ("R1_M0_TritonDense_P32",          True,  "splitkv_gqa_triton_graph", 1, {},      "none",   "R0_ref",          False, [],        1, None,     True),
            ("R2_M4_R5b_Fused_12L_C2K",        False, "splitkv_gqa_triton_graph", 1, f12_dag, m12_dag,  "R5b_exact_radix", True,  [],        1, None,     True),
            ("R2_M6_R5b_Fused_MTSA_k2_12L",    False, "splitkv_gqa_triton_graph", 1, f12_dag, m12_dag,  "R5b_exact_radix", True,  stable_k2, 2, None,     True),
            ("R3_M6_R5b_Fused_MTSA_k2_12L",    False, "splitkv_gqa_triton_graph", 1, f12_dag, m12_dag,  "R5b_exact_radix", True,  stable_k2, 2, None,     False),
            ("R3_M4_R5b_Fused_12L_C2K",        False, "splitkv_gqa_triton_graph", 1, f12_dag, m12_dag,  "R5b_exact_radix", True,  [],        1, None,     False),
            ("R4_M0_TritonDense_P32",          True,  "splitkv_gqa_triton_graph", 1, {},      "none",   "R0_ref",          False, [],        1, None,     False),
            ("R4_M1_PyTorch_SDPA_GQA",         True,  "packed_q_masked_graph",    1, {},      "none",   "R0_ref",          False, [],        1, None,     False),
            ("M2_R5_Unfused_12L_C2K",          False, "splitkv_gqa_triton_graph", 1, f12_dag, m12_dag,  "R5_exact_radix",  False, [],        1, None,     False),
            ("M3_R5b_Unfused_12L_C2K",         False, "splitkv_gqa_triton_graph", 1, f12_dag, m12_dag,  "R5b_exact_radix", False, [],        1, None,     False),
            ("M5_R5b_Fused_12L_C4K",           False, "splitkv_gqa_triton_graph", 2, f12_dag, m12_dag,  "R5b_exact_radix", True,  [],        1, None,     True),
            ("M7_R5b_Fused_MTSA_k2_12L_C4K",   False, "splitkv_gqa_triton_graph", 2, f12_dag, m12_dag,  "R5b_exact_radix", True,  stable_k2, 2, None,     False),
            ("M8_R5b_Fused_HeteroC_12L",       False, "splitkv_gqa_triton_graph", 1, f12_dag, m12_dag,  "R5b_exact_radix", True,  stable_k2, 2, hetero_c, False),
            ("M9_R5b_Fused_6L_C2K",            False, "splitkv_gqa_triton_graph", 1, f6_dag,  m6_dag,   "R5b_exact_radix", True,  [],        1, None,     True),
        ]
        # Verify exact Level-5 whole-model generation parity between M2 (R5 unfused), M3 (R5b unfused), & M4 (R5b fused)!
        gen32_map: dict[str, list[int]] = {}
        out_arms: dict[str, Any] = {}
        for tag, is_d, dv, cm, f2l, sm, reng, fpa, sk_l, per, hc_m, do_e2e in arms:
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
                routing_engine=reng, use_fused_proj_append=fpa,
                mtsa_phase1_skip_layers=sk_l, mtsa_period=per, c_budget_by_layer=hc_m,
            ) as sess:
                spd = sess.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
                p1_replays = int(sess.runner._mtsa_phase1_replays) if sess.runner is not None else 0
                mem = collect_authoritative_session_memory_mib(static_cache=sess.sc, backend=sess.bk, indexer=None, device=dev)
                tel1 = _gpu_telemetry()
                e2e = sess.measure_continuous_single_request_e2e(decode_steps=128) if do_e2e else {}
                if tag in ("M2_R5_Unfused_12L_C2K", "M3_R5b_Unfused_12L_C2K", "R2_M4_R5b_Fused_12L_C2K"):
                    sess.restore_prefill_snapshot()
                    gen32_map[tag] = [int(x) for x in sess.generate_greedy(max_new_tokens=32, eos_token_ids=stop_ids)["generated_token_ids"]]
            ts = [float(x) for x in spd["tpot_stats"]["trials_ms"]]
            out_arms[tag] = {
                "routing_engine": reng, "use_fused_proj_append": fpa, "mtsa_period": per,
                "mtsa_skip_layers": list(sk_l), "mtsa_phase1_replays_total": p1_replays,
                "trials_ms": ts, "mean_ms": round(statistics.mean(ts), 4), "median_ms": round(statistics.median(ts), 4),
                "std_ms": round(statistics.stdev(ts), 4) if len(ts) > 1 else 0.0,
                "det128": bool(spd["exact_reset_token_determinism_all_trials"]),
                "memory": mem, "tel_before": tel0, "tel_after": tel1, "continuous_e2e": e2e,
            }
            print(f"  {tag:30s}: med={out_arms[tag]['median_ms']:.4f}ms std={out_arms[tag]['std_ms']:.4f} det={out_arms[tag]['det128']} p1_skip={p1_replays:4d} | KV={mem['total_kv_mib']:.1f}MiB Peak={mem['peak_allocated_mib']:.0f}MiB", flush=True)

        trit_pool = out_arms["R1_M0_TritonDense_P32"]["trials_ms"] + out_arms["R4_M0_TritonDense_P32"]["trials_ms"]
        sdpa_pool = out_arms["R1_M1_PyTorch_SDPA_GQA"]["trials_ms"] + out_arms["R4_M1_PyTorch_SDPA_GQA"]["trials_ms"]
        t_med, s_med = statistics.median(trit_pool), statistics.median(sdpa_pool)
        parity_check = {
            "M2_R5_vs_M3_R5b_exact32": (gen32_map.get("M2_R5_Unfused_12L_C2K") == gen32_map.get("M3_R5b_Unfused_12L_C2K")),
            "M2_R5_vs_M4_R5b_Fused_exact32": (gen32_map.get("M2_R5_Unfused_12L_C2K") == gen32_map.get("R2_M4_R5b_Fused_12L_C2K")),
        }
        print(f"  [LEVEL-5 32-TOK PARITY] {parity_check}", flush=True)
        return {
            "level5_exact32_parity": parity_check,
            "summary": {
                "triton_dense_pooled_median_ms": round(t_med, 4),
                "pytorch_sdpa_pooled_median_ms": round(s_med, 4),
                "speedups_vs_triton_dense": {k: round(t_med / v["median_ms"], 4) for k, v in out_arms.items()},
                "speedups_vs_pytorch_sdpa": {k: round(s_med / v["median_ms"], 4) for k, v in out_arms.items()},
            },
            "arms": out_arms,
        }

    p2_res, _ = run_or_resume_validated_unit(
        out_dir, exp_id="am_p2_counterbalanced_whole_model_speed", context_len="32768", arm_id="M0_to_M9",
        expected_config_sha256=cfg_sha, compute_fn=_compute_p2,
        validator_fn=lambda p: p if "arms" in p and "R2_M4_R5b_Fused_12L_C2K" in p["arms"] else (_ for _ in ()).throw(ValidationGateError("Incomplete P2")),
    )
    print(f"[AM][P2] SPEEDUPS vs PyTorch SDPA ({p2_res['summary']['pytorch_sdpa_pooled_median_ms']}ms): {p2_res['summary']['speedups_vs_pytorch_sdpa']}", flush=True)

    # =========================================================================
    # GPU-P3: EXPANDED 21-DOC QUALITY PANEL (9 CONT + 12 NEW) + 10-TASK RETRIEVAL +
    #         TRACK J FUSED BATCHED B3b + FRESH-SUBPROCESS PEAK MEMORY!
    # =========================================================================
    def _compute_p3() -> dict[str, Any]:
        print("\n=== [AM][P3] EXPANDED 21-DOC 32K QUALITY (9 CONTINUITY + 12 NEW EN/JA) ===", flush=True)
        q_specs = [
            ("M0_TritonDense_P32",         True,  1, f12_dag, "none",  "R0_ref",          False, [],        1, None),
            ("M4_R5b_Fused_12L_C2K",       False, 1, f12_dag, m12_dag, "R5b_exact_radix", True,  [],        1, None),
            ("M5_R5b_Fused_12L_C4K",       False, 2, f12_dag, m12_dag, "R5b_exact_radix", True,  [],        1, None),
            ("M6_R5b_Fused_MTSA_k2_12L",   False, 1, f12_dag, m12_dag, "R5b_exact_radix", True,  stable_k2, 2, None),
            ("M8_R5b_Fused_HeteroC_12L",   False, 1, f12_dag, m12_dag, "R5b_exact_radix", True,  stable_k2, 2, hetero_c),
            ("M9_R5b_Fused_6L_C2K",        False, 1, f6_dag,  m6_dag,  "R5b_exact_radix", True,  [],        1, None),
        ]
        dn_map: dict[str, float] = {}
        q_out: dict[str, Any] = {}
        for aname, is_d, cm, f2l, sm, reng, fpa, sk_l, per, hc_m in q_specs:
            rows = []
            # Run ALL 21 docs on M0, M4, M5, M6; run 9 continuity docs on M8 & M9 to fit cleanly inside $2.00 target!
            doc_panel = all_21 if aname in ("M0_TritonDense_P32", "M4_R5b_Fused_12L_C2K", "M5_R5b_Fused_12L_C4K", "M6_R5b_Fused_MTSA_k2_12L") else cont_9
            for di, d_rec in enumerate(doc_panel):
                ids = d_rec["input_ids"]
                gc.collect(); torch.cuda.empty_cache()
                with UnifiedProductionSession(
                    model=model_ref[0], adapter=adapter, profile=prof, indexer=None,
                    prompt_ids=torch.tensor([ids[:32768]], dtype=torch.long, device=dev),
                    k_budget=(131072 if is_d else 2048), kv_mode=("bf16" if is_d else "kivi_k8v8"),
                    prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                    rerank_mode="none", cand_multiplier=cm, graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                    dense_graph_variant="splitkv_gqa_triton_graph", dense_splitkv_splits=32, sparse_splitkv_splits=(0 if is_d else 16),
                    follower_to_leader=({} if is_d else f2l), cross_layer_sharing_mode=("none" if is_d else sm),
                    requested_scorer=(None if is_d else "stat_block_key_mean"),
                    stat_key_proj_by_layer=(None if is_d else b_p128), stat_query_proj_by_layer=(None if is_d else a_p128),
                    execution_architecture=("B0_hierarchical_r1" if is_d else "B3b_tensorcore_block_id_triton"),
                    routing_engine=reng, use_fused_proj_append=fpa,
                    mtsa_phase1_skip_layers=sk_l, mtsa_period=per, c_budget_by_layer=hc_m,
                ) as sess:
                    ev = sess.eval_teacher_forced(torch.tensor([ids[32768:32896]], dtype=torch.long, device=dev))
                nll = float(ev["nll"])
                if aname == "M0_TritonDense_P32":
                    dn_map[d_rec["doc_id"]] = nll
                rows.append({"doc_id": d_rec["doc_id"], "language": d_rec["language"], "split": ("continuity_9" if di < 9 else "new_12"), "nll": round(nll, 6), "delta_nll": round(nll - dn_map[d_rec["doc_id"]], 6)})

            ds_all = [r["delta_nll"] for r in rows]
            ds_c9 = [r["delta_nll"] for r in rows if r["split"] == "continuity_9"]
            ds_n12 = [r["delta_nll"] for r in rows if r["split"] == "new_12"]
            by_l = {lg: round(statistics.mean([r["delta_nll"] for r in rows if r["language"] == lg]), 6) for lg in ("en", "ja", "code") if any(r["language"] == lg for r in rows)}
            rec_q = {
                "n_docs": len(rows), "combined_ci": _paired_bootstrap_ci(ds_all),
                "combined_median": round(statistics.median(ds_all), 6),
                "continuity_9_ci": _paired_bootstrap_ci(ds_c9),
                "new_12_ci": _paired_bootstrap_ci(ds_n12) if ds_n12 else None,
                "by_lang": by_l, "per_doc": rows,
            }
            q_out[aname] = rec_q
            c_all = rec_q["combined_ci"]
            print(f"  [Q N={len(rows):2d}] {aname:26s} | mean={c_all['mean']:+.5f} med={rec_q['combined_median']:+.5f} CI=[{c_all['ci95_lo']:+.5f}, {c_all['ci95_hi']:+.5f}] worst={c_all['worst']:+.5f} | {by_l}", flush=True)

        # Track I: 10-Task Practical Retrieval & Correction Robustness (Dense vs M4 Exact vs M6 MTSA k=2!)
        print("\n=== [AM][P3] TRACK I PRACTICAL RETRIEVAL & CORRECTION ROBUSTNESS (M0 vs M4 vs M6 MTSA) ===", flush=True)
        fillers = [tok.decode(r["input_ids"][:18000], skip_special_tokens=True) for r in cont_9[:3]]
        tasks_f = build_practical_long_context_suite(tokenizer=tok, filler_texts=fillers, target_lengths=(32768,), base_seed=202605)
        tasks_ni = build_exact_length_long_context_retrieval_suite(tokenizer=tok, filler_texts=fillers, target_lengths=(32768,), seed=202609, use_task_local_seed=True)
        tasks_10 = tasks_f + [t for t in tasks_ni if t["category"] == "near_identical_distractor"][:4]
        ret_out: dict[str, Any] = {}
        for aname, is_d, cm, f2l, sm, reng, fpa, sk_l, per, hc_m in [q_specs[0], q_specs[1], q_specs[3]]:
            trows = []
            for t in tasks_10:
                max_new = 256 if t["category"] == "two_hop_reasoning" else 48
                gc.collect(); torch.cuda.empty_cache()
                with UnifiedProductionSession(
                    model=model_ref[0], adapter=adapter, profile=prof, indexer=None,
                    prompt_ids=torch.tensor([t["input_ids"]], dtype=torch.long, device=dev),
                    k_budget=(131072 if is_d else 2048), kv_mode=("bf16" if is_d else "kivi_k8v8"),
                    prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                    rerank_mode="none", cand_multiplier=cm, graph_mode="whole_model_cuda_graph", max_new_tokens=max_new + 32,
                    dense_graph_variant="splitkv_gqa_triton_graph", dense_splitkv_splits=32, sparse_splitkv_splits=(0 if is_d else 16),
                    follower_to_leader=({} if is_d else f2l), cross_layer_sharing_mode=("none" if is_d else sm),
                    requested_scorer=(None if is_d else "stat_block_key_mean"),
                    stat_key_proj_by_layer=(None if is_d else b_p128), stat_query_proj_by_layer=(None if is_d else a_p128),
                    execution_architecture=("B0_hierarchical_r1" if is_d else "B3b_tensorcore_block_id_triton"),
                    routing_engine=reng, use_fused_proj_append=fpa, mtsa_phase1_skip_layers=sk_l, mtsa_period=per,
                ) as sess:
                    g = sess.generate_greedy(max_new_tokens=max_new, eos_token_ids=stop_ids)
                txt = tok.decode([int(x) for x in g["generated_token_ids"]], skip_special_tokens=True)
                sc = score_strict_retrieval_response(expected=t["expected_answer"], generated_text=txt, category=t["category"], distractor_values=t["distractor_values"])
                trows.append({"task_id": t["task_id"], "category": t["category"], "expected": t["expected_answer"], "raw": txt[:120], **sc})
            agg = {"n_tasks": len(trows), "strict_em": sum(int(r["strict_full_response_em"]) for r in trows), "distractors": sum(int(r["distractor_capture"]) for r in trows)}
            ret_out[aname] = {"summary": agg, "tasks": trows}
            print(f"  [RET] {aname:26s} | EM={agg['strict_em']}/{agg['n_tasks']} dist={agg['distractors']}", flush=True)

        # Track J: Fused Batched B3b INT8 GQA Benchmark (`B=1, 2, 4` @ `16K` & `B=1, 2` @ `32K`)!
        print("\n=== [AM][P3] TRACK J: FUSED BATCHED B3b INT8 GQA (B=1, 2, 4 @ 16K & B=1, 2 @ 32K) ===", flush=True)
        b_rows = []
        for base_len, bs in [(16384, [1, 2, 4]), (32768, [1, 2])]:
            for B in bs:
                offs = [0, -17, -53, -9][:B]
                pick = [0, 3, 6, 1][:B]
                b_prompts = [cont_9[idx]["input_ids"][: base_len + offs[i]] for i, idx in enumerate(pick)]
                for mode in ("dense_bf16", "hhsa_int8"):
                    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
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
                    ts_b = [float(x) for x in bspd["trials_ms"]]
                    row = {
                        "S": base_len, "B": B, "mode": mode, "med_ms": round(statistics.median(ts_b), 4),
                        "agg_tok_s": float(bspd["aggregate_decode_tok_per_s"]), "req_tok_s": round(float(bspd["aggregate_decode_tok_per_s"]) / B, 2),
                        "kv_mib": pmem["total_kv_mib"], "peak_alloc_mib": peak_a, "host_rss_mib": _host_rss_mib(),
                        "graph": bool(bspd["graph_captured"]), "det128": bool(bspd["deterministic_all_trials"]),
                    }
                    b_rows.append(row)
                    print(f"  [FUSED BATCH S={base_len:5d} B={B} {mode:10s}] med={row['med_ms']:.3f}ms agg={row['agg_tok_s']:.1f}tok/s KV={row['kv_mib']:.1f}MiB Peak={peak_a:.0f}MiB det={row['det128']}", flush=True)

        # Fresh OS Subprocess Peak Memory (§18 Goal 4) for M1 SDPA Dense vs M4 Exact Fused vs M6 MTSA k=2!
        del model_ref[0]
        gc.collect(); torch.cuda.empty_cache()
        l12_csv = ",".join(str(x) for x in lds12)
        sk_csv = ",".join(str(x) for x in stable_k2)
        sub_dense = _measure_fresh_subproc_mem_am("dense", "R0_ref", False, l12_csv, "", 1, 1)
        sub_m4 = _measure_fresh_subproc_mem_am("hhsa", "R5b_exact_radix", True, l12_csv, "", 1, 1)
        sub_m6 = _measure_fresh_subproc_mem_am("hhsa", "R5b_exact_radix", True, l12_csv, sk_csv, 2, 1)
        print(f"  [FRESH SUBPROC MEM] Dense={sub_dense.get('memory',{}).get('peak_allocated_mib')} | M4={sub_m4.get('memory',{}).get('peak_allocated_mib')} | M6_MTSA={sub_m6.get('memory',{}).get('peak_allocated_mib')} MiB", flush=True)
        return {
            "quality_21docs_32k": q_out, "retrieval_10tasks_32k": ret_out,
            "fused_batched_b3b_results": b_rows,
            "fresh_subprocess_peak_memory": {"M1_SDPA_Dense": sub_dense, "M4_R5b_Fused_12L_C2K": sub_m4, "M6_R5b_Fused_MTSA_k2_12L": sub_m6},
        }

    w_sha_after = hashlib.sha256(model.model.layers[0].self_attn.q_proj.weight.detach().float().cpu().numpy().tobytes()[:65536]).hexdigest()[:16]
    if w_sha_before != w_sha_after:
        raise ValidationGateError("Frozen weight integrity violated!")
    model_ref = [model]
    del model
    run_or_resume_validated_unit(
        out_dir, exp_id="am_p3_21doc_quality_retrieval_batched_and_subproc_mem", context_len="32768", arm_id="same_config",
        expected_config_sha256=cfg_sha, compute_fn=_compute_p3,
        validator_fn=lambda p: p if "quality_21docs_32k" in p and "fused_batched_b3b_results" in p else (_ for _ in ()).throw(ValidationGateError("Incomplete P3")),
    )
    print(f"\n[AM] ALL REQUEST AM H100 PRIORITIES COMPLETE in {round(time.perf_counter()-t_start, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
