"""Request AK — Single-H100 Empirical Validation Campaign on Conventional All-Global GQA (`Qwen/Qwen3-8B`).

Pinned Official Revision: `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`
  (36 ALL-global GQA-8 layers, H_q=32, H_kv=8, D=128, sliding_window=None, max_pos=40960, NO YaRN!).

Strictly follows §11 priority order inside `$2.40` active target (`$3.00` hard cap):
  - P0: Live CUDA parity of all 4 new GQA Triton kernels (`Dense BF16`, `Dense KIVI-K8V8`, `B3b Dual-KV INT8`,
        `B3b Dual-KV BF16`), native HF Qwen3 parity, frozen parameter SHA-256, and Strongest Dense selection
        (`PyTorch SDPA enable_gqa=True` vs `Triton GQA Split-KV P in {8, 16, 32, 64}`) at 8K/16K/32K.
  - P1: Controlled `B=1, S=32K` Counterbalanced Ablation (`A0` Strong Dense, `A1` Dense INT8 KV, `A2` Indep 36L,
        `A3` CSA2 12L `C=2K/4K`, `A4` Selective Cross-Layer Sharing `12L + 24x PCA-32 25%`, `A5` Auto-DAG 12L,
        `A6` Sparse BF16 12L) with `gen128/repeat5/warmup3`, raw trials, SM clock/power/temp, continuous E2E & NVML.
  - P2: Same-Configuration `32K` Natural Quality (`6` strictly clean single natural `dev` docs: `2 EN + 2 JA + 2 Code`,
        zero train/cal overlap, paired bootstrap CIs & LODO) + Practical `32K` Retrieval Suite (`F1..F5` + counterfactuals).
  - P3: Genuine Batched `Qwen3-8B` (`B=1, 2, 4` at `16K` & `32K`) with shared static workspace & CPU-offloaded snapshot,
        comparing equally optimized Batched Dense BF16 vs Batched HHSA INT8!

Atomic skip-if-exists `write_immutable_unit_json` per unit for crash-safe resumption.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from hhsa.cache.universal_static_cache import LayerCacheSpec, UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.artifact_store import write_immutable_unit_json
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
from hhsa.kernels.triton_gqa_dual_kv_decode import (
    fused_b3b_dual_kv_block_id_splitkv_attention,
    fused_gqa_splitkv_dense_bf16_attention,
    fused_gqa_splitkv_dense_kivi_k8v8_attention,
)
from hhsa.research.run_phase_af_h100_campaign import _build_csa2_topology, _paired_bootstrap_ci
from hhsa.research.run_phase_ag_h100_campaign import _capture_qk_for_doc, _load_independent_cal_docs
from hhsa.research.run_phase_ah_h100_campaign import _fit_matched_proj

QWEN3_8B_REPO = "Qwen/Qwen3-8B"
QWEN3_8B_REV = "b968826d9c46dd6066d109eabc6255188de91218"


def _unit_done(out_dir: Path, exp_id: str, ctx: str, arm: str) -> dict[str, Any] | None:
    p = out_dir / f"{exp_id}__{ctx}__{arm}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _gpu_telemetry() -> dict[str, Any]:
    out: dict[str, Any] = {"pid": os.getpid(), "process_nvml_used_mib": None, "device_nvml_used_mib": None}
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        ps = [p.strip() for p in line.split(",")]
        out.update({"sm_clock_mhz": float(ps[0]), "mem_clock_mhz": float(ps[1]), "temp_c": float(ps[2]), "power_w": float(ps[3]), "device_nvml_used_mib": float(ps[4])})
    except Exception as exc:
        out["smi_error"] = str(exc)
    try:
        plines = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()
        my_pid = str(os.getpid())
        for pl in plines:
            parts = [x.strip() for x in pl.split(",")]
            if len(parts) >= 2 and parts[0] == my_pid and parts[1].replace(".", "", 1).isdigit():
                out["process_nvml_used_mib"] = float(parts[1])
                break
    except Exception:
        pass
    return out


def _verify_cuda_gqa_kernels(dev: torch.device) -> dict[str, Any]:
    """P0: Verify numerical parity of ALL 4 new GQA Dual-KV Triton kernels on H100 (`H_q=32, H_kv=8, D=128`)."""
    torch.manual_seed(2026)
    hq, hkv, d, s_len, max_s = 32, 8, 128, 2048, 2560
    q = torch.randn((1, hq, 1, d), device=dev, dtype=torch.bfloat16)
    k_b = torch.randn((1, hkv, max_s, d), device=dev, dtype=torch.bfloat16)
    v_b = torch.randn((1, hkv, max_s, d), device=dev, dtype=torch.bfloat16)
    dpos = torch.tensor([s_len - 1], device=dev, dtype=torch.long)
    top_cb = torch.arange(0, 512, 2, device=dev, dtype=torch.long)  # 256 blocks = 1024 tokens
    sc_val = float(d**-0.5)

    od_t, u1 = fused_gqa_splitkv_dense_bf16_attention(q=q, k_buf=k_b, v_buf=v_b, device_pos=dpos, scaling=sc_val, p_splits=32, use_triton=True)
    od_r, _ = fused_gqa_splitkv_dense_bf16_attention(q=q, k_buf=k_b, v_buf=v_b, device_pos=dpos, scaling=sc_val, p_splits=32, use_triton=False)

    osb_t, u2 = fused_b3b_dual_kv_block_id_splitkv_attention(q=q, top_cb=top_cb, device_pos=dpos, scaling=sc_val, k_buf=k_b, v_buf=v_b, p_splits=16, use_triton=True)
    osb_r, _ = fused_b3b_dual_kv_block_id_splitkv_attention(q=q, top_cb=top_cb, device_pos=dpos, scaling=sc_val, k_buf=k_b, v_buf=v_b, p_splits=16, use_triton=False)

    spec = LayerCacheSpec(layer_idx=0, kind="quantized_dual_kv", head_dim=d, num_kv_heads=hkv, num_q_heads=hq, precision="kivi_k8v8", max_seq_len=max_s)
    sc = UniversalStaticCache([spec], batch_size=1, device=dev, dtype=torch.bfloat16)
    sc.prefill_chunk(0, k=k_b[:, :, :s_len, :], v=v_b[:, :, :s_len, :])
    qslot = sc.get_quantized_dual_slot(0)

    odq_t, u3 = fused_gqa_splitkv_dense_kivi_k8v8_attention(q=q, qslot=qslot, device_pos=dpos, scaling=sc_val, p_splits=32, use_triton=True)
    odq_r, _ = fused_gqa_splitkv_dense_kivi_k8v8_attention(q=q, qslot=qslot, device_pos=dpos, scaling=sc_val, p_splits=32, use_triton=False)

    osq_t, u4 = fused_b3b_dual_kv_block_id_splitkv_attention(q=q, top_cb=top_cb, device_pos=dpos, scaling=sc_val, qslot=qslot, p_splits=16, use_triton=True)
    osq_r, _ = fused_b3b_dual_kv_block_id_splitkv_attention(q=q, top_cb=top_cb, device_pos=dpos, scaling=sc_val, qslot=qslot, p_splits=16, use_triton=False)

    return {
        "triton_used": {"dense_bf16": u1, "sparse_bf16": u2, "dense_kivi_k8v8": u3, "sparse_kivi_k8v8": u4},
        "max_abs_diff": {
            "dense_bf16": round(float((od_t.float() - od_r.float()).abs().max().item()), 6),
            "sparse_bf16": round(float((osb_t.float() - osb_r.float()).abs().max().item()), 6),
            "dense_kivi_k8v8": round(float((odq_t.float() - odq_r.float()).abs().max().item()), 6),
            "sparse_kivi_k8v8": round(float((osq_t.float() - osq_r.float()).abs().max().item()), 6),
        },
    }


def _build_periodic_csa2(fl: list[int], n_leaders: int) -> tuple[dict[int, int], str]:
    """General architecture-agnostic periodic causal CSA2 topology for any number of global layers."""
    n = len(fl)
    if n_leaders >= n:
        return {}, "none"
    idxs = sorted({int(round(i * n / float(n_leaders))) for i in range(n_leaders)} | {0})
    idxs = [min(n - 1, ix) for ix in idxs]
    leaders = {fl[ix] for ix in idxs}
    f2l: dict[int, int] = {}
    cur = fl[0]
    for l in fl:
        if l in leaders:
            cur = l
        else:
            f2l[l] = cur
    return f2l, ("shared_candidates_local_r1" if f2l else "none")


def _discover_auto_dag_topology_cal_only(
    cal_qk: list[tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]],
    fl: list[int],
    a_p128: dict[int, torch.Tensor],
    b_p128: dict[int, torch.Tensor],
    *,
    n_leaders: int = 12,
    c_blks_cal: int = 128,
) -> tuple[dict[int, int], str, dict[str, Any]]:
    """Track C: Calibration-only automatic causal DAG topology discovery (ZERO hardcoded layer IDs!).
    Measures per-layer candidate-set Jaccard miss regret between every causal pair `(l_src < l_dst)`,
    and selects `n_leaders` via DP over contiguous causal partitions minimizing total calibration miss cost!"""
    n = len(fl)
    # Precompute top-C block sets per (doc, layer) on calibration data ONLY
    top_sets: list[dict[int, set[int]]] = []
    for fq, fk in cal_qk:
        ds: dict[int, set[int]] = {}
        for l in fl:
            ql = fq[l][-1].float()
            kl = fk[l].float()
            sc = (kl @ b_p128[l].cpu().float()) @ (ql @ a_p128[l].cpu().float())
            cb = min(int(sc.numel()), c_blks_cal)
            ds[l] = set(torch.topk(sc, k=cb).indices.tolist())
        top_sets.append(ds)

    # Causal edge miss cost `cost[i][j]` = mean fraction of layer j's top-C blocks missed by leader i (i <= j)
    cost = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            if i == j:
                continue
            li, lj = fl[i], fl[j]
            misses = [1.0 - len(ds[li] & ds[lj]) / float(max(1, len(ds[lj]))) for ds in top_sets]
            cost[i][j] = sum(misses) / len(misses)

    # Exact DP for choosing `n_leaders` leaders starting at `fl[0]` minimizing sum of follower miss costs
    # dp[k][j] = min total cost covering layers [0..j] using k leaders with last leader at index i <= j
    seg_cost = [[0.0] * n for _ in range(n)]
    for i in range(n):
        acc = 0.0
        for j in range(i, n):
            acc += cost[i][j]
            seg_cost[i][j] = acc

    INF = 1e9
    dp = [[INF] * n for _ in range(n_leaders + 1)]
    parent = [[-1] * n for _ in range(n_leaders + 1)]
    for j in range(n):
        dp[1][j] = seg_cost[0][j]
        parent[1][j] = 0
    for k in range(2, n_leaders + 1):
        for j in range(k - 1, n):
            for i in range(k - 1, j + 1):
                # New leader placed at i covering [i..j], previous k-1 leaders cover [0..i-1]
                val = dp[k - 1][i - 1] + seg_cost[i][j]
                if val < dp[k][j]:
                    dp[k][j] = val
                    parent[k][j] = i

    # Backtrack optimal leader indices
    ldr_idxs: list[int] = []
    cur_k, cur_end = n_leaders, n - 1
    while cur_k >= 1:
        li = parent[cur_k][cur_end]
        ldr_idxs.append(li)
        cur_end = li - 1
        cur_k -= 1
    ldr_idxs = sorted(set(ldr_idxs))
    leaders = [fl[i] for i in ldr_idxs]
    f2l: dict[int, int] = {}
    cur_ldr = leaders[0]
    for l in fl:
        if l in leaders:
            cur_ldr = l
        else:
            f2l[l] = cur_ldr

    # Compare DP calibration cost vs uniform periodic 12L cost
    f_unif, _ = _build_periodic_csa2(list(fl), n_leaders)
    unif_cost = sum(cost[fl.index(f_unif[f])][fl.index(f)] for f in f_unif)
    dp_cost = dp[n_leaders][n - 1]
    meta = {
        "method": "exact_causal_dp_jaccard_miss_cal_only",
        "n_leaders": len(leaders), "discovered_leaders": leaders,
        "dp_cal_total_miss_cost": round(dp_cost, 4),
        "uniform_periodic_cal_total_miss_cost": round(unif_cost, 4),
        "cal_cost_reduction_pct": round(100.0 * (1.0 - dp_cost / max(unif_cost, 1e-9)), 2),
    }
    return f2l, "shared_candidates_local_r1", meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--only", type=str, default="all", help="all|p0|p1|p2|p3")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    dev = torch.device("cuda:0")
    # P0.1: Live CUDA parity of all 4 new GQA Dual-KV Triton kernels
    p0_kern_prev = _unit_done(out_dir, "ak_p0_cuda_gqa_kernel_parity", "S2048", "qwen3_d128")
    if p0_kern_prev is None:
        kp = _verify_cuda_gqa_kernels(dev)
        print(f"[AK][P0] CUDA GQA Kernel Parity: {kp}", flush=True)
        write_immutable_unit_json(out_dir, exp_id="ak_p0_cuda_gqa_kernel_parity", context_len="S2048", arm_id="qwen3_d128", payload=kp)
        assert all(kp["triton_used"].values()), f"Triton kernel fell back: {kp}"
        assert max(kp["max_abs_diff"].values()) < 5e-3, f"Kernel parity failed: {kp}"

    # Load Qwen/Qwen3-8B at pinned revision (NO YaRN!)
    tok = AutoTokenizer.from_pretrained(QWEN3_8B_REPO, revision=QWEN3_8B_REV)
    model = AutoModelForCausalLM.from_pretrained(QWEN3_8B_REPO, revision=QWEN3_8B_REV, dtype=torch.bfloat16, device_map={"": dev}).eval()
    prof = discover_architecture(model)
    adapter = select_universal_adapter(prof)
    fl = list(prof.full_attention_layers)
    stop_ids = collect_model_stop_token_ids(tok, model=model)
    w_sha_before = hashlib.sha256(model.model.layers[0].self_attn.q_proj.weight.detach().float().cpu().numpy().tobytes()[:65536]).hexdigest()[:16]
    print(f"[AK] Loaded Qwen3-8B@{QWEN3_8B_REV[:12]} | L_global={len(fl)} | stop_ids={stop_ids} | w_sha={w_sha_before}", flush=True)

    # Load strictly disjoint clean 6 natural dev docs (2 EN + 2 JA + 2 Code >= 32,896 Qwen3 tokens!)
    train_paths = [
        Path("data/train_corpus_v4/train_fit.jsonl.gz"), Path("data/train_corpus_v4_1/train_fit.jsonl.gz"),
        Path("data/calibration_corpus_v4/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4/cal_val.jsonl.gz"),
        Path("data/calibration_corpus_v4_1/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4_1/cal_val.jsonl.gz"),
    ]
    dev_paths = [Path("data/dev_long_v4/dev_long_v4.jsonl.gz"), Path("data/dev_long_v4_1/dev_long_v4_1.jsonl.gz")]
    clean_6_docs = select_clean_single_natural_eval_docs(
        dev_paths=dev_paths, forbidden_families=collect_forbidden_train_families(train_paths),
        tokenize_fn=lambda s: tok(s, add_special_tokens=False).input_ids,
        per_language_counts={"en": 2, "ja": 2, "code": 2}, context_len=32768, target_len=128,
    )
    print(f"[AK] Selected {len(clean_6_docs)} strictly clean single natural 32K dev docs: {[(d['doc_id'][:14], d['language']) for d in clean_6_docs]}", flush=True)

    # Fit calibration-only Centered P2 PCA-128 (leaders) & PCA-32 (compact followers) + Track C Auto-DAG (~5s!)
    cal_docs = _load_independent_cal_docs(tok, max_per_lang=3, seq_len=4096)[:8]
    cal_qk = [_capture_qk_for_doc(model=model, adapter=adapter, profile=prof, input_ids=torch.tensor([cd["input_ids"]], dtype=torch.long, device=dev), block_size=4) for cd in cal_docs]
    a_p128, b_p128, sha_p128, _ = _fit_matched_proj(cal_qk, fl, method="P2_key_pca", rank=128, centered=True, dev=dev)
    a_p32, b_p32, sha_p32, _ = _fit_matched_proj(cal_qk, fl, method="P2_key_pca", rank=32, centered=True, dev=dev)
    f12_unif, m12_unif = _build_periodic_csa2(fl, 12)
    f12_dag, m12_dag, dag_meta = _discover_auto_dag_topology_cal_only(cal_qk, fl, a_p128, b_p128, n_leaders=12)

    # Build mixed projection dicts for Selective Cross-Layer Sharing (`A4`: 12L PCA-128 + 24 followers PCA-32!)
    a_sel = {l: (a_p32[l] if l in f12_unif else a_p128[l]) for l in fl}
    b_sel = {l: (b_p32[l] if l in f12_unif else b_p128[l]) for l in fl}
    print(f"[AK] Calibrated P2 PCA-128 (sha={sha_p128}) & PCA-32 (sha={sha_p32}) | Auto-DAG: {dag_meta}", flush=True)

    # Build calibration-only 32K prompt for Dense tuning (STRICTLY disjoint from clean_6_docs!)
    cal_32k_ids: list[int] = []
    while len(cal_32k_ids) < 32768:
        for cd in cal_docs:
            cal_32k_ids.extend(cd["input_ids"])
            if len(cal_32k_ids) >= 32768:
                break
    cal_32k_t = torch.tensor([cal_32k_ids[:32768]], dtype=torch.long, device=dev)

    # =========================================================================
    # P0: NATIVE HF PARITY + STRONGEST DENSE SELECTION (8K, 16K, 32K)
    # =========================================================================
    p0_prev = _unit_done(out_dir, "ak_p0_qwen3_correctness_and_dense_sweep", "8K_16K_32K", "full")
    if args.only in ("all", "p0") and p0_prev is None:
        print("\n=== [AK][P0] NATIVE HF PARITY & STRONGEST DENSE BASELINE SELECTION (32K CAL PROMPT) ===", flush=True)
        # Native HF reference on 512 tokens
        p_small = cal_32k_t[:, :512]
        with torch.inference_mode():
            hf_out = model(input_ids=p_small, use_cache=True)
            hf_lg = hf_out.logits[:, -1, :].float()
        with UnifiedProductionSession(
            model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=p_small,
            k_budget=4096, kv_mode="bf16", prefill_design="streaming_bounded_staging", prefill_chunk_size=512,
            rerank_mode="none", graph_mode="whole_model_cuda_graph", max_new_tokens=32,
            dense_graph_variant="splitkv_gqa_triton_graph", dense_splitkv_splits=16,
        ) as s_chk:
            st_lg = s_chk.last_prefill_logits[:, -1, :].float()
            hf_diff = float((hf_lg - st_lg).abs().max().item())
            chk_g = s_chk.bench_formal_speed(decode_steps=16, warmup_trials=1, repeat_trials=2)
        print(f"  Native HF vs UniversalStaticCache max_abs_logit_diff = {hf_diff:.6f} | det16={chk_g['exact_reset_token_determinism_all_trials']}", flush=True)

        # Compare PyTorch SDPA enable_gqa=True vs Triton GQA Split-KV P in {8, 16, 32, 64} on calibration-only 32K prompt!
        dense_cands = [
            ("D_sdpa_masked_gqa", "packed_q_masked_graph", 32),
            ("D_triton_gqa_P8",   "splitkv_gqa_triton_graph", 8),
            ("D_triton_gqa_P16",  "splitkv_gqa_triton_graph", 16),
            ("D_triton_gqa_P32",  "splitkv_gqa_triton_graph", 32),
            ("D_triton_gqa_P64",  "splitkv_gqa_triton_graph", 64),
        ]
        sweep_res: dict[str, Any] = {}
        ref_seq = None
        for dname, dv, dp in dense_cands:
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            tel0 = _gpu_telemetry()
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=cal_32k_t,
                k_budget=131072, kv_mode="bf16", prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode="none", graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                dense_graph_variant=dv, dense_splitkv_splits=dp,
            ) as sess:
                spd = sess.bench_formal_speed(decode_steps=128, warmup_trials=2, repeat_trials=3)
                g32 = sess.generate_greedy(max_new_tokens=32, eos_token_ids=stop_ids)
                mem = collect_authoritative_session_memory_mib(
                    static_cache=sess.sc, backend=sess.bk, indexer=None, device=dev,
                    allocator_reserved_delta_mib=round(float(sess.graph_memory_ownership.get("allocator_reserved_delta_bytes", 0)) / (1024**2), 3),
                    cuda_graph_private_pool_mib="NOT_MEASURED",
                )
                tel1 = _gpu_telemetry()
            seq = [int(x) for x in g32["generated_token_ids"]]
            if ref_seq is None:
                ref_seq = seq
            ts = [float(x) for x in spd["tpot_stats"]["trials_ms"]]
            sweep_res[dname] = {
                "variant": dv, "p_splits": dp, "trials_ms": ts,
                "mean_ms": round(statistics.mean(ts), 4), "median_ms": round(statistics.median(ts), 4),
                "std_ms": round(statistics.stdev(ts), 4) if len(ts) > 1 else 0.0,
                "det128": bool(spd["exact_reset_token_determinism_all_trials"]),
                "parity32_vs_sdpa": (seq == ref_seq), "memory": mem, "tel_before": tel0, "tel_after": tel1,
            }
            print(f"  {dname:20s}: mean={sweep_res[dname]['mean_ms']:.4f}ms med={sweep_res[dname]['median_ms']:.4f}ms std={sweep_res[dname]['std_ms']:.4f} | det={sweep_res[dname]['det128']} par32={sweep_res[dname]['parity32_vs_sdpa']} | KV={mem['total_kv_mib']:.1f}MiB Peak={mem['peak_allocated_mib']:.0f}MiB", flush=True)

        best_dname = min((k for k, v in sweep_res.items() if v["det128"]), key=lambda k: sweep_res[k]["median_ms"])
        best_dv, best_dp = sweep_res[best_dname]["variant"], sweep_res[best_dname]["p_splits"]
        print(f"  [P0] Selected STRONGEST VALIDATED DENSE: {best_dname} (variant={best_dv}, P={best_dp})", flush=True)

        # Also measure scaling of Strongest Dense vs HHSA A3 (12L C2K) at 8K and 16K!
        ctx_scaling: dict[str, Any] = {}
        for s_sc in (8192, 16384):
            p_sc = torch.tensor([clean_6_docs[0]["input_ids"][:s_sc]], dtype=torch.long, device=dev)
            ctx_scaling[f"S{s_sc}"] = {}
            for tag_s, is_d in [("A0_strong_dense", True), ("A3_CSA2_12L_C2K", False)]:
                gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
                with UnifiedProductionSession(
                    model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=p_sc,
                    k_budget=(131072 if is_d else 2048), kv_mode=("bf16" if is_d else "kivi_k8v8"),
                    prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                    rerank_mode="none", cand_multiplier=1, graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                    dense_graph_variant=best_dv, dense_splitkv_splits=best_dp, sparse_splitkv_splits=(0 if is_d else 16),
                    follower_to_leader=({} if is_d else f12_unif), cross_layer_sharing_mode=("none" if is_d else m12_unif),
                    requested_scorer=(None if is_d else "stat_block_key_mean"),
                    stat_key_proj_by_layer=(None if is_d else b_p128), stat_query_proj_by_layer=(None if is_d else a_p128),
                    execution_architecture=("B0_hierarchical_r1" if is_d else "B3b_tensorcore_block_id_triton"),
                ) as sess:
                    spd = sess.bench_formal_speed(decode_steps=128, warmup_trials=2, repeat_trials=3)
                    mem = collect_authoritative_session_memory_mib(static_cache=sess.sc, backend=sess.bk, indexer=None, device=dev)
                ts = [float(x) for x in spd["tpot_stats"]["trials_ms"]]
                ctx_scaling[f"S{s_sc}"][tag_s] = {"mean_ms": round(statistics.mean(ts), 4), "median_ms": round(statistics.median(ts), 4), "trials_ms": ts, "kv_mib": mem["total_kv_mib"], "peak_alloc_mib": mem["peak_allocated_mib"]}
            d_m = ctx_scaling[f"S{s_sc}"]["A0_strong_dense"]["median_ms"]
            h_m = ctx_scaling[f"S{s_sc}"]["A3_CSA2_12L_C2K"]["median_ms"]
            print(f"  [P0 Scaling S={s_sc}] Dense={d_m:.4f}ms vs HHSA_12L_C2K={h_m:.4f}ms ({d_m/h_m:.4f}x)", flush=True)

        p0_prev = {
            "hf_vs_static_max_abs_logit_diff": round(hf_diff, 6), "w_sha_before": w_sha_before,
            "best_dense_name": best_dname, "best_dense_variant": best_dv, "best_dense_p_splits": best_dp,
            "dense_sweep_cal_32k": sweep_res, "scaling_8k_16k": ctx_scaling, "auto_dag_meta": dag_meta,
        }
        write_immutable_unit_json(out_dir, exp_id="ak_p0_qwen3_correctness_and_dense_sweep", context_len="8K_16K_32K", arm_id="full", payload=p0_prev)

    best_dv = str(p0_prev["best_dense_variant"])
    best_dp = int(p0_prev["best_dense_p_splits"])

    # =========================================================================
    # P1: CONTROLLED 32K B=1 COUNTERBALANCED ABLATION (`A0..A6`, `gen128/r5/w3`)
    # =========================================================================
    p1_prev = _unit_done(out_dir, "ak_p1_qwen3_32k_controlled_ablation", "S32768", "A0_to_A6")
    if args.only in ("all", "p1") and p1_prev is None:
        print(f"\n=== [AK][P1] CONTROLLED 32K B=1 COUNTERBALANCED ABLATION (Strong Dense = {best_dv} P={best_dp}) ===", flush=True)
        eval_32k_t = torch.tensor([clean_6_docs[0]["input_ids"][:32768]], dtype=torch.long, device=dev)
        # Tuple: (tag, kv_mode, k_bud, c_mult, f2l, smode, priv_r, scorer, aq, bk, arch, dv, dp, sp, do_e2e)
        p1_arms = [
            ("R1_A0_StrongDense_BF16",     "bf16",      131072, 1, {},       "none",                             0.0,  None,                 None,   None,   "B0_hierarchical_r1",            best_dv, best_dp, 0,  True),
            ("R2_A3_CSA2_12L_C2K_INT8",    "kivi_k8v8",   2048, 1, f12_unif, m12_unif,                           0.0,  "stat_block_key_mean", a_p128, b_p128, "B3b_tensorcore_block_id_triton", best_dv, best_dp, 16, True),
            ("R3_A3_CSA2_12L_C2K_INT8",    "kivi_k8v8",   2048, 1, f12_unif, m12_unif,                           0.0,  "stat_block_key_mean", a_p128, b_p128, "B3b_tensorcore_block_id_triton", best_dv, best_dp, 16, False),
            ("R4_A0_StrongDense_BF16",     "bf16",      131072, 1, {},       "none",                             0.0,  None,                 None,   None,   "B0_hierarchical_r1",            best_dv, best_dp, 0,  False),
            ("A1_Dense_Compressed_INT8",   "kivi_k8v8", 131072, 1, {},       "none",                             0.0,  None,                 None,   None,   "B0_hierarchical_r1",            best_dv, best_dp, 0,  False),
            ("A6_Sparse_BF16_12L_C2K",     "bf16",        2048, 1, f12_unif, m12_unif,                           0.0,  "stat_block_key_mean", a_p128, b_p128, "B3b_tensorcore_block_id_triton", best_dv, best_dp, 16, False),
            ("A2_Indep_36L_C2K_INT8",      "kivi_k8v8",   2048, 1, {},       "none",                             0.0,  "stat_block_key_mean", a_p128, b_p128, "B3b_tensorcore_block_id_triton", best_dv, best_dp, 16, False),
            ("A3b_CSA2_12L_C4K_INT8",      "kivi_k8v8",   2048, 2, f12_unif, m12_unif,                           0.0,  "stat_block_key_mean", a_p128, b_p128, "B3b_tensorcore_block_id_triton", best_dv, best_dp, 16, False),
            ("A4_Selective_12L_PCA32_25p", "kivi_k8v8",   2048, 1, f12_unif, "selective_compact_private_repair", 0.25, "stat_block_key_mean", a_sel,  b_sel,  "B3b_tensorcore_block_id_triton", best_dv, best_dp, 16, True),
            ("A5_AutoDAG_12L_C2K_INT8",    "kivi_k8v8",   2048, 1, f12_dag,  m12_dag,                            0.0,  "stat_block_key_mean", a_p128, b_p128, "B3b_tensorcore_block_id_triton", best_dv, best_dp, 16, False),
        ]
        p1_res: dict[str, Any] = {}
        for tag, kvm, kb, cm, f2l, sm, pr, sc_m, aq, bk_p, earch, dv, dp, sp, do_e2e in p1_arms:
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            tel0 = _gpu_telemetry()
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=eval_32k_t,
                k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode="none", cand_multiplier=cm, graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                dense_graph_variant=dv, dense_splitkv_splits=dp, sparse_splitkv_splits=sp,
                follower_to_leader=f2l, cross_layer_sharing_mode=sm, follower_private_ratio=pr,
                requested_scorer=sc_m, stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq,
                execution_architecture=earch,
            ) as sess:
                spd = sess.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
                mem = collect_authoritative_session_memory_mib(
                    static_cache=sess.sc, backend=sess.bk, indexer=None, device=dev,
                    allocator_reserved_delta_mib=round(float(sess.graph_memory_ownership.get("allocator_reserved_delta_bytes", 0)) / (1024**2), 3),
                    cuda_graph_private_pool_mib="NOT_MEASURED",
                )
                tel1 = _gpu_telemetry()
                e2e = sess.measure_continuous_single_request_e2e(decode_steps=128) if do_e2e else {}
            ts = [float(x) for x in spd["tpot_stats"]["trials_ms"]]
            p1_res[tag] = {
                "trials_ms": ts, "mean_ms": round(statistics.mean(ts), 4),
                "median_ms": round(statistics.median(ts), 4),
                "std_ms": round(statistics.stdev(ts), 4) if len(ts) > 1 else 0.0,
                "det128": bool(spd["exact_reset_token_determinism_all_trials"]),
                "ledger": spd.get("capture_kernel_invocation_ledger", {}),
                "memory": mem, "tel_before": tel0, "tel_after": tel1, "continuous_e2e": e2e,
            }
            print(f"  {tag:28s}: mean={p1_res[tag]['mean_ms']:.4f}ms med={p1_res[tag]['median_ms']:.4f}ms std={p1_res[tag]['std_ms']:.4f} | det={p1_res[tag]['det128']} | KV={mem['total_kv_mib']:.1f}MiB Idx={mem['indexer_persistent_state_mib']:.2f}MiB Peak={mem['peak_allocated_mib']:.0f}MiB devNVML={tel1.get('device_nvml_used_mib')}", flush=True)

        d_pool = p1_res["R1_A0_StrongDense_BF16"]["trials_ms"] + p1_res["R4_A0_StrongDense_BF16"]["trials_ms"]
        h_pool = p1_res["R2_A3_CSA2_12L_C2K_INT8"]["trials_ms"] + p1_res["R3_A3_CSA2_12L_C2K_INT8"]["trials_ms"]
        d_m, d_med = statistics.mean(d_pool), statistics.median(d_pool)
        p1_sum = {
            "dense_pooled_mean_ms": round(d_m, 4), "dense_pooled_median_ms": round(d_med, 4),
            "a3_pooled_mean_ms": round(statistics.mean(h_pool), 4), "a3_pooled_median_ms": round(statistics.median(h_pool), 4),
            "speedups_vs_strong_dense_median": {k: round(d_med / v["median_ms"], 4) for k, v in p1_res.items()},
            "speedups_vs_strong_dense_mean": {k: round(d_m / v["mean_ms"], 4) for k, v in p1_res.items()},
        }
        p1_prev = {"summary": p1_sum, "arms": p1_res, "auto_dag_meta": dag_meta}
        write_immutable_unit_json(out_dir, exp_id="ak_p1_qwen3_32k_controlled_ablation", context_len="S32768", arm_id="A0_to_A6", payload=p1_prev)
        print(f"[AK][P1] SPEEDUPS (MEDIAN vs STRONGEST DENSE {d_med:.4f}ms): {p1_sum['speedups_vs_strong_dense_median']}", flush=True)

    # =========================================================================
    # P2: SAME-CONFIG 32K QUALITY (6 CLEAN DOCS: 2 EN + 2 JA + 2 CODE) + PRACTICAL RETRIEVAL
    # =========================================================================
    p2_prev = _unit_done(out_dir, "ak_p2_qwen3_32k_quality_and_retrieval", "S32768", "full")
    if args.only in ("all", "p2") and p2_prev is None:
        print("\n=== [AK][P2] SAME-CONFIG 32K QUALITY (6 CLEAN SINGLE NATURAL DOCS: 2 EN + 2 JA + 2 CODE) ===", flush=True)
        q_arms = [
            ("A0_StrongDense_BF16",        "bf16",      131072, 1, {},       "none",                             0.0,  None,                 None,   None,   "B0_hierarchical_r1"),
            ("A1_Dense_Compressed_INT8",   "kivi_k8v8", 131072, 1, {},       "none",                             0.0,  None,                 None,   None,   "B0_hierarchical_r1"),
            ("A2_Indep_36L_C2K_INT8",      "kivi_k8v8",   2048, 1, {},       "none",                             0.0,  "stat_block_key_mean", a_p128, b_p128, "B3b_tensorcore_block_id_triton"),
            ("A3_CSA2_12L_C2K_INT8",       "kivi_k8v8",   2048, 1, f12_unif, m12_unif,                           0.0,  "stat_block_key_mean", a_p128, b_p128, "B3b_tensorcore_block_id_triton"),
            ("A4_Selective_12L_PCA32_25p", "kivi_k8v8",   2048, 1, f12_unif, "selective_compact_private_repair", 0.25, "stat_block_key_mean", a_sel,  b_sel,  "B3b_tensorcore_block_id_triton"),
            ("A5_AutoDAG_12L_C2K_INT8",    "kivi_k8v8",   2048, 1, f12_dag,  m12_dag,                            0.0,  "stat_block_key_mean", a_p128, b_p128, "B3b_tensorcore_block_id_triton"),
        ]
        dn_map: dict[str, float] = {}
        nll_res: dict[str, Any] = {}
        for aname, kvm, kb, cm, f2l, sm, pr, sc_m, aq, bk_p, earch in q_arms:
            rows = []
            for d_rec in clean_6_docs:
                ids = d_rec["input_ids"]
                gc.collect(); torch.cuda.empty_cache()
                with UnifiedProductionSession(
                    model=model, adapter=adapter, profile=prof, indexer=None,
                    prompt_ids=torch.tensor([ids[:32768]], dtype=torch.long, device=dev),
                    k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                    rerank_mode="none", cand_multiplier=cm, graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                    dense_graph_variant=best_dv, dense_splitkv_splits=best_dp, sparse_splitkv_splits=(0 if sc_m is None else 16),
                    follower_to_leader=f2l, cross_layer_sharing_mode=sm, follower_private_ratio=pr,
                    requested_scorer=sc_m, stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq,
                    execution_architecture=earch,
                ) as sess:
                    ev = sess.eval_teacher_forced(torch.tensor([ids[32768:32896]], dtype=torch.long, device=dev))
                nll = float(ev["nll"])
                if aname == "A0_StrongDense_BF16":
                    dn_map[d_rec["doc_id"]] = nll
                rows.append({"doc_id": d_rec["doc_id"], "language": d_rec["language"], "nll": round(nll, 6), "delta_nll": round(nll - dn_map[d_rec["doc_id"]], 6)})
            ds = [r["delta_nll"] for r in rows]
            by_lang = {lg: round(statistics.mean([r["delta_nll"] for r in rows if r["language"] == lg]), 6) for lg in ("en", "ja", "code")}
            ci = _paired_bootstrap_ci(ds)
            nll_res[aname] = {"ci": ci, "by_lang": by_lang, "per_doc": rows}
            print(f"  [32K NLL] {aname:28s} | mean={ci['mean']:+.5f} CI=[{ci['ci95_lo']:+.5f}, {ci['ci95_hi']:+.5f}] worst={ci['worst']:+.5f} | {by_lang}", flush=True)

        # Practical 32K Retrieval Suite (6 F1..F5 tasks + 2 unseen near-identical counterfactuals = 8 tasks!)
        print("\n=== [AK][P2] PRACTICAL 32K RETRIEVAL SUITE (8 TASKS: F1..F5 + NEAR-IDENTICAL COUNTERFACTUALS) ===", flush=True)
        fillers = [tok.decode(r["input_ids"][:18000], skip_special_tokens=True) for r in clean_6_docs[:3]]
        tasks_f = build_practical_long_context_suite(tokenizer=tok, filler_texts=fillers, target_lengths=(32768,), base_seed=202605)
        tasks_ni = build_exact_length_long_context_retrieval_suite(tokenizer=tok, filler_texts=fillers, target_lengths=(32768,), seed=202609, use_task_local_seed=True)
        ni_pick = [t for t in tasks_ni if t["category"] == "near_identical_distractor"][:2]
        all_ret_tasks = tasks_f + ni_pick

        ret_res: dict[str, Any] = {}
        for aname, kvm, kb, cm, f2l, sm, pr, sc_m, aq, bk_p, earch in [q_arms[0], q_arms[2], q_arms[3], q_arms[4], q_arms[5]]:
            trows = []
            for t in all_ret_tasks:
                max_new = 256 if t["category"] == "two_hop_reasoning" else 48
                gc.collect(); torch.cuda.empty_cache()
                p_t = torch.tensor([t["input_ids"]], dtype=torch.long, device=dev)
                with UnifiedProductionSession(
                    model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=p_t,
                    k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                    rerank_mode="none", cand_multiplier=cm, graph_mode="whole_model_cuda_graph", max_new_tokens=max_new + 32,
                    dense_graph_variant=best_dv, dense_splitkv_splits=best_dp, sparse_splitkv_splits=(0 if sc_m is None else 16),
                    follower_to_leader=f2l, cross_layer_sharing_mode=sm, follower_private_ratio=pr,
                    requested_scorer=sc_m, stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq,
                    execution_architecture=earch,
                ) as sess:
                    g = sess.generate_greedy(max_new_tokens=max_new, eos_token_ids=stop_ids)
                txt = tok.decode([int(x) for x in g["generated_token_ids"]], skip_special_tokens=True)
                sc = score_strict_retrieval_response(expected=t["expected_answer"], generated_text=txt, category=t["category"], distractor_values=t["distractor_values"])
                trows.append({"task_id": t["task_id"], "category": t["category"], "actual_seq_len": t["actual_seq_len"], "expected": t["expected_answer"], "raw": txt[:160], **sc})
            agg = {
                "n_tasks": len(trows),
                "strict_em": sum(int(r["strict_full_response_em"]) for r in trows),
                "canon_em": sum(int(r["canonical_final_answer_em"]) for r in trows),
                "id_rec": sum(int(r["identifier_recovery"]) for r in trows),
                "distractors": sum(int(r["distractor_capture"]) for r in trows),
            }
            ret_res[aname] = {"summary": agg, "tasks": trows}
            print(f"  [32K RET] {aname:28s} | strictEM={agg['strict_em']}/{agg['n_tasks']} canonEM={agg['canon_em']}/{agg['n_tasks']} idRec={agg['id_rec']}/{agg['n_tasks']} dist={agg['distractors']}", flush=True)

        p2_prev = {"quality_6docs_32k": nll_res, "retrieval_8tasks_32k": ret_res}
        write_immutable_unit_json(out_dir, exp_id="ak_p2_qwen3_32k_quality_and_retrieval", context_len="S32768", arm_id="full", payload=p2_prev)

    # =========================================================================
    # P3: GENUINE WHOLE-MODEL BATCHED QWEN3-8B (`B=1, 2, 4` AT `16K` & `32K`)
    # =========================================================================
    p3_prev = _unit_done(out_dir, "ak_p3_qwen3_batched_b1_b2_b4", "16K_32K", "dense_vs_hhsa")
    if args.only in ("all", "p3") and p3_prev is None:
        print("\n=== [AK][P3] TRACK G: GENUINE BATCHED QWEN3-8B (B=1, 2, 4 @ 16K & 32K, SHARED WORKSPACE!) ===", flush=True)
        b_rows = []
        for base_len in (16384, 32768):
            for B in (1, 2, 4):
                offs = [0, -17, -53, -9][:B]
                # Balanced EN, JA, Code distinct prompts!
                pick_idx = [0, 2, 4, 1][:B]
                b_prompts = [clean_6_docs[idx]["input_ids"][: base_len + offs[i]] for i, idx in enumerate(pick_idx)]
                b_langs = [clean_6_docs[idx]["language"] for idx in pick_idx]
                for mode in ("dense_bf16", "hhsa_int8"):
                    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
                    tel0 = _gpu_telemetry()
                    try:
                        with BatchedWholeModelHHSASession(
                            model=model, adapter=adapter, profile=prof, prompts_ids=b_prompts,
                            mode=mode, k_budget=2048, candidate_multiplier=1.0, direct_candidate_attn=True,
                            follower_to_leader=(f12_unif if mode == "hhsa_int8" else None),
                            a_query_proj=(a_p128 if mode == "hhsa_int8" else None),
                            b_key_proj=(b_p128 if mode == "hhsa_int8" else None),
                            max_new_tokens=160, use_cuda_graph=True,
                        ) as bsess:
                            bspd = bsess.bench_batched_decode(decode_steps=128, warmup_trials=3, repeat_trials=5)
                            pmem = bsess.bk.physical_kv_and_indexer_mib()
                            peak_a = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2)
                            peak_r = round(torch.cuda.max_memory_reserved(dev) / (1024**2), 2)
                            tel1 = _gpu_telemetry()
                        ts_b = [float(x) for x in bspd["trials_ms"]]
                        row = {
                            "base_len": base_len, "B": B, "mode": mode, "languages": b_langs, "status": "OK",
                            "graph_captured": bool(bspd["graph_captured"]), "det128": bool(bspd["deterministic_all_trials"]),
                            "step_latency_mean_ms": round(statistics.mean(ts_b), 4),
                            "step_latency_median_ms": round(statistics.median(ts_b), 4),
                            "aggregate_tok_per_s": float(bspd["aggregate_decode_tok_per_s"]),
                            "per_request_tok_per_s": round(float(bspd["aggregate_decode_tok_per_s"]) / B, 2),
                            "trials_ms": ts_b, "prefill_total_ms": bspd["prefill_total_ms"],
                            "physical_mem": pmem, "peak_allocated_mib": peak_a, "peak_reserved_mib": peak_r,
                            "tel_before": tel0, "tel_after": tel1,
                        }
                        print(f"  [BATCH S={base_len:5d} B={B} {mode:10s}] lat={row['step_latency_median_ms']:.3f}ms agg={row['aggregate_tok_per_s']:.1f}tok/s req={row['per_request_tok_per_s']:.1f}tok/s | KV={pmem['total_kv_mib']:.1f}MiB ({pmem['kv_mib_per_request']:.1f}/req) Peak={peak_a:.0f}MiB graph={row['graph_captured']} det={row['det128']}", flush=True)
                    except Exception as exc:
                        row = {"base_len": base_len, "B": B, "mode": mode, "languages": b_langs, "status": f"ERROR: {type(exc).__name__}: {exc}"}
                        print(f"  [BATCH S={base_len:5d} B={B} {mode:10s}] FAILED: {row['status']}", flush=True)
                    b_rows.append(row)
        write_immutable_unit_json(out_dir, exp_id="ak_p3_qwen3_batched_b1_b2_b4", context_len="16K_32K", arm_id="dense_vs_hhsa", payload={"results": b_rows})

    w_sha_after = hashlib.sha256(model.model.layers[0].self_attn.q_proj.weight.detach().float().cpu().numpy().tobytes()[:65536]).hexdigest()[:16]
    assert w_sha_before == w_sha_after, "FROZEN WEIGHT INTEGRITY VIOLATED!"
    print(f"\n[AK] ALL REQUEST AK H100 PRIORITIES COMPLETE in {round(time.perf_counter()-t_start, 1)}s | w_sha_intact={w_sha_before==w_sha_after}", flush=True)


if __name__ == "__main__":
    main()
