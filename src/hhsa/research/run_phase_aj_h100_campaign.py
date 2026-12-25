"""Request AJ — Single-H100 Empirical Validation Campaign (Gemma 4 12B Unified).

Strictly follows Request AJ §10 priority order inside the `$2.40` active target (`$3.00` hard cap):
  - P1 (Track A): Strong Dense Split-KV Sweep (`P in {32, 64, 128, 256, 512}`) on cal-only 128K prompt +
                  Parity Verification + Counterbalanced `128K` Speed (`Dense(P*) -> B3b_C4K -> B3b_C4K -> Dense(P*)`
                  + `B3b_K2K` + `B3b_C4K_8L`), Continuous Single-Request E2E, GPU SM Clock/Temp,
                  Ratio of Means & Medians, and Full Physical Memory (incl. process vs device NVML).
  - P2 (Track B.1): Same-Configuration `128K` Natural-Document Quality (`6` strictly clean single natural `dev` docs:
                  `3 EN + 3 JA`, zero train/cal overlap, fail-closed `S == 131072` tensor assertions, `128` eval tokens)
                  for `A0` Strongest Dense(`P*`), `A1` Frozen Primary `B3b_C4K_4L`, and `A2` `B3b_C4K_8L` diagnostic.
  - P3 (Track B.2 + F): Exact-Length `128K` Practical Long-Context Retrieval Suite (`F1..F5`, `6` tasks,
                  task-local seeds, exact offset-mapped evidence & distractor spans) under `A0` & `A1`.
  - P4 (Track D): Controlled Equal-Budget Single-Edge (`D3..D6`) & Single-Block (`D7..D10`) Causal Interventions on
                  exact `VAL_43272` under BOTH `B0_hierarchical_r1` AND `B3b_tensorcore_block_id_triton`,
                  capturing ACTUAL EXECUTED block IDs (`last_executed_top_cb_by_layer`) + counterfactual check!

Every unit writes atomically via `write_immutable_unit_json` with skip-if-exists resumption.
"""

from __future__ import annotations

import argparse
import gc
import gzip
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

from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.artifact_store import write_immutable_unit_json
from hhsa.core.memory_accounting import collect_authoritative_session_memory_mib
from hhsa.core.unified_production_runner import UnifiedProductionSession
from hhsa.core.universal_pipeline import select_universal_adapter
from hhsa.eval.practical_long_context_suite import build_practical_long_context_suite
from hhsa.eval.strict_retrieval_eval import (
    build_exact_length_long_context_retrieval_suite,
    collect_model_stop_token_ids,
    find_exact_evidence_span_via_offsets,
    score_strict_retrieval_response,
)
from hhsa.research.run_phase_aa_h100_campaign import GEMMA4_REPO, GEMMA4_REV
from hhsa.research.run_phase_af_h100_campaign import _build_csa2_topology, _paired_bootstrap_ci
from hhsa.research.run_phase_ag_h100_campaign import _capture_qk_for_doc, _load_independent_cal_docs
from hhsa.research.run_phase_ah_h100_campaign import _fit_matched_proj

CLEAN_128K_DOC_SPECS: list[tuple[str, str, str, str]] = [
    ("data/dev_long_v4/dev_long_v4.jsonl.gz", "v4_dcffd594cbe45d894902fbee", "en", "law"),
    ("data/dev_long_v4/dev_long_v4.jsonl.gz", "v4_2f49fe23cbfc434dff7f08c3", "en", "law"),
    ("data/dev_long_v4_1/dev_long_v4_1.jsonl.gz", "v41_6b74a36cf4b629ac137c8832", "en", "literature"),
    ("data/dev_long_v4/dev_long_v4.jsonl.gz", "v4_2592ebd3c771f16678718b16", "ja", "law"),
    ("data/dev_long_v2/dev_long_50.jsonl.gz", "aozora_004376", "ja", "ja_literature"),
    ("data/dev_long_v2/dev_long_50.jsonl.gz", "finepdfs_ja_1587cb4ac9c9", "ja", "ja_technical_pdf"),
]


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


def _load_clean_128k_docs(tok: Any, *, s_ctx: int = 131072, n_eval: int = 128) -> list[dict[str, Any]]:
    docs = []
    for path_s, want_id, lang, dom in CLEAN_128K_DOC_SPECS:
        found = None
        with gzip.open(path_s, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if str(r.get("doc_id", r.get("id", ""))) == want_id:
                    found = r
                    break
        assert found is not None, f"Missing clean 128K doc {want_id} in {path_s}"
        ids = tok(str(found["text"]), add_special_tokens=False).input_ids
        assert len(ids) >= s_ctx + n_eval + 1, f"Doc {want_id} too short: {len(ids)}"
        assert ids[:1024] != ids[s_ctx // 2 : s_ctx // 2 + 1024], f"Repetition detected in {want_id}"
        p_ids, t_ids = ids[:s_ctx], ids[s_ctx : s_ctx + n_eval]
        assert len(p_ids) == s_ctx and len(t_ids) == n_eval
        docs.append({
            "doc_id": want_id, "group_id": str(found.get("group_id", want_id)),
            "language": lang, "domain": dom, "source_path": path_s,
            "total_doc_tokens": len(ids), "prompt_len": len(p_ids), "eval_len": len(t_ids),
            "prompt_sha256": hashlib.sha256(json.dumps(p_ids).encode()).hexdigest()[:16],
            "tokenizer_revision": GEMMA4_REV, "prompt_ids": p_ids, "target_ids": t_ids,
        })
    return docs


def _verify_live_session_context(sess: UnifiedProductionSession, expected_s: int, first_global_layer: int) -> dict[str, Any]:
    """Fail-closed P0-2.2 tensor-level verification of actual executed context length & cache position."""
    pos_val = int(sess.bk.graph_device_pos.item()) if (sess.bk is not None and sess.bk.graph_device_pos is not None) else int(sess.p_len)
    kv_len = int(sess.sc.get_seq_length(first_global_layer))
    assert int(sess.p_len) == expected_s, f"FAIL-CLOSED p_len mismatch: got {sess.p_len}, expected {expected_s}"
    assert kv_len == expected_s, f"FAIL-CLOSED KV cache seq_len mismatch: got {kv_len}, expected {expected_s}"
    assert pos_val == expected_s, f"FAIL-CLOSED graph_device_pos mismatch: got {pos_val}, expected {expected_s}"
    return {"verified_p_len": int(sess.p_len), "verified_cache_pos": pos_val, "verified_kv_seq_len": kv_len, "verified_expected_s": expected_s}


def _build_custom_topology(fl: list[int], leaders: tuple[int, ...]) -> tuple[dict[int, int], str]:
    """Causal CSA2 mapping: each non-leader global layer follows the nearest earlier leader."""
    l_set = set(leaders)
    f2l: dict[int, int] = {}
    cur = None
    for l in fl:
        if l in l_set:
            cur = l
        else:
            assert cur is not None, f"Layer {l} has no earlier leader in {leaders}"
            f2l[l] = cur
    return f2l, ("shared_candidates_local_r1" if f2l else "none")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--only", type=str, default="all", help="all|p1|p2|p3|p4")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(GEMMA4_REPO, revision=GEMMA4_REV)
    model = AutoModelForCausalLM.from_pretrained(GEMMA4_REPO, revision=GEMMA4_REV, dtype=torch.bfloat16, device_map={"": dev}).eval()
    prof = discover_architecture(model)
    adapter = select_universal_adapter(prof)
    fl = list(prof.full_attention_layers)
    stop_ids = collect_model_stop_token_ids(tok, model=model)

    # Fit exact frozen Centered P2 PCA-128 on balanced `cal8` docs (~3s!)
    cal_docs = _load_independent_cal_docs(tok, max_per_lang=3, seq_len=4096)[:8]
    cal_qk = [_capture_qk_for_doc(model=model, adapter=adapter, profile=prof, input_ids=torch.tensor([cd["input_ids"]], dtype=torch.long, device=dev), block_size=4) for cd in cal_docs]
    a_p2c, b_p2c, sha_p2c, _ = _fit_matched_proj(cal_qk, fl, method="P2_key_pca", rank=128, centered=True, dev=dev)
    f4, m4 = _build_csa2_topology(fl, 4)
    print(f"[AJ] Loaded Gemma 4 12B | fl={fl} | Centered P2 PCA-128 cal8 sha={sha_p2c}", flush=True)

    clean_docs = _load_clean_128k_docs(tok, s_ctx=131072, n_eval=128)
    # Calibration-only 128K timing prompt for Track A Dense partition sweep (strictly disjoint from eval docs!)
    cal_128k_ids: list[int] = []
    while len(cal_128k_ids) < 131072:
        for cd in cal_docs:
            cal_128k_ids.extend(cd["input_ids"])
            if len(cal_128k_ids) >= 131072:
                break
    cal_128k_ids = cal_128k_ids[:131072]

    # =========================================================================
    # P1 (TRACK A): STRONG DENSE SPLIT-KV SWEEP (`P in {32,64,128,256,512}`) +
    #               COUNTERBALANCED `128K` TIMING, E2E & FULL PHYSICAL MEMORY
    # =========================================================================
    p1_prev = _unit_done(out_dir, "aj_p1_strong_dense_128k", "S131072", "full")
    if args.only in ("all", "p1") and p1_prev is None:
        print("\n=== [AJ][P1] TRACK A: STRONG DENSE SPLIT-KV SWEEP (P=32..512) AT 128K ===", flush=True)
        cal_t = torch.tensor([cal_128k_ids], dtype=torch.long, device=dev)
        sweep: dict[str, Any] = {}
        ref_seq: list[int] | None = None
        for p_val in (32, 64, 128, 256, 512):
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            tel0 = _gpu_telemetry()
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=cal_t,
                k_budget=262144, kv_mode="bf16", prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode="none", cand_multiplier=2, graph_mode="whole_model_cuda_graph", max_new_tokens=160,
                dense_graph_variant="splitkv_effattn_graph", dense_splitkv_splits=p_val, sparse_splitkv_splits=0,
            ) as sess:
                ver = _verify_live_session_context(sess, 131072, fl[0])
                spd = sess.bench_formal_speed(decode_steps=128, warmup_trials=2, repeat_trials=3)
                g_par = sess.generate_greedy(max_new_tokens=32, eos_token_ids=stop_ids)
                mem = collect_authoritative_session_memory_mib(
                    static_cache=sess.sc, backend=sess.bk, indexer=None, device=dev,
                    allocator_reserved_delta_mib=round(float(sess.graph_memory_ownership.get("allocator_reserved_delta_bytes", 0)) / (1024**2), 3),
                    cuda_graph_private_pool_mib="NOT_MEASURED",
                )
                tel1 = _gpu_telemetry()
            seq32 = [int(x) for x in g_par["generated_token_ids"]]
            if p_val == 128 or ref_seq is None:
                ref_seq = seq32
            trials = [float(x) for x in spd["tpot_stats"]["trials_ms"]]
            sweep[f"P{p_val}"] = {
                "p_splits": p_val, "trials_ms": trials,
                "mean_ms": round(statistics.mean(trials), 4), "median_ms": round(statistics.median(trials), 4),
                "std_ms": round(statistics.stdev(trials), 4) if len(trials) > 1 else 0.0,
                "det128": bool(spd["exact_reset_token_determinism_all_trials"]),
                "parity32_vs_P128": (seq32 == ref_seq), "first_16_toks": seq32[:16],
                "telemetry_before": tel0, "telemetry_after": tel1, "memory": mem, **ver,
            }
            print(f"  Dense P={p_val:3d}: mean={sweep[f'P{p_val}']['mean_ms']:.4f}ms | med={sweep[f'P{p_val}']['median_ms']:.4f}ms | std={sweep[f'P{p_val}']['std_ms']:.4f} | det={sweep[f'P{p_val}']['det128']} | par32={sweep[f'P{p_val}']['parity32_vs_P128']} | clk={tel1.get('sm_clock_mhz')}MHz T={tel1.get('temp_c')}C", flush=True)

        valid_ps = [(v["p_splits"], v["median_ms"]) for v in sweep.values() if v["det128"]]
        best_p = min(valid_ps, key=lambda x: x[1])[0]
        print(f"=== [AJ][P1] Selected Strongest Dense P* = {best_p}. Running COUNTERBALANCED 128K Rounds ===", flush=True)

        eval_p = torch.tensor([clean_docs[0]["prompt_ids"]], dtype=torch.long, device=dev)
        cb_specs = [
            ("R1_Dense_Pstar", "bf16",            262144, 2, {}, "none", None,                 None,  None,  "B0_hierarchical_r1",            "splitkv_effattn_graph", best_p, 0,  True),
            ("R2_B3b_C4K_4L",  "shared_proj_int8", 2048,  2, f4, m4,     "stat_block_key_mean", a_p2c, b_p2c, "B3b_tensorcore_block_id_triton", "packed_q_masked",       best_p, 32, True),
            ("R3_B3b_C4K_4L",  "shared_proj_int8", 2048,  2, f4, m4,     "stat_block_key_mean", a_p2c, b_p2c, "B3b_tensorcore_block_id_triton", "packed_q_masked",       best_p, 32, False),
            ("R4_Dense_Pstar", "bf16",            262144, 2, {}, "none", None,                 None,  None,  "B0_hierarchical_r1",            "splitkv_effattn_graph", best_p, 0,  False),
            ("R5_B3b_K2K_4L",  "shared_proj_int8", 2048,  1, f4, m4,     "stat_block_key_mean", a_p2c, b_p2c, "B3b_tensorcore_block_id_triton", "packed_q_masked",       best_p, 32, False),
            ("R6_B3b_C4K_8L",  "shared_proj_int8", 2048,  2, {}, "none", "stat_block_key_mean", a_p2c, b_p2c, "B3b_tensorcore_block_id_triton", "packed_q_masked",       best_p, 32, False),
        ]
        cb_res: dict[str, Any] = {}
        for tag, kvm, kb, cm, f2l, sm, sc_m, aq, bk_p, earch, dv, dp, sp, do_e2e in cb_specs:
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            tel0 = _gpu_telemetry()
            with UnifiedProductionSession(
                model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=eval_p,
                k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                rerank_mode=("R1_compressed_kv_qk" if kb < 100000 else "none"), cand_multiplier=cm,
                graph_mode="whole_model_cuda_graph", max_new_tokens=160, dense_graph_variant=dv,
                dense_splitkv_splits=dp, sparse_splitkv_splits=sp,
                follower_to_leader=f2l, cross_layer_sharing_mode=sm,
                requested_scorer=sc_m, stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq,
                execution_architecture=earch,
            ) as sess:
                ver = _verify_live_session_context(sess, 131072, fl[0])
                spd = sess.bench_formal_speed(decode_steps=128, warmup_trials=3, repeat_trials=5)
                mem = collect_authoritative_session_memory_mib(
                    static_cache=sess.sc, backend=sess.bk, indexer=None, device=dev,
                    allocator_reserved_delta_mib=round(float(sess.graph_memory_ownership.get("allocator_reserved_delta_bytes", 0)) / (1024**2), 3),
                    cuda_graph_private_pool_mib="NOT_MEASURED",
                )
                tel1 = _gpu_telemetry()
                e2e = sess.measure_continuous_single_request_e2e(decode_steps=128) if do_e2e else {}
            trials = [float(x) for x in spd["tpot_stats"]["trials_ms"]]
            cb_res[tag] = {
                "trials_ms": trials, "mean_ms": round(statistics.mean(trials), 4),
                "median_ms": round(statistics.median(trials), 4),
                "std_ms": round(statistics.stdev(trials), 4) if len(trials) > 1 else 0.0,
                "det128": bool(spd["exact_reset_token_determinism_all_trials"]),
                "telemetry_before": tel0, "telemetry_after": tel1, "memory": mem, "continuous_e2e": e2e, **ver,
            }
            print(f"  {tag:16s}: mean={cb_res[tag]['mean_ms']:.4f}ms | med={cb_res[tag]['median_ms']:.4f}ms | std={cb_res[tag]['std_ms']:.4f} | det={cb_res[tag]['det128']} | KV={mem['total_kv_mib']:.1f}MiB | Peak={mem['peak_allocated_mib']:.0f}MiB | procNVML={tel1.get('process_nvml_used_mib')} | devNVML={tel1.get('device_nvml_used_mib')}", flush=True)

        d_all = cb_res["R1_Dense_Pstar"]["trials_ms"] + cb_res["R4_Dense_Pstar"]["trials_ms"]
        h_all = cb_res["R2_B3b_C4K_4L"]["trials_ms"] + cb_res["R3_B3b_C4K_4L"]["trials_ms"]
        cb_summary = {
            "best_dense_p_splits": best_p,
            "dense_pooled_10_trials": d_all,
            "b3b_c4k_pooled_10_trials": h_all,
            "dense_pooled_mean_ms": round(statistics.mean(d_all), 4),
            "dense_pooled_median_ms": round(statistics.median(d_all), 4),
            "b3b_c4k_pooled_mean_ms": round(statistics.mean(h_all), 4),
            "b3b_c4k_pooled_median_ms": round(statistics.median(h_all), 4),
            "c4k_speedup_ratio_of_means": round(statistics.mean(d_all) / statistics.mean(h_all), 4),
            "c4k_speedup_ratio_of_medians": round(statistics.median(d_all) / statistics.median(h_all), 4),
            "k2k_speedup_ratio_of_means": round(statistics.mean(d_all) / cb_res["R5_B3b_K2K_4L"]["mean_ms"], 4),
            "k2k_speedup_ratio_of_medians": round(statistics.median(d_all) / cb_res["R5_B3b_K2K_4L"]["median_ms"], 4),
            "indep_8l_speedup_ratio_of_means": round(statistics.mean(d_all) / cb_res["R6_B3b_C4K_8L"]["mean_ms"], 4),
            "indep_8l_speedup_ratio_of_medians": round(statistics.median(d_all) / cb_res["R6_B3b_C4K_8L"]["median_ms"], 4),
        }
        p1_prev = {"pca_cal8_sha256": sha_p2c, "dense_sweep_cal_128k": sweep, "counterbalanced_128k": cb_res, "counterbalanced_summary": cb_summary}
        write_immutable_unit_json(out_dir, exp_id="aj_p1_strong_dense_128k", context_len="S131072", arm_id="full", payload=p1_prev)
        print(f"[AJ][P1] SUMMARY: {cb_summary}", flush=True)

    best_p = int(p1_prev["counterbalanced_summary"]["best_dense_p_splits"]) if p1_prev is not None else 128

    # =========================================================================
    # P2 (TRACK B.1): SAME-CONFIGURATION 128K QUALITY ON 6 CLEAN SINGLE NATURAL DOCS
    # =========================================================================
    p2_prev = _unit_done(out_dir, "aj_p2_128k_quality_6docs", "S131072", "same_config")
    if args.only in ("all", "p2") and p2_prev is None:
        print(f"\n=== [AJ][P2] TRACK B.1: 128K SAME-CONFIG QUALITY (6 CLEAN SINGLE NATURAL DOCS, P*={best_p}) ===", flush=True)
        q_arms = [
            ("A0_strong_dense_bf16",  "bf16",            262144, 2, {}, "none", None,                 None,  None,  "B0_hierarchical_r1",            "splitkv_effattn_graph", best_p, 0,  [0,1,2,3,4,5]),
            ("A1_B3b_C4K_4L_primary", "shared_proj_int8", 2048,  2, f4, m4,     "stat_block_key_mean", a_p2c, b_p2c, "B3b_tensorcore_block_id_triton", "packed_q_masked",       best_p, 32, [0,1,2,3,4,5]),
            ("A2_B3b_C4K_8L_indep",   "shared_proj_int8", 2048,  2, {}, "none", "stat_block_key_mean", a_p2c, b_p2c, "B3b_tensorcore_block_id_triton", "packed_q_masked",       best_p, 32, [0,2,3,4]),
        ]
        per_arm: dict[str, list[dict[str, Any]]] = {}
        dense_map: dict[str, float] = {}
        for aname, kvm, kb, cm, f2l, sm, sc_m, aq, bk_p, earch, dv, dp, sp, doc_idxs in q_arms:
            rows = []
            for di in doc_idxs:
                d = clean_docs[di]
                # Per-doc atomic cache so even mid-P2 interruption loses ZERO 128K prefills!
                cached_doc = _unit_done(out_dir, "aj_p2_doc", f"S131072_{d['doc_id'][:14]}", aname)
                if cached_doc is not None:
                    rec = cached_doc
                else:
                    gc.collect(); torch.cuda.empty_cache()
                    t0 = time.perf_counter()
                    p_t = torch.tensor([d["prompt_ids"]], dtype=torch.long, device=dev)
                    t_t = torch.tensor([d["target_ids"]], dtype=torch.long, device=dev)
                    with UnifiedProductionSession(
                        model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=p_t,
                        k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                        rerank_mode=("R1_compressed_kv_qk" if kb < 100000 else "none"), cand_multiplier=cm,
                        graph_mode="whole_model_cuda_graph", max_new_tokens=160, dense_graph_variant=dv,
                        dense_splitkv_splits=dp, sparse_splitkv_splits=sp,
                        follower_to_leader=f2l, cross_layer_sharing_mode=sm,
                        requested_scorer=sc_m, stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq,
                        execution_architecture=earch,
                    ) as sess:
                        ver = _verify_live_session_context(sess, 131072, fl[0])
                        ev = sess.eval_teacher_forced(t_t)
                    rec = {
                        **{k: d[k] for k in ("doc_id", "group_id", "language", "domain", "total_doc_tokens", "prompt_len", "eval_len", "prompt_sha256", "tokenizer_revision")},
                        "nll": round(float(ev["nll"]), 6), "elapsed_s": round(time.perf_counter() - t0, 2), **ver,
                    }
                    write_immutable_unit_json(out_dir, exp_id="aj_p2_doc", context_len=f"S131072_{d['doc_id'][:14]}", arm_id=aname, payload=rec)
                if aname == "A0_strong_dense_bf16":
                    dense_map[rec["doc_id"]] = rec["nll"]
                rec["delta_nll"] = round(rec["nll"] - dense_map[rec["doc_id"]], 6)
                rows.append(rec)
                print(f"  {aname:22s} | {rec['doc_id'][:18]:18s} ({rec['language']}/{rec['domain']:16s}) | NLL={rec['nll']:.5f} dNLL={rec['delta_nll']:+.5f} | pos={rec['verified_cache_pos']} | {rec['elapsed_s']}s", flush=True)
            per_arm[aname] = rows

        d_a1 = [r["delta_nll"] for r in per_arm["A1_B3b_C4K_4L_primary"]]
        d_a1_en = [r["delta_nll"] for r in per_arm["A1_B3b_C4K_4L_primary"] if r["language"] == "en"]
        d_a1_ja = [r["delta_nll"] for r in per_arm["A1_B3b_C4K_4L_primary"] if r["language"] == "ja"]
        d_a2 = [r["delta_nll"] for r in per_arm["A2_B3b_C4K_8L_indep"]]
        lodo_a1 = {per_arm["A1_B3b_C4K_4L_primary"][i]["doc_id"]: round(sum(d_a1[j] for j in range(len(d_a1)) if j != i) / (len(d_a1) - 1), 6) for i in range(len(d_a1))}
        q_summary = {
            "A1_all6_ci": _paired_bootstrap_ci(d_a1),
            "A1_EN3_mean": round(statistics.mean(d_a1_en), 6),
            "A1_JA3_mean": round(statistics.mean(d_a1_ja), 6),
            "A1_median": round(statistics.median(d_a1), 6),
            "A1_lodo_means": lodo_a1,
            "A2_8L_indep_4docs_ci": _paired_bootstrap_ci(d_a2),
            "code_128k_eligible_single_natural_docs": 0,
        }
        write_immutable_unit_json(out_dir, exp_id="aj_p2_128k_quality_6docs", context_len="S131072", arm_id="same_config", payload={
            "pca_cal8_sha256": sha_p2c, "best_dense_p_splits": best_p, "per_arm_docs": per_arm, "summary": q_summary,
        })
        print(f"[AJ][P2] SUMMARY: A1 6-doc = {q_summary['A1_all6_ci']} | EN3={q_summary['A1_EN3_mean']:+.5f} JA3={q_summary['A1_JA3_mean']:+.5f} | A2 8L 4-doc = {q_summary['A2_8L_indep_4docs_ci']}", flush=True)

    # =========================================================================
    # P4 (TRACK D) FIRST WHEN RESUMING: CONTROLLED EQUAL-BUDGET CAUSAL INTERVENTIONS
    # =========================================================================
    p4_prev = _unit_done(out_dir, "aj_p4_track_d_causal_interventions", "S32768", "b0_and_b3b")
    if args.only in ("all", "p4", "p4p3") and p4_prev is None:
        print("\n=== [AJ][P4] TRACK D: EQUAL-BUDGET SINGLE-EDGE & SINGLE-BLOCK CAUSALITY (B0 & B3b) ===", flush=True)
        from hhsa.data.eval_provenance_guard import collect_forbidden_train_families, select_clean_single_natural_eval_docs
        train_paths = [
            Path("data/train_corpus_v4/train_fit.jsonl.gz"), Path("data/train_corpus_v4_1/train_fit.jsonl.gz"),
            Path("data/calibration_corpus_v4/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4/cal_val.jsonl.gz"),
            Path("data/calibration_corpus_v4_1/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4_1/cal_val.jsonl.gz"),
        ]
        dev_paths = [Path("data/dev_long_v4/dev_long_v4.jsonl.gz"), Path("data/dev_long_v4_1/dev_long_v4_1.jsonl.gz")]
        c6 = select_clean_single_natural_eval_docs(
            dev_paths=dev_paths, forbidden_families=collect_forbidden_train_families(train_paths),
            tokenize_fn=lambda s: tok(s, add_special_tokens=False).input_ids,
            per_language_counts={"en": 2, "ja": 2, "code": 2}, context_len=32768, target_len=128,
        )
        af_fillers = [tok.decode(r["input_ids"][:18000], skip_special_tokens=True) for r in c6[:2]]
        af_suite = build_exact_length_long_context_retrieval_suite(tokenizer=tok, filler_texts=af_fillers, target_lengths=(4096, 16384, 32768), seed=2026, use_task_local_seed=False)
        fail_task = [t for t in af_suite if t["task_id"] == "S32768_near_id_late"][0]
        cf_suite = build_exact_length_long_context_retrieval_suite(tokenizer=tok, filler_texts=af_fillers, target_lengths=(32768,), seed=7777, use_task_local_seed=True)
        cf_task = [t for t in cf_suite if t["category"] == "near_identical_distractor"][0]

        ev_span = find_exact_evidence_span_via_offsets(tok, fail_task["prompt_text"], fail_task["expected_answer"], block_size=4)
        ev_blks = tuple(int(b) for b in ev_span["block_ids"])
        ev_prim = int(ev_blks[1]) if len(ev_blks) >= 2 else int(ev_span["primary_block_id"])  # Block 6949 = exact digits `43272`!
        dist_blks = tuple(int(find_exact_evidence_span_via_offsets(tok, fail_task["prompt_text"], dv, block_size=4)["primary_block_id"]) for dv in fail_task["distractor_values"])
        print(f"  Exact target: {fail_task['task_id']} exp={fail_task['expected_answer']} ev_blks={ev_blks} prim={ev_prim} dist_blks={dist_blks}", flush=True)

        L4 = tuple(fl[0::2])
        L8 = tuple(fl)
        interventions = [
            ("D0_Dense_BF16",                    True,  L4, (), ()),
            ("D1_4L_shared",                     False, L4, (), ()),
            ("D2_8L_independent",                False, L8, (), ()),
            ("D3_unshare_ONLY_edge1_L5_to_L11",  False, tuple(sorted(set(L4) | {fl[1]})), (), ()),
            ("D4_unshare_ONLY_edge2_L17_to_L23", False, tuple(sorted(set(L4) | {fl[3]})), (), ()),
            ("D5_unshare_ONLY_edge3_L29_to_L35", False, tuple(sorted(set(L4) | {fl[5]})), (), ()),
            ("D6_unshare_ONLY_edge4_L41_to_L47", False, tuple(sorted(set(L4) | {fl[7]})), (), ()),
            ("D7_4L_force_inc_all3_ev_eqbud",    False, L4, ev_blks, ()),
            ("D8_4L_force_inc_ONLY_prim_eqbud",  False, L4, (ev_prim,), ()),
            ("D9_8L_force_exc_ONLY_prim_eqbud",  False, L8, (), (ev_prim,)),
            ("D10_4L_force_exc_distractors",     False, L4, (), dist_blks),
        ]
        fail_ids = torch.tensor([fail_task["input_ids"]], dtype=torch.long, device=dev)
        cf_ids = torch.tensor([cf_task["input_ids"]], dtype=torch.long, device=dev)

        res_by_arch: dict[str, list[dict[str, Any]]] = {}
        for arch in ("B0_hierarchical_r1", "B3b_tensorcore_block_id_triton"):
            arows = []
            for nm, is_dense, lds, f_inc, f_exc in interventions:
                if arch == "B3b_tensorcore_block_id_triton" and is_dense:
                    continue
                f2l_i, sm_i = ({}, "none") if is_dense else _build_custom_topology(fl, lds)
                gc.collect(); torch.cuda.empty_cache()
                with UnifiedProductionSession(
                    model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=fail_ids,
                    k_budget=(131072 if is_dense else 2048), kv_mode=("bf16" if is_dense else "shared_proj_int8"),
                    prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                    rerank_mode=("none" if is_dense else "R1_compressed_kv_qk"), cand_multiplier=2,
                    graph_mode="whole_model_cuda_graph", max_new_tokens=64,
                    dense_graph_variant=("splitkv_effattn_graph" if is_dense else "packed_q_masked"),
                    dense_splitkv_splits=best_p, sparse_splitkv_splits=(0 if is_dense else 32),
                    follower_to_leader=f2l_i, cross_layer_sharing_mode=sm_i,
                    requested_scorer=(None if is_dense else "stat_block_key_mean"),
                    stat_key_proj_by_layer=(None if is_dense else b_p2c),
                    stat_query_proj_by_layer=(None if is_dense else a_p2c),
                    execution_architecture=arch,
                    diag_forced_include_blocks=f_inc, diag_forced_exclude_blocks=f_exc,
                    record_selection_masks=(not is_dense),
                ) as sess:
                    g = sess.generate_greedy(max_new_tokens=32, eos_token_ids=stop_ids)
                    exec_trace: dict[str, Any] = {}
                    if not is_dense:
                        is_tok_pos = (arch == "B0_hierarchical_r1")
                        for lk, tb in sorted(sess.bk.last_executed_top_cb_by_layer.items()):
                            vals = tb.detach().cpu().tolist()
                            bset = set(int(x) // 4 if is_tok_pos else int(x) for x in vals if int(x) >= 0)
                            exec_trace[f"L{lk}"] = {
                                "n_unique_blocks": len(bset), "prim_ev_present": (ev_prim in bset),
                                "ev_blks_present": [b for b in ev_blks if b in bset],
                                "dist_blks_present": [b for b in dist_blks if b in bset],
                            }
                txt = tok.decode(g["generated_token_ids"], skip_special_tokens=True)
                sc = score_strict_retrieval_response(expected=fail_task["expected_answer"], generated_text=txt, category=fail_task["category"], distractor_values=fail_task["distractor_values"])

                cf_rec = None
                if nm in ("D0_Dense_BF16", "D1_4L_shared", "D2_8L_independent", "D5_unshare_ONLY_edge3_L29_to_L35"):
                    with UnifiedProductionSession(
                        model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=cf_ids,
                        k_budget=(131072 if is_dense else 2048), kv_mode=("bf16" if is_dense else "shared_proj_int8"),
                        prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                        rerank_mode=("none" if is_dense else "R1_compressed_kv_qk"), cand_multiplier=2,
                        graph_mode="whole_model_cuda_graph", max_new_tokens=64,
                        dense_graph_variant=("splitkv_effattn_graph" if is_dense else "packed_q_masked"),
                        dense_splitkv_splits=best_p, sparse_splitkv_splits=(0 if is_dense else 32),
                        follower_to_leader=f2l_i, cross_layer_sharing_mode=sm_i,
                        requested_scorer=(None if is_dense else "stat_block_key_mean"),
                        stat_key_proj_by_layer=(None if is_dense else b_p2c),
                        stat_query_proj_by_layer=(None if is_dense else a_p2c),
                        execution_architecture=arch,
                    ) as sess_cf:
                        gcf = sess_cf.generate_greedy(max_new_tokens=32, eos_token_ids=stop_ids)
                    tcf = tok.decode(gcf["generated_token_ids"], skip_special_tokens=True)
                    scf = score_strict_retrieval_response(expected=cf_task["expected_answer"], generated_text=tcf, category=cf_task["category"], distractor_values=cf_task["distractor_values"])
                    cf_rec = {"cf_task_id": cf_task["task_id"], "cf_expected": cf_task["expected_answer"], "cf_gen": tcf, **scf}

                arows.append({
                    "intervention": nm, "arch": arch, "leaders": list(lds),
                    "forced_include": list(f_inc), "forced_exclude": list(f_exc),
                    "generated": txt, **sc, "actual_executed_blocks_final_step": exec_trace,
                    "independent_counterfactual": cf_rec,
                })
                print(f"  [{arch[:3]}] {nm:34s} | gen={txt.strip()[:26]!r:28s} | EM={sc['strict_full_response_em']} | dist={sc['distractor_capture']} | exec_prim={ {k:v['prim_ev_present'] for k,v in exec_trace.items()} }", flush=True)
            res_by_arch[arch] = arows

        write_immutable_unit_json(out_dir, exp_id="aj_p4_track_d_causal_interventions", context_len="S32768", arm_id="b0_and_b3b", payload={
            "target_task": {"task_id": fail_task["task_id"], "expected": fail_task["expected_answer"], "ev_span": ev_span, "dist_blks": list(dist_blks)},
            "cf_task": {"task_id": cf_task["task_id"], "expected": cf_task["expected_answer"]},
            "results_by_arch": res_by_arch,
        })

    # =========================================================================
    # P3 (TRACK B.2 + F): EXACT-LENGTH 128K PRACTICAL RETRIEVAL SUITE (F1..F5)
    # =========================================================================
    p3_prev = _unit_done(out_dir, "aj_p3_128k_practical_retrieval", "S131072", "same_config")
    if args.only in ("all", "p3", "p4p3") and p3_prev is None:
        print("\n=== [AJ][P3] TRACK B.2/F: EXACT-LENGTH 128K PRACTICAL RETRIEVAL SUITE (F1..F5) ===", flush=True)
        filler_texts = [tok.decode(d["prompt_ids"][:40000], skip_special_tokens=True) for d in clean_docs[:4]]
        tasks_128k = build_practical_long_context_suite(tokenizer=tok, filler_texts=filler_texts, target_lengths=(131072,), base_seed=202601)
        ret_by_arm: dict[str, list[dict[str, Any]]] = {}
        for aname, kvm, kb, cm, f2l, sm, sc_m, aq, bk_p, earch, dv, dp, sp in [
            ("A0_strong_dense_bf16",  "bf16",            262144, 2, {}, "none", None,                 None,  None,  "B0_hierarchical_r1",            "splitkv_effattn_graph", best_p, 0),
            ("A1_B3b_C4K_4L_primary", "shared_proj_int8", 2048,  2, f4, m4,     "stat_block_key_mean", a_p2c, b_p2c, "B3b_tensorcore_block_id_triton", "packed_q_masked",       best_p, 32),
        ]:
            rows = []
            for t in tasks_128k:
                max_new = 256 if t["category"] == "two_hop_reasoning" else 64
                gc.collect(); torch.cuda.empty_cache()
                p_t = torch.tensor([t["input_ids"]], dtype=torch.long, device=dev)
                with UnifiedProductionSession(
                    model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=p_t,
                    k_budget=kb, kv_mode=kvm, prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                    rerank_mode=("R1_compressed_kv_qk" if kb < 100000 else "none"), cand_multiplier=cm,
                    graph_mode="whole_model_cuda_graph", max_new_tokens=max_new + 32, dense_graph_variant=dv,
                    dense_splitkv_splits=dp, sparse_splitkv_splits=sp,
                    follower_to_leader=f2l, cross_layer_sharing_mode=sm,
                    requested_scorer=sc_m, stat_key_proj_by_layer=bk_p, stat_query_proj_by_layer=aq,
                    execution_architecture=earch,
                ) as sess:
                    ver = _verify_live_session_context(sess, len(t["input_ids"]), fl[0])
                    g = sess.generate_greedy(max_new_tokens=max_new, eos_token_ids=stop_ids)
                gen_ids = [int(x) for x in g["generated_token_ids"]]
                txt = tok.decode(gen_ids, skip_special_tokens=True)
                sc = score_strict_retrieval_response(expected=t["expected_answer"], generated_text=txt, category=t["category"], distractor_values=t["distractor_values"])
                rows.append({
                    "task_id": t["task_id"], "category": t["category"], "actual_seq_len": t["actual_seq_len"],
                    "expected_answer": t["expected_answer"], "evidence_offset_span": t["evidence_offset_span"],
                    "distractor_primary_blocks": t["distractor_primary_blocks"],
                    "n_gen_tokens": len(gen_ids), "raw_gen_token_ids": gen_ids[:48], "raw_output": txt[:240],
                    **sc, **ver,
                })
                print(f"  {aname:22s} | {t['task_id']:24s} | S={t['actual_seq_len']} | strictEM={sc['strict_full_response_em']} | canonEM={sc['canonical_final_answer_em']} | idRec={sc['identifier_recovery']} | dist={sc['distractor_capture']} | out={txt.strip()[:40]!r}", flush=True)
            ret_by_arm[aname] = rows

        agg_r = {
            an: {
                "n_tasks": len(rs),
                "strict_full_response_em": sum(int(r["strict_full_response_em"]) for r in rs),
                "canonical_final_answer_em": sum(int(r["canonical_final_answer_em"]) for r in rs),
                "identifier_recovery": sum(int(r["identifier_recovery"]) for r in rs),
                "distractor_capture": sum(int(r["distractor_capture"]) for r in rs),
            }
            for an, rs in ret_by_arm.items()
        }
        write_immutable_unit_json(out_dir, exp_id="aj_p3_128k_practical_retrieval", context_len="S131072", arm_id="same_config", payload={
            "summary": agg_r, "per_arm_tasks": ret_by_arm,
        })
        print(f"[AJ][P3] SUMMARY: {agg_r}", flush=True)

    # =========================================================================
    # P4 (TRACK D): CONTROLLED EQUAL-BUDGET CAUSAL INTERVENTIONS ON `VAL_43272`
    # UNDER BOTH `B0_hierarchical_r1` AND `B3b_tensorcore_block_id_triton`,
    # RECORDING ACTUAL EXECUTED BLOCK IDs (`last_executed_top_cb_by_layer`)!
    # =========================================================================
    p4_prev = _unit_done(out_dir, "aj_p4_track_d_causal_interventions", "S32768", "b0_and_b3b")
    if args.only in ("all", "p4") and p4_prev is None:
        print("\n=== [AJ][P4] TRACK D: EQUAL-BUDGET SINGLE-EDGE & SINGLE-BLOCK CAUSALITY (B0 & B3b) ===", flush=True)
        # Reconstruct exact AF/AH/AI `S32768_near_id_late` (`VAL_43272`) using exact same clean_6_docs[:2] filler & seed=2026!
        from hhsa.data.eval_provenance_guard import collect_forbidden_train_families, select_clean_single_natural_eval_docs
        train_paths = [
            Path("data/train_corpus_v4/train_fit.jsonl.gz"), Path("data/train_corpus_v4_1/train_fit.jsonl.gz"),
            Path("data/calibration_corpus_v4/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4/cal_val.jsonl.gz"),
            Path("data/calibration_corpus_v4_1/cal_train.jsonl.gz"), Path("data/calibration_corpus_v4_1/cal_val.jsonl.gz"),
        ]
        dev_paths = [Path("data/dev_long_v4/dev_long_v4.jsonl.gz"), Path("data/dev_long_v4_1/dev_long_v4_1.jsonl.gz")]
        c6 = select_clean_single_natural_eval_docs(
            dev_paths=dev_paths, forbidden_families=collect_forbidden_train_families(train_paths),
            tokenize_fn=lambda s: tok(s, add_special_tokens=False).input_ids,
            per_language_counts={"en": 2, "ja": 2, "code": 2}, context_len=32768, target_len=128,
        )
        af_fillers = [tok.decode(r["input_ids"][:18000], skip_special_tokens=True) for r in c6[:2]]
        af_suite = build_exact_length_long_context_retrieval_suite(tokenizer=tok, filler_texts=af_fillers, target_lengths=(4096, 16384, 32768), seed=2026, use_task_local_seed=False)
        fail_task = [t for t in af_suite if t["task_id"] == "S32768_near_id_late"][0]
        cf_suite = build_exact_length_long_context_retrieval_suite(tokenizer=tok, filler_texts=af_fillers, target_lengths=(32768,), seed=7777, use_task_local_seed=True)
        cf_task = [t for t in cf_suite if t["category"] == "near_identical_distractor"][0]

        ev_span = find_exact_evidence_span_via_offsets(tok, fail_task["prompt_text"], fail_task["expected_answer"], block_size=4)
        ev_blks = tuple(int(b) for b in ev_span["block_ids"])
        ev_prim = int(ev_blks[1]) if len(ev_blks) >= 2 else int(ev_span["primary_block_id"])  # Block 6949 = exact digits `43272`!
        dist_blks = tuple(int(find_exact_evidence_span_via_offsets(tok, fail_task["prompt_text"], dv, block_size=4)["primary_block_id"]) for dv in fail_task["distractor_values"])
        print(f"  Exact target: {fail_task['task_id']} exp={fail_task['expected_answer']} ev_blks={ev_blks} prim={ev_prim} dist_blks={dist_blks}", flush=True)

        L4 = tuple(fl[0::2])  # (5, 17, 29, 41)
        L8 = tuple(fl)        # (5, 11, 17, 23, 29, 35, 41, 47)
        interventions = [
            ("D0_Dense_BF16",                    True,  L4, (), ()),
            ("D1_4L_shared",                     False, L4, (), ()),
            ("D2_8L_independent",                False, L8, (), ()),
            ("D3_unshare_ONLY_edge1_L5_to_L11",  False, tuple(sorted(set(L4) | {fl[1]})), (), ()),
            ("D4_unshare_ONLY_edge2_L17_to_L23", False, tuple(sorted(set(L4) | {fl[3]})), (), ()),
            ("D5_unshare_ONLY_edge3_L29_to_L35", False, tuple(sorted(set(L4) | {fl[5]})), (), ()),
            ("D6_unshare_ONLY_edge4_L41_to_L47", False, tuple(sorted(set(L4) | {fl[7]})), (), ()),
            ("D7_4L_force_inc_all3_ev_eqbud",    False, L4, ev_blks, ()),
            ("D8_4L_force_inc_ONLY_prim_eqbud",  False, L4, (ev_prim,), ()),
            ("D9_8L_force_exc_ONLY_prim_eqbud",  False, L8, (), (ev_prim,)),
            ("D10_4L_force_exc_distractors",     False, L4, (), dist_blks),
        ]
        fail_ids = torch.tensor([fail_task["input_ids"]], dtype=torch.long, device=dev)
        cf_ids = torch.tensor([cf_task["input_ids"]], dtype=torch.long, device=dev)

        res_by_arch: dict[str, list[dict[str, Any]]] = {}
        for arch in ("B0_hierarchical_r1", "B3b_tensorcore_block_id_triton"):
            arows = []
            for nm, is_dense, lds, f_inc, f_exc in interventions:
                if arch == "B3b_tensorcore_block_id_triton" and is_dense:
                    continue
                f2l_i, sm_i = ({}, "none") if is_dense else _build_custom_topology(fl, lds)
                gc.collect(); torch.cuda.empty_cache()
                with UnifiedProductionSession(
                    model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=fail_ids,
                    k_budget=(131072 if is_dense else 2048), kv_mode=("bf16" if is_dense else "shared_proj_int8"),
                    prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                    rerank_mode=("none" if is_dense else "R1_compressed_kv_qk"), cand_multiplier=2,
                    graph_mode="whole_model_cuda_graph", max_new_tokens=64,
                    dense_graph_variant=("splitkv_effattn_graph" if is_dense else "packed_q_masked"),
                    dense_splitkv_splits=best_p, sparse_splitkv_splits=(0 if is_dense else 32),
                    follower_to_leader=f2l_i, cross_layer_sharing_mode=sm_i,
                    requested_scorer=(None if is_dense else "stat_block_key_mean"),
                    stat_key_proj_by_layer=(None if is_dense else b_p2c),
                    stat_query_proj_by_layer=(None if is_dense else a_p2c),
                    execution_architecture=arch,
                    diag_forced_include_blocks=f_inc, diag_forced_exclude_blocks=f_exc,
                    record_selection_masks=(not is_dense),
                ) as sess:
                    g = sess.generate_greedy(max_new_tokens=32, eos_token_ids=stop_ids)
                    exec_trace: dict[str, Any] = {}
                    if not is_dense:
                        is_tok_pos = (arch == "B0_hierarchical_r1")
                        for lk, tb in sorted(sess.bk.last_executed_top_cb_by_layer.items()):
                            vals = tb.detach().cpu().tolist()
                            bset = set(int(x) // 4 if is_tok_pos else int(x) for x in vals if int(x) >= 0)
                            exec_trace[f"L{lk}"] = {
                                "n_unique_blocks": len(bset), "prim_ev_present": (ev_prim in bset),
                                "ev_blks_present": [b for b in ev_blks if b in bset],
                                "dist_blks_present": [b for b in dist_blks if b in bset],
                            }
                txt = tok.decode(g["generated_token_ids"], skip_special_tokens=True)
                sc = score_strict_retrieval_response(expected=fail_task["expected_answer"], generated_text=txt, category=fail_task["category"], distractor_values=fail_task["distractor_values"])

                # Counterfactual validation on key topologies (D0, D1, D2, D5)
                cf_rec = None
                if nm in ("D0_Dense_BF16", "D1_4L_shared", "D2_8L_independent", "D5_unshare_ONLY_edge3_L29_to_L35"):
                    with UnifiedProductionSession(
                        model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=cf_ids,
                        k_budget=(131072 if is_dense else 2048), kv_mode=("bf16" if is_dense else "shared_proj_int8"),
                        prefill_design="streaming_bounded_staging", prefill_chunk_size=2048,
                        rerank_mode=("none" if is_dense else "R1_compressed_kv_qk"), cand_multiplier=2,
                        graph_mode="whole_model_cuda_graph", max_new_tokens=64,
                        dense_graph_variant=("splitkv_effattn_graph" if is_dense else "packed_q_masked"),
                        dense_splitkv_splits=best_p, sparse_splitkv_splits=(0 if is_dense else 32),
                        follower_to_leader=f2l_i, cross_layer_sharing_mode=sm_i,
                        requested_scorer=(None if is_dense else "stat_block_key_mean"),
                        stat_key_proj_by_layer=(None if is_dense else b_p2c),
                        stat_query_proj_by_layer=(None if is_dense else a_p2c),
                        execution_architecture=arch,
                    ) as sess_cf:
                        gcf = sess_cf.generate_greedy(max_new_tokens=32, eos_token_ids=stop_ids)
                    tcf = tok.decode(gcf["generated_token_ids"], skip_special_tokens=True)
                    scf = score_strict_retrieval_response(expected=cf_task["expected_answer"], generated_text=tcf, category=cf_task["category"], distractor_values=cf_task["distractor_values"])
                    cf_rec = {"cf_task_id": cf_task["task_id"], "cf_expected": cf_task["expected_answer"], "cf_gen": tcf, **scf}

                arows.append({
                    "intervention": nm, "arch": arch, "leaders": list(lds),
                    "forced_include": list(f_inc), "forced_exclude": list(f_exc),
                    "generated": txt, **sc, "actual_executed_blocks_final_step": exec_trace,
                    "independent_counterfactual": cf_rec,
                })
                print(f"  [{arch[:3]}] {nm:34s} | gen={txt.strip()[:26]!r:28s} | EM={sc['strict_full_response_em']} | dist={sc['distractor_capture']} | exec_prim={ {k:v['prim_ev_present'] for k,v in exec_trace.items()} }", flush=True)
            res_by_arch[arch] = arows

        write_immutable_unit_json(out_dir, exp_id="aj_p4_track_d_causal_interventions", context_len="S32768", arm_id="b0_and_b3b", payload={
            "target_task": {"task_id": fail_task["task_id"], "expected": fail_task["expected_answer"], "ev_span": ev_span, "dist_blks": list(dist_blks)},
            "cf_task": {"task_id": cf_task["task_id"], "expected": cf_task["expected_answer"]},
            "results_by_arch": res_by_arch,
        })

    print(f"\n[AJ] ALL REQUEST AJ H100 PRIORITIES COMPLETE in {round(time.perf_counter() - t_start, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
