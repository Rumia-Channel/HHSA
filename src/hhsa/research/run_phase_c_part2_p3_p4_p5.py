"""Request V Phase C Part 2 — Complete P5 (C4 7x7 Distractor Suppression + 64K Quality + 32K Fine K-Grid),
P3 (Independent Fresh OS Subprocess Memory @ 32K & 64K), and P4 (Qwen3.5-9B Real-Weight GPU Portability).

Reuses the verified trained `phase_c_indexer_N2a_T2_r4.pt` from Part 1 (zero redundant retraining!).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.indexer_curriculum import (
    UniversalBlockIndexer,
    build_indexer_from_verified_checkpoint,
    compute_backbone_fingerprint,
)
from hhsa.core.indexer_guards import dump_strict_json
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend, select_universal_adapter
from hhsa.eval.distractor_suppression_study import run_distractor_suppression_experiment
from hhsa.eval.multilingual_screening import (
    assert_stratified_language_balance,
    evaluate_tail_window_nll,
    select_stratified_multilingual_records,
    summarize_multilingual_eval_records,
)
from hhsa.research.run_phase_b1_campaign import _make_policy
from hhsa.research.run_phase_c_h100_campaign import _bench_true_decode_arm, _run_isolated_memory_worker


def run_part2(
    *,
    out_dir: Path,
    ckpt_path: Path,
    dev_long_v3_gz: Path,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t_start = time.perf_counter()

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    gemma_repo = "google/gemma-4-12B-it-qat-q4_0-unquantized"
    gemma_rev = "b6ed86275a6a5735884e208bfed95b445a684ca2"

    print("[PART2] Loading Gemma 4 12B Unified (sdpa)...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        gemma_repo, revision=gemma_rev, attn_implementation="sdpa", dtype=torch.bfloat16,
        low_cpu_mem_usage=True, device_map={"": device},
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(gemma_repo, revision=gemma_rev)
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    fp = compute_backbone_fingerprint(profile)
    fl = profile.full_attention_layers
    idx_mod, ck_meta = build_indexer_from_verified_checkpoint(
        ckpt_path, expected_backbone_fingerprint=fp, expected_full_layers=fl,
        expected_hidden_size=profile.hidden_size, expected_block_size=4, device=device,
    )

    # ===== UNIT P5: Phase C4 (7x7 Distractor Suppression) + 64K Quality + 32K Fine K-Grid =====
    print("[PART2] Running P5-A: Phase C4 7x7 Controlled Distractor Suppression...", flush=True)
    c4 = run_distractor_suppression_experiment(model, adapter, profile, tokenizer, idx_mod, k_ratio=0.25, device=device, dry_run_tiny=False)
    dump_strict_json(out_dir / "p5_c4_distractor_suppression.json", c4)
    print(f"[PART2] P5-A C4 DONE ({time.perf_counter()-t_start:.1f}s)!", flush=True)

    print("[PART2] Running P5-B: 64K EN2+JA2 Quality (Dense vs Full-Ret INT8 vs Flat r=4 vs H3 K=512) + 32K Fine K-Grid...", flush=True)
    l_rows = select_stratified_multilingual_records(dev_long_v3_gz, per_language_count=2, min_gemma4_tokens=65536, seed=seed)
    long_docs = [
        {
            "doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"],
            "input_ids": tokenizer(r["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids.to(device),
        }
        for r in l_rows
    ]
    assert_stratified_language_balance(long_docs, expected_per_language={"en": 2, "ja": 2}, context_label="phase_c_part2_64k")

    q64_len, q64_k, eval_toks = 65536, 512, 128
    arm_records: dict[str, list[dict[str, Any]]] = {"full_ret_int8": [], "flat_r4_K512": [], "H3_CK2_K512": []}
    doc_hashes: list[dict[str, Any]] = []
    for drec in long_docs:
        ids64 = drec["input_ids"][:, -q64_len:]
        thash = hashlib.sha256(ids64.detach().cpu().numpy().tobytes()).hexdigest()[:16]
        doc_hashes.append({"doc_id": drec["doc_id"], "language": drec["language"], "domain": drec["domain"], "seq_len": int(ids64.shape[1]), "eval_tail_tokens": eval_toks, "token_ids_sha256_16": thash})
        dn, _ = evaluate_tail_window_nll(model, ids64, eval_tail_tokens=eval_toks, chunk_size=1024)
        for aname, k_use, r_use in (("full_ret_int8", q64_len + 32, "none"), ("flat_r4_K512", q64_k, "none"), ("H3_CK2_K512", q64_k, "R1_compressed_kv_qk")):
            pol_a = _make_policy(profile, {l: k_use for l in fl})
            sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_a.kv_precision_by_layer, max_seq_len=q64_len + 32, device=device, dtype=torch.bfloat16)
            bk = UniversalSparseAttentionBackend(profile, pol_a, runtime_static_cache=sc, block_size=4, max_seq_len=q64_len + 32, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode=r_use, candidate_multiplier=2.0)  # type: ignore[arg-type]
            adapter.install(model)
            try:
                adapter.set_attention_backend(bk)
                sn, ntok = evaluate_tail_window_nll(model, ids64, eval_tail_tokens=eval_toks, chunk_size=1024, runtime_static_cache=sc)
            finally:
                adapter.uninstall(model)
            arm_records[aname].append({"doc_id": drec["doc_id"], "language": drec["language"], "domain": drec["domain"], "seq_len": q64_len, "effective_eval_tokens": ntok, "dense_nll": round(dn, 6), "sparse_nll": round(sn, 6), "delta_nll": round(sn - dn, 6)})
            print(f"  [64K] doc={drec['doc_id']} ({drec['language']}) arm={aname}: dense={dn:.4f}, sparse={sn:.4f}, dNLL={sn-dn:+.4f}", flush=True)
            del sc, bk
            torch.cuda.empty_cache()

    h3_recs = arm_records["H3_CK2_K512"]
    loo_h3 = [{"dropped_doc_id": h3_recs[i]["doc_id"], "remaining_mean_delta_nll": round(sum(float(r["delta_nll"]) for j, r in enumerate(h3_recs) if j != i) / max(1, len(h3_recs) - 1), 6)} for i in range(len(h3_recs))]

    # Fine K-grid at 32K (EN 1 + JA 1 balanced)
    b_len = 32768
    fine_grid = (256, 320, 384, 448, 512, 640)
    b_docs = long_docs[:2]
    dn32 = {d["doc_id"]: evaluate_tail_window_nll(model, d["input_ids"][:, -b_len:], eval_tail_tokens=eval_toks, chunk_size=1024)[0] for d in b_docs}
    fine_bracket: dict[str, Any] = {}
    for k_cand in fine_grid:
        k_recs = []
        pol_k = _make_policy(profile, {l: k_cand for l in fl})
        for drec in b_docs:
            ids32 = drec["input_ids"][:, -b_len:]
            sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_k.kv_precision_by_layer, max_seq_len=b_len + 32, device=device, dtype=torch.bfloat16)
            bk = UniversalSparseAttentionBackend(profile, pol_k, runtime_static_cache=sc, block_size=4, max_seq_len=b_len + 32, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0)
            adapter.install(model)
            try:
                adapter.set_attention_backend(bk)
                sn, _ = evaluate_tail_window_nll(model, ids32, eval_tail_tokens=eval_toks, chunk_size=1024, runtime_static_cache=sc)
            finally:
                adapter.uninstall(model)
            k_recs.append({"doc_id": drec["doc_id"], "language": drec["language"], "delta_nll": round(sn - dn32[drec["doc_id"]], 6)})
            del sc, bk
            torch.cuda.empty_cache()
        mean_dk = sum(r["delta_nll"] for r in k_recs) / len(k_recs)
        fine_bracket[str(k_cand)] = {"k": k_cand, "mean_delta_nll": round(mean_dk, 6), "per_doc": k_recs}
        print(f"  [32K FINE K] K={k_cand}: mean_dNLL={mean_dk:+.5f}", flush=True)

    p5_res = {
        "schema": "hhsa_phase_c_p5_quality_and_c4_v1",
        "c4_distractor_suppression": c4,
        "doc_provenance_hashes": doc_hashes,
        "quality_64k_arms": {k: summarize_multilingual_eval_records(v, seq_len=q64_len, k_budget=(q64_len if "full" in k else q64_k), seed=seed) for k, v in arm_records.items()},
        "quality_64k_H3_leave_one_doc_out": loo_h3,
        "phase_c3_fine_k_grid_32k": {"seq_len": b_len, "grid": list(fine_grid), "results": fine_bracket},
    }
    dump_strict_json(out_dir / "p5_c4_distractor_suppression_and_64k_quality.json", p5_res)
    print(f"[PART2] P5 COMPLETE ({time.perf_counter()-t_start:.1f}s)!", flush=True)

    # ===== FREE GEMMA 4 12B COMPLETELY BEFORE P3 ISOLATED SUBPROCESSES =====
    del model, idx_mod, long_docs
    gc.collect()
    torch.cuda.empty_cache()

    # ===== UNIT P3: Independent Fresh OS Subprocess Memory Verification @ 32K & 64K =====
    print("[PART2] Running P3: Independent Fresh OS Subprocess Memory @ 32K & 64K...", flush=True)
    iso_out: dict[str, Any] = {}
    for sl in (32768, 65536):
        iso_out[str(sl)] = {}
        for arm in ("native_dense", "H3_CK2_accelerated"):
            r_iso = _run_isolated_memory_worker(
                model_repo=gemma_repo, model_rev=gemma_rev, seq_len=sl, arm=arm,
                ckpt_path=(None if arm == "native_dense" else ckpt_path),
                out_json=out_dir / f"iso_{arm}_{sl}.json",
            )
            iso_out[str(sl)][arm] = r_iso
            print(f"  [P3 ISO] S={sl} arm={arm}: pid={r_iso.get('isolated_os_pid')} peak_alloc={r_iso.get('peak_allocated_mib')} MiB, peak_proc_nvml={r_iso.get('peak_process_nvml_mib')} MiB, kv_phys={r_iso.get('physical_cache_memory',{}).get('active_physical_bytes')}", flush=True)
    p3_res = {"schema": "hhsa_phase_c_p3_isolated_memory_v1", "isolated_memory": iso_out}
    dump_strict_json(out_dir / "p3_isolated_subprocess_memory_32k_64k.json", p3_res)
    print(f"[PART2] P3 COMPLETE ({time.perf_counter()-t_start:.1f}s)!", flush=True)

    # ===== UNIT P4: Qwen3.5-9B Real-Weight GPU Universal Runtime Portability =====
    print("[PART2] Running P4: Qwen3.5-9B Real-Weight GPU Portability (8K & 32K)...", flush=True)
    q_repo = "Qwen/Qwen3.5-9B-Base"
    q_rev = "68c46c4b3498877f3ef123c856ecfde50c39f404"
    q_mod = AutoModelForCausalLM.from_pretrained(q_repo, revision=q_rev, attn_implementation="sdpa", dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": device}).eval()
    q_prof = discover_architecture(q_mod)
    q_ad = select_universal_adapter(q_prof)
    q_idx = UniversalBlockIndexer(q_prof.full_attention_layers, q_prof.hidden_size, d_idx=128, block_size=4, backbone_fingerprint=compute_backbone_fingerprint(q_prof), use_input_norm=False, use_qk_norm=True, temperature_mode="none").to(device)
    q_out: dict[str, Any] = {}
    for q_sl in (8192, 32768):
        q_ids = torch.randint(100, 10000, (1, q_sl), device=device)
        d_res = _bench_true_decode_arm(q_mod, q_ids, profile=q_prof, adapter=q_ad, indexer=None, mode_name="qwen35_native_dense_sdpa", use_hhsa=False, k_budget=512, kv_mode="bf16", rerank_mode="none", fast_decode_mode=False, use_triton=False, decode_steps=64, warmup_trials=2, repeat_trials=3)
        k0_res = _bench_true_decode_arm(q_mod, q_ids, profile=q_prof, adapter=q_ad, indexer=q_idx, mode_name="qwen35_universal_H3_eager_K0", use_hhsa=True, k_budget=512, kv_mode="kivi_k8v4", rerank_mode="R1_compressed_kv_qk", fast_decode_mode=False, use_triton=False, decode_steps=32, warmup_trials=1, repeat_trials=1)
        h_res = _bench_true_decode_arm(q_mod, q_ids, profile=q_prof, adapter=q_ad, indexer=q_idx, mode_name="qwen35_universal_H3_accel_K1", use_hhsa=True, k_budget=512, kv_mode="kivi_k8v4", rerank_mode="R1_compressed_kv_qk", fast_decode_mode=True, use_triton=True, decode_steps=64, warmup_trials=2, repeat_trials=3)
        q_out[str(q_sl)] = {
            "native_dense_sdpa": d_res,
            "universal_H3_eager_K0": k0_res,
            "universal_H3_accelerated_K1": h_res,
            "speedup_universal_H3_accel_vs_dense": round(d_res["decode_tpot_ms_mean"] / max(1e-6, h_res["decode_tpot_ms_mean"]), 3),
            "speedup_universal_H3_accel_vs_eager_K0": round(k0_res["decode_tpot_ms_mean"] / max(1e-6, h_res["decode_tpot_ms_mean"]), 3),
        }
    p4_res = {
        "schema": "hhsa_phase_c_p4_qwen35_portability_v1",
        "host": f"{q_repo}@{q_rev[:12]}",
        "historical_control_commit": "cf1b7fc (preserved Qwen3.5-9B model-specific HHSA baseline)",
        "results": q_out,
    }
    dump_strict_json(out_dir / "p4_qwen35_9b_universal_portability.json", p4_res)
    print(f"[PART2] ALL UNITS (P5, P3, P4) 100% COMPLETE IN {time.perf_counter()-t_start:.1f}s!!", flush=True)
    return {"p5": p5_res, "p3": p3_res, "p4": p4_res}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--dev-long-v3-gz", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_part2(out_dir=args.out_dir, ckpt_path=args.ckpt, dev_long_v3_gz=args.dev_long_v3_gz, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
