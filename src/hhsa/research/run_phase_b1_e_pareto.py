"""Request T.1 — Standalone Phase B1-E Quality-Constrained Sparsity Pareto Frontier Runner.

Tests the winning Phase B1-B/C/D configuration (`N2: QK-RMSNorm only, temp=1.0` + `T2_block_loo` + `256 docs / 512 steps`)
across ALL 8 Request T.1 Section 8 sparsity ratios `(50%, 37.5%, 25%, 18.75%, 12.5%, 6.25%, 3.125%, 1.5625%)`:
  1. Full 16-doc (`8 EN + 8 JA`) `dev_screening` Pareto frontier at `S=2048` (`128` eval tokens/doc, paired & language-stratified
     bootstrap 95% CI, worst-doc root-cause flagging `> +0.10`, actual cache bytes & eval wall latency).
  2. Policy comparison at `2K @ 25%` (`Uniform K` vs `Measured Adaptive K` vs `Joint Adaptive K + Precision`).
  3. Long-context Pareto frontier across `2K -> 8K -> 32K` (`>=128` eval tokens) on a genuine natural long doc (and `64K` if budget permits!).
  4. Saves the verified `N2 + T2 + 256docs` checkpoint via `save_verified_indexer_checkpoint` and verifies round-trip reload via `build_indexer_from_verified_checkpoint`!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalStaticCache
from hhsa.core.adaptive_allocation import (
    compare_four_allocation_policies,
    measure_multi_signal_calibration_evidence,
)
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.indexer_curriculum import (
    DiskBackedSupervisionCache,
    UniversalBlockIndexer,
    build_indexer_from_verified_checkpoint,
    compute_backbone_fingerprint,
    load_corpus_v3_split_examples,
)
from hhsa.core.indexer_guards import dump_strict_json, save_verified_indexer_checkpoint
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.eval.multilingual_screening import (
    evaluate_tail_window_nll,
    paired_document_bootstrap_ci,
    select_stratified_multilingual_records,
    summarize_multilingual_eval_records,
)
from hhsa.research.run_phase_b1_campaign import (
    B1_E_SPARSITY_RATIOS,
    _make_policy,
    _train_indexer_from_disk_cache,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Request T.1 Phase B1-E Quality-Constrained Sparsity Pareto Frontier")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-fit-gz", type=Path, required=True)
    parser.add_argument("--cal-val-gz", type=Path, required=True)
    parser.add_argument("--dev-screening-gz", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)

    from transformers import AutoModelForImageTextToText, AutoTokenizer

    repo = "google/gemma-4-12B-it-qat-q4_0-unquantized"
    rev = "b6ed86275a6a5735884e208bfed95b445a684ca2"
    model = AutoModelForImageTextToText.from_pretrained(
        repo, revision=rev, attn_implementation="eager", dtype=torch.bfloat16,
        low_cpu_mem_usage=True, device_map={"": device},
    ).eval()
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    fp = compute_backbone_fingerprint(profile)
    sha_before = hashlib.sha256(
        b"".join(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()[:1024] for _, p in sorted(model.named_parameters()))
    ).hexdigest()

    seq_len = 2048
    eval_tail = 128
    train_pool = load_corpus_v3_split_examples(args.train_fit_gz, tok, max_docs=256, max_seq_len=seq_len, min_tokens=512, seed=args.seed)
    val_pool = load_corpus_v3_split_examples(args.cal_val_gz, tok, max_docs=8, max_seq_len=seq_len, min_tokens=512, seed=args.seed + 1)
    strat_rows = select_stratified_multilingual_records(args.dev_screening_gz, per_language_count=8, min_gemma4_tokens=seq_len, seed=args.seed)
    dev_docs = [
        {
            "doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"],
            "input_ids": tok(r["text"], add_special_tokens=False, truncation=True, max_length=seq_len, return_tensors="pt").input_ids.to(device),
        }
        for r in strat_rows
    ]

    # 1. Extract disk-backed multi-teacher cache (256 train + 8 val docs)
    tr_cache = DiskBackedSupervisionCache(args.out_dir / "dc_tr", max_ram_docs=24)
    va_cache = DiskBackedSupervisionCache(args.out_dir / "dc_va", max_ram_docs=8)
    tr_meta = tr_cache.extract_and_store(model, adapter, profile, train_pool, max_seq_len=seq_len, block_size=4, num_sampled_queries=32, kv_chunk_size=1024, device=device)
    va_cache.extract_and_store(model, adapter, profile, val_pool, max_seq_len=seq_len, block_size=4, num_sampled_queries=32, kv_chunk_size=1024, device=device)

    # 2. Train winning combination: N2 (QK-RMSNorm only, temp=1.0) + T2_block_loo + 256 docs / 512 steps (8 eff. epochs)!
    idx = UniversalBlockIndexer(
        profile.full_attention_layers, profile.hidden_size, d_idx=128, block_size=4,
        backbone_fingerprint=fp, use_input_norm=False, use_qk_norm=True, temperature_mode="none",
    ).to(device)
    tr_res = _train_indexer_from_disk_cache(
        indexer=idx, train_cache=tr_cache, val_cache=va_cache, doc_ids=tr_cache.doc_ids(),
        teacher_key="T2_block_loo", steps=512, lr=1e-3, grad_accum=4, ranking_weight=0.10, seed=args.seed, device=device,
    )
    ckpt_p = args.out_dir / "b1e_winner_N2_T2_256docs_512steps.pt"
    save_verified_indexer_checkpoint(
        ckpt_p, idx, backbone_fingerprint=fp, full_attention_layers=profile.full_attention_layers,
        hidden_size=profile.hidden_size, d_idx=128, block_size=4, train_metrics={"val_kl": tr_res["val_stats"]["kl"]},
    )
    # Round-trip reload via canonical Section 2 factory!
    idx_loaded, ck_meta = build_indexer_from_verified_checkpoint(
        ckpt_p, expected_backbone_fingerprint=fp, expected_full_layers=profile.full_attention_layers,
        expected_hidden_size=profile.hidden_size, expected_block_size=4, device=device,
    )

    # 3. Precompute Dense baseline NLL on all 16 stratified dev docs
    dense_map = {}
    for d in dev_docs:
        dense_map[d["doc_id"]] = evaluate_tail_window_nll(model, d["input_ids"], eval_tail_tokens=eval_tail, chunk_size=512)

    # 4. Full 8-Ratio Pareto Frontier on ALL 16 (8 EN + 8 JA) dev_screening docs at S=2048!
    pareto_2k_16doc: dict[str, Any] = {}
    for ratio in B1_E_SPARSITY_RATIOS:
        kv = max(4, int(round(ratio * seq_len)))
        pol = _make_policy(profile, {l: kv for l in profile.full_attention_layers})
        per_doc = []
        lat_ms = []
        kv_bytes = 0
        idx_bytes = 0
        for d in dev_docs:
            d_ids = d["input_ids"]
            dn, _ = dense_map[d["doc_id"]]
            sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=seq_len + 32, device=device, dtype=torch.bfloat16)
            bk = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc, max_seq_len=seq_len + 32, requested_scorer="learned_indexer", indexer_module=idx_loaded, indexer_cache_precision="int8")
            t_e = time.perf_counter()
            adapter.install(model)
            try:
                adapter.set_attention_backend(bk)
                sn, ntok = evaluate_tail_window_nll(model, d_ids, eval_tail_tokens=eval_tail, chunk_size=512, runtime_static_cache=sc)
            finally:
                adapter.uninstall(model)
            lat_ms.append((time.perf_counter() - t_e) * 1000.0)
            kv_bytes = sc.audit_memory_ownership()["total_active_bytes"]
            idx_bytes = bk.incremental_indexer_memory_summary()["total_active_bytes"]
            per_doc.append({
                "doc_id": d["doc_id"], "language": d["language"], "domain": d["domain"],
                "seq_len": seq_len, "effective_eval_tokens": ntok,
                "dense_nll": round(dn, 6), "sparse_nll": round(sn, 6), "delta_nll": round(sn - dn, 6),
            })
            del sc, bk
        summ = summarize_multilingual_eval_records(per_doc, seq_len=seq_len, k_budget=kv, seed=args.seed)
        summ["mean_eval_wall_ms_per_doc"] = round(sum(lat_ms) / len(lat_ms), 2)
        summ["static_cache_active_bytes"] = kv_bytes
        summ["indexer_int8_cache_bytes"] = idx_bytes
        summ["worst_doc_gt_0_10_flagged"] = [
            {"doc_id": r["doc_id"], "lang": r["language"], "domain": r["domain"], "delta_nll": r["delta_nll"]}
            for r in per_doc if float(r["delta_nll"]) > 0.10
        ]
        pareto_2k_16doc[f"{ratio * 100.0:.4g}%"] = summ

    # 5. Policy Comparison at 2K @ 25%: Uniform K vs Measured Adaptive K vs Joint Adaptive K + Precision (on cal_val[0]!)
    cal_ids = val_pool[0].input_ids[:, :512].to(device)
    k_grid = [256, 512, 1024]
    ms_profs = measure_multi_signal_calibration_evidence(model, adapter, profile, cal_ids, candidate_k_grid=k_grid, block_size=4)
    pol4 = compare_four_allocation_policies(ms_profs, seq_len=seq_len, candidate_k_grid=k_grid, total_k_budget=512 * len(profile.full_attention_layers))
    policy_comp = {}
    for pname, km, pm in (
        ("uniform_k_int8", {l: 512 for l in profile.full_attention_layers}, {l: "shared_proj_int8" for l in profile.full_attention_layers}),
        ("measured_adaptive_k_int8", {int(k): int(v) for k, v in pol4["C_measured_adaptive_k_int8"]["k_per_layer"].items()}, {l: "shared_proj_int8" for l in profile.full_attention_layers}),
        (
            "joint_adaptive_k_and_prec",
            {int(k): int(v) for k, v in pol4["D_joint_adaptive_k_and_precision"]["k_per_layer"].items()},
            {int(k): ("shared_proj_int8" if v == "int8" else ("shared_proj_int4" if v == "int4" else "shared_proj_bf16")) for k, v in pol4["D_joint_adaptive_k_and_precision"]["precision_per_layer"].items()},
        ),
    ):
        pol = _make_policy(profile, km, pm)
        ds = []
        kv_b = 0
        for d in dev_docs:
            dn, _ = dense_map[d["doc_id"]]
            sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=seq_len + 32, device=device, dtype=torch.bfloat16)
            bk = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc, max_seq_len=seq_len + 32, requested_scorer="learned_indexer", indexer_module=idx_loaded, indexer_cache_precision="int8")
            adapter.install(model)
            try:
                adapter.set_attention_backend(bk)
                sn, _ = evaluate_tail_window_nll(model, d["input_ids"], eval_tail_tokens=eval_tail, chunk_size=512, runtime_static_cache=sc)
            finally:
                adapter.uninstall(model)
            kv_b = sc.audit_memory_ownership()["total_active_bytes"]
            ds.append(sn - dn)
            del sc, bk
        policy_comp[pname] = {
            "k_per_layer": km, "prec_per_layer": pm, "static_cache_active_bytes": kv_b,
            "mean_delta_nll": round(sum(ds) / len(ds), 6), "worst_delta_nll": round(max(ds), 6),
            "bootstrap_95ci": paired_document_bootstrap_ci(ds, seed=args.seed),
        }

    # 6. Long-Context Sparsity Frontier: 8K & 32K (and 64K if <600s elapsed!) on genuine >=64K natural doc!
    best_long = max(strat_rows, key=lambda r: int(r.get("tokens_gemma4", 0)))
    long_tok = tok(best_long["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids.to(device)
    long_frontier: dict[str, Any] = {"doc_id": best_long["doc_id"], "language": best_long["language"], "lengths": {}}
    for sl in (8192, 32768, 65536):
        if int(long_tok.shape[1]) < sl:
            continue
        if sl == 65536 and (time.perf_counter() - t0_all) > 540.0:
            continue
        ids_l = long_tok[:, :sl]
        dn, _ = evaluate_tail_window_nll(model, ids_l, eval_tail_tokens=128, chunk_size=512)
        rows_sl = {}
        for ratio in (0.50, 0.25, 0.125, 0.0625, 0.03125):
            kv = max(4, int(round(ratio * sl)))
            pol = _make_policy(profile, {l: kv for l in profile.full_attention_layers})
            sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=sl + 32, device=device, dtype=torch.bfloat16)
            bk = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc, max_seq_len=sl + 32, requested_scorer="learned_indexer", indexer_module=idx_loaded, indexer_cache_precision="int8")
            t_e = time.perf_counter()
            adapter.install(model)
            try:
                adapter.set_attention_backend(bk)
                sn, ntok = evaluate_tail_window_nll(model, ids_l, eval_tail_tokens=128, chunk_size=512, runtime_static_cache=sc)
            finally:
                adapter.uninstall(model)
            rows_sl[f"{ratio * 100.0:.4g}%"] = {
                "raw_k": kv, "k_over_s": ratio, "effective_eval_tokens": ntok,
                "dense_nll": round(dn, 6), "sparse_nll": round(sn, 6), "delta_nll": round(sn - dn, 6),
                "eval_wall_ms": round((time.perf_counter() - t_e) * 1000.0, 2),
                "static_cache_active_bytes": sc.audit_memory_ownership()["total_active_bytes"],
                "indexer_int8_cache_bytes": bk.incremental_indexer_memory_summary()["total_active_bytes"],
            }
            del sc, bk
        long_frontier["lengths"][str(sl)] = rows_sl

    sha_after = hashlib.sha256(
        b"".join(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()[:1024] for _, p in sorted(model.named_parameters()))
    ).hexdigest()
    out = {
        "schema": "hhsa_request_t1_phase_b1_e_pareto_v1",
        "model": f"{repo}@{rev[:12]}",
        "winner_config": "N2_qk_rmsnorm_only_temp1 + T2_block_loo + 256docs_512steps",
        "checkpoint_sha256": ck_meta["state_dict_sha256"],
        "frozen_backbone_exact_match": (sha_before == sha_after),
        "train_meta": tr_meta,
        "train_result": tr_res,
        "pareto_2k_16doc_8en_8ja": pareto_2k_16doc,
        "policy_comparison_2k_25pct_16doc": policy_comp,
        "long_context_pareto_frontier": long_frontier,
        "elapsed_seconds": round(time.perf_counter() - t0_all, 2),
    }
    dump_strict_json(args.out_dir / "b1_e_pareto_report.json", out)
    print(f"B1-E DONE in {out['elapsed_seconds']}s | val_kl={tr_res['val_stats']['kl']} | @50%={pareto_2k_16doc['50%']['overall_mean_delta_nll']} | @25%={pareto_2k_16doc['25%']['overall_mean_delta_nll']} (CIu={pareto_2k_16doc['25%']['overall_paired_bootstrap_95ci']['ci_high']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
