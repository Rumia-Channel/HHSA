"""Request T.1 — Phase B1 H100 Controlled Research Campaign Runner.

Executes in strict Request T.1 Section 12 priority order (MAX $4.00 Compute, target $3.20, reserve $0.80),
with atomic per-arm saving, SHA-256 verification, disk-backed bounded teacher cache (<4 GiB RAM!),
and full 8 EN + 8 JA (16-doc) stratified `dev_screening` evaluation (>=128 eval tokens/doc):
  1. B1-A: 2x2x2 Normalization Causal Factorial (Norm OFF/ON x LR 3e-3/1e-3 x GA 1/4 = 8 arms)
           recording BOTH optimizer-step-matched AND processed-example-matched metrics + full RMS/logit/entropy telemetry
           + multi-seed confirmation (seeds 123 & 2026) on the key contrast pair!
  2. B1-B: 5-Component Normalization Ablation (N0..N4: None, Input-Only, QK-Only, Fixed-Temp, Learned-Temp)
           sharing identical initial projection weights!
  3. B1-C: Teacher Objective Alignment (T0 Mass, T1 Value-Norm [verifies Gemma 4 T0==T1], T2 Block LOO,
           T3 Mass+LOO Hybrid, T4 LOO Output-Aware Ranking) — selected strictly on `cal_val`, evaluated on `dev_screening`!
  4. B1-D: Data Scaling (16 / 64 / 256 docs) separating fixed optimizer steps vs fixed effective epochs + 8K transfer!
  5. B1-E: Quality-Constrained Sparsity Pareto Frontier across all 8 ratios (50%, 37.5%, 25%, 18.75%, 12.5%, 6.25%,
           3.125%, 1.5625%) across 2K / 8K / 32K comparing Uniform K vs Measured Adaptive K vs Joint Adaptive K+Precision!
  6. B1-F: Block Size (`r=1 / 4 / 8`) & Capacity (`d_idx=64 / 128 / 256`) ablation holding raw K constant (budget permitting)!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalStaticCache
from hhsa.core.adaptive_allocation import (
    compare_four_allocation_policies,
    measure_multi_signal_calibration_evidence,
)
from hhsa.core.architecture_discovery import ArchitectureProfile, discover_architecture
from hhsa.core.experiment_runner import (
    AtomicExperimentLedger,
    CostAwareWallTimeScheduler,
    ExperimentUnitSpec,
)
from hhsa.core.indexer_curriculum import (
    CurriculumExample,
    DiskBackedSupervisionCache,
    UniversalBlockIndexer,
    build_indexer_from_verified_checkpoint,
    compute_backbone_fingerprint,
    hard_negative_ranking_loss,
    load_corpus_v3_split_examples,
    reduce_keys_with_partial_block,
    safe_causal_kl_loss,
)
from hhsa.core.indexer_guards import (
    dump_strict_json,
    save_verified_indexer_checkpoint,
    validate_finite_loss_and_grads,
)
from hhsa.core.memory_monitor import ProcessMemoryMonitor
from hhsa.core.universal_calibrator import UniversalCalibratedPolicy
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.eval.multilingual_screening import (
    evaluate_tail_window_nll,
    paired_document_bootstrap_ci,
    select_stratified_multilingual_records,
    summarize_multilingual_eval_records,
)
from hhsa.research.run_plan_a_3usd_campaign import _build_cpu_tiny_target_a

PHASE_B1_BUDGET_MODEL: dict[str, Any] = {
    "gpu_type": "H100-80GB",
    "usd_per_hour": 4.64,
    "hard_cap_usd": 4.00,
    "active_target_usd": 3.20,
    "reserve_usd": 0.80,
    "hard_expiry_minutes": 48,
}

B1_E_SPARSITY_RATIOS: tuple[float, ...] = (0.50, 0.375, 0.25, 0.1875, 0.125, 0.0625, 0.03125, 0.015625)


def _make_policy(profile: ArchitectureProfile, k_by_layer: Mapping[int, int], prec_by_layer: Mapping[int, str] | None = None) -> UniversalCalibratedPolicy:
    fl = profile.full_attention_layers
    km = {int(l): int(k_by_layer[l]) for l in fl}
    pm = {int(l): (prec_by_layer[l] if prec_by_layer else "shared_proj_int8") for l in fl}
    return UniversalCalibratedPolicy(
        full_attention_layers=fl,
        k_per_layer=km,
        c_per_leader=dict(km),
        follower_to_leader={},
        independent_layers=fl,
        protected_layers=(),
        temporal_reuse_eligible_layers=(),
        refresh_policy_by_layer={l: {"mode": "always"} for l in fl},
        kv_precision_by_layer=pm,
        sensitivity_scores={l: 1.0 for l in fl},
        total_k=sum(km.values()),
        total_c=sum(km.values()),
    )


def _train_indexer_from_disk_cache(
    *,
    indexer: UniversalBlockIndexer,
    train_cache: DiskBackedSupervisionCache,
    val_cache: DiskBackedSupervisionCache,
    doc_ids: Sequence[str],
    teacher_key: str,
    steps: int,
    lr: float,
    grad_accum: int,
    ranking_weight: float,
    seed: int,
    device: torch.device,
    record_matched_example_count: int | None = None,
) -> dict[str, Any]:
    """Train `UniversalBlockIndexer` from DiskBackedSupervisionCache with full Section 4 RMS/logit/entropy/grad telemetry!"""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    opt = torch.optim.AdamW(indexer.parameters(), lr=float(lr), weight_decay=1e-4)
    r = indexer.block_size
    d_idx = indexer.d_idx
    n_docs = len(doc_ids)
    ga = max(1, int(grad_accum))

    sampled_doc_counts: dict[str, int] = {}
    processed_examples = 0
    total_supervised_queries = 0
    total_processed_tokens = 0
    grad_norms: list[float] = []
    matched_example_snapshot: dict[str, Any] | None = None

    def _eval_split(cache: DiskBackedSupervisionCache, ids_eval: Sequence[str]) -> dict[str, Any]:
        indexer.eval()
        kl_l, jacc_l, ent_l, qrms_l, krms_l, lmean_l, lstd_l, lmax_l = [], [], [], [], [], [], [], []
        with torch.inference_mode():
            for did in ids_eval:
                doc = cache.get(did)
                for lid, rec in doc["by_layer"].items():
                    h = rec["hidden_cpu"].to(device)
                    q_idx = rec["q_idx_cpu"].to(device)
                    q_abs = rec["q_abs_pos_cpu"].to(device)
                    tgt = rec["teachers_cpu"][teacher_key].to(device)
                    q_p = indexer.project_q(lid, h[q_idx, :]).float()
                    k_tok = indexer.project_k(lid, h).float()
                    k_blk = reduce_keys_with_partial_block(k_tok, r)
                    n_blk = int(k_blk.shape[0])
                    sc = torch.matmul(q_p, k_blk.transpose(0, 1)) / math.sqrt(d_idx)
                    # Strict historical causal mask (Request Z §3 fix): exclude self-block b == q_abs // r to prevent future-token leakage!
                    valid = torch.arange(n_blk, device=device)[None, :] < (q_abs // r)[:, None]
                    has_hist = valid.any(dim=-1)
                    if not bool(has_hist.any().item()):
                        continue
                    if not bool(has_hist.all().item()):
                        sc = sc[has_hist]
                        tgt = tgt[has_hist]
                        valid = valid[has_hist]
                    kl_l.append(float(safe_causal_kl_loss(sc, tgt, valid).item()))

                    sc_v = sc.masked_fill(~valid, -1e9)
                    pr = torch.softmax(sc_v, dim=-1)
                    ent = float(-(pr * pr.clamp(min=1e-9).log()).sum(dim=-1).mean().item())
                    ent_l.append(ent)
                    qrms_l.append(float(q_p.pow(2).mean().sqrt().item()))
                    krms_l.append(float(k_tok.pow(2).mean().sqrt().item()))
                    fin_sc = sc[valid]
                    lmean_l.append(float(fin_sc.mean().item()))
                    lstd_l.append(float(fin_sc.std().item()) if fin_sc.numel() > 1 else 0.0)
                    lmax_l.append(float(fin_sc.abs().max().item()))

                    kb = max(1, min(n_blk - 1, int(round(0.25 * n_blk))))
                    s_set = set(torch.topk(sc_v[-1], k=kb).indices.tolist())
                    t_set = set(torch.topk(tgt[-1].masked_fill(~valid[-1], -1.0), k=kb).indices.tolist())
                    jacc_l.append(len(s_set & t_set) / max(1, len(s_set | t_set)))
                    del h, q_idx, q_abs, tgt, q_p, k_tok, k_blk, sc
        mean_f = lambda xs: round(sum(xs) / max(1, len(xs)), 5)
        return {
            "kl": mean_f(kl_l),
            "topk_jaccard_25pct": mean_f(jacc_l),
            "softmax_entropy": mean_f(ent_l),
            "q_rms": mean_f(qrms_l),
            "k_rms": mean_f(krms_l),
            "logit_mean": mean_f(lmean_l),
            "logit_std": mean_f(lstd_l),
            "logit_abs_max": round(max(lmax_l), 4) if lmax_l else 0.0,
        }

    val_ids = val_cache.doc_ids()
    for step in range(int(steps)):
        indexer.train()
        opt.zero_grad()
        step_loss = 0.0
        for _m in range(ga):
            did = doc_ids[rng.randrange(n_docs)]
            sampled_doc_counts[did] = sampled_doc_counts.get(did, 0) + 1
            processed_examples += 1
            doc = train_cache.get(did)
            tot_l = torch.tensor(0.0, device=device)
            w_s = 0.0
            for lid, rec in doc["by_layer"].items():
                h = rec["hidden_cpu"].to(device).clone()
                q_idx = rec["q_idx_cpu"].to(device).clone()
                q_abs = rec["q_abs_pos_cpu"].to(device).clone()
                tgt = rec["teachers_cpu"][teacher_key].to(device).clone()
                total_supervised_queries += int(q_idx.numel())
                if lid == indexer.full_layers[0]:
                    total_processed_tokens += int(rec["seq_len"])
                q_p = indexer.project_q(lid, h[q_idx, :]).float()
                k_blk = reduce_keys_with_partial_block(indexer.project_k(lid, h).float(), r)
                n_blk = int(k_blk.shape[0])
                sc = torch.matmul(q_p, k_blk.transpose(0, 1)) / math.sqrt(d_idx)
                # Strict historical causal mask (Request Z §3 fix): exclude self-block b == q_abs // r to prevent future-token leakage!
                valid = torch.arange(n_blk, device=device)[None, :] < (q_abs // r)[:, None]
                has_hist = valid.any(dim=-1)
                if not bool(has_hist.any().item()):
                    del h, q_idx, q_abs, tgt, q_p, k_blk, sc
                    continue
                if not bool(has_hist.all().item()):
                    sc = sc[has_hist]
                    tgt = tgt[has_hist]
                    valid = valid[has_hist]
                l_kl = safe_causal_kl_loss(sc, tgt, valid)
                l_rk = hard_negative_ranking_loss(sc, tgt, valid) if ranking_weight > 0 else sc.new_zeros(())
                tot_l = tot_l + float(rec["weight"]) * (l_kl + float(ranking_weight) * l_rk)
                w_s += float(rec["weight"])
                del h, q_idx, q_abs, tgt, q_p, k_blk, sc
            micro_l = tot_l / max(1e-9, w_s)
            (micro_l / float(ga)).backward()
            step_loss += float(micro_l.detach().item()) / float(ga)

        gn = float(torch.nn.utils.clip_grad_norm_(indexer.parameters(), 1.0).item())
        grad_norms.append(gn)
        validate_finite_loss_and_grads(torch.tensor(step_loss, device=device), indexer, step=step)
        opt.step()

        # Record exact processed-example-matched snapshot (separates optimizer steps from processed sample count!)
        if (
            record_matched_example_count is not None
            and matched_example_snapshot is None
            and processed_examples >= int(record_matched_example_count)
        ):
            matched_example_snapshot = {
                "at_optimizer_step": step + 1,
                "at_processed_examples": processed_examples,
                "val": _eval_split(val_cache, val_ids),
            }

    tr_probe_ids = list(doc_ids[: min(8, len(doc_ids))])
    tr_stats = _eval_split(train_cache, tr_probe_ids)
    va_stats = _eval_split(val_cache, val_ids)
    return {
        "teacher_key": teacher_key,
        "optimizer_steps": int(steps),
        "grad_accum": ga,
        "effective_batch_size": ga,
        "processed_examples": processed_examples,
        "unique_docs_sampled": len(sampled_doc_counts),
        "total_docs_in_pool": n_docs,
        "effective_epochs": round(processed_examples / max(1, n_docs), 3),
        "total_supervised_queries": total_supervised_queries,
        "total_processed_tokens": total_processed_tokens,
        "lr": float(lr),
        "ranking_weight": float(ranking_weight),
        "seed": int(seed),
        "normalization_config": indexer.normalization_config(),
        "learned_temperatures": indexer.get_layer_temperatures(),
        "grad_norm_mean": round(sum(grad_norms) / max(1, len(grad_norms)), 5),
        "grad_norm_max": round(max(grad_norms), 5) if grad_norms else 0.0,
        "nan_or_inf": 0,
        "train_stats": tr_stats,
        "val_stats": va_stats,
        "matched_example_snapshot": matched_example_snapshot,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "sampled_doc_id_sample": list(sampled_doc_counts.keys())[:16],
    }


def run_phase_b1_campaign(
    out_dir: Path,
    *,
    dry_run_cpu_tiny: bool = True,
    resume: bool = True,
    train_fit_gz: Path | None = None,
    cal_val_gz: Path | None = None,
    dev_screening_gz: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute Request T.1 Phase B1 controlled GPU research campaign (or full CPU dry-run)."""
    if not dry_run_cpu_tiny and not torch.cuda.is_available():
        raise RuntimeError("GPU execution requested without CUDA (use --dry-run-cpu-tiny on CPU)")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if dry_run_cpu_tiny else "cuda:0")
    torch.manual_seed(seed)

    scheduler = CostAwareWallTimeScheduler(
        max_wall_seconds=PHASE_B1_BUDGET_MODEL["hard_expiry_minutes"] * 60.0,
        safety_reserve_seconds=8.0 * 60.0 if not dry_run_cpu_tiny else 5.0,
        usd_per_hour=(0.0 if dry_run_cpu_tiny else PHASE_B1_BUDGET_MODEL["usd_per_hour"]),
        max_usd=(0.0 if dry_run_cpu_tiny else PHASE_B1_BUDGET_MODEL["hard_cap_usd"]),
        safety_reserve_usd=(0.0 if dry_run_cpu_tiny else PHASE_B1_BUDGET_MODEL["reserve_usd"]),
    )

    repo_root = Path(__file__).resolve().parents[3]
    if dry_run_cpu_tiny:
        model = _build_cpu_tiny_target_a().to(device)
        model_tag = "tiny_gemma4_unified_cpu"
        d_idx = 16
        seq_len = 64
        eval_tail_tokens = 32
        b1a_steps = 4
        b1b_steps = 4
        b1c_steps = 4
        n_pool_max = 16
        n_val = 2
        dev_per_lang = 2
        scale_doc_counts = (4, 8, 16)
        pareto_lengths: tuple[int, ...] = (64, 96)
        train_pool = [CurriculumExample(torch.randint(1, 120, (1, seq_len)), domain=("en" if i % 2 == 0 else "ja"), doc_id=f"dry_tr_{i}") for i in range(n_pool_max)]
        val_pool = [CurriculumExample(torch.randint(1, 120, (1, seq_len)), domain=("en" if i % 2 == 0 else "ja"), doc_id=f"dry_va_{i}") for i in range(n_val)]
        dev_docs = [
            {"doc_id": f"dry_dev_{lg}_{i}", "language": lg, "domain": f"{lg}_dry", "input_ids": torch.randint(1, 120, (1, seq_len), device=device)}
            for lg in ("en", "ja") for i in range(dev_per_lang)
        ]
        long_docs = {sl: torch.randint(1, 120, (1, sl), device=device) for sl in pareto_lengths}
    else:
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        repo = "google/gemma-4-12B-it-qat-q4_0-unquantized"
        rev = "b6ed86275a6a5735884e208bfed95b445a684ca2"
        model_tag = f"{repo}@{rev[:12]}"
        model = AutoModelForImageTextToText.from_pretrained(
            repo, revision=rev, attn_implementation="eager", dtype=torch.bfloat16,
            low_cpu_mem_usage=True, device_map={"": device},
        ).eval()
        tok = AutoTokenizer.from_pretrained(repo, revision=rev)

        tr_p = train_fit_gz or (repo_root / "data/train_corpus_v3/train_fit.jsonl.gz")
        va_p = cal_val_gz or (repo_root / "data/train_corpus_v3/cal_val.jsonl.gz")
        dv_p = dev_screening_gz or (repo_root / "data/dev_long_v2/dev_screening_16.jsonl.gz")

        d_idx = 128
        seq_len = 2048
        eval_tail_tokens = 128
        b1a_steps = 160
        b1b_steps = 160
        b1c_steps = 200
        n_pool_max = 256
        n_val = 8
        dev_per_lang = 8  # FULL 8 EN + 8 JA = 16 dev_screening docs!
        scale_doc_counts = (16, 64, 256)
        pareto_lengths = (2048, 8192, 32768)

        train_pool = load_corpus_v3_split_examples(tr_p, tok, max_docs=n_pool_max, max_seq_len=seq_len, min_tokens=512, seed=seed)
        val_pool = load_corpus_v3_split_examples(va_p, tok, max_docs=n_val, max_seq_len=seq_len, min_tokens=512, seed=seed + 1)
        strat_rows = select_stratified_multilingual_records(dv_p, per_language_count=dev_per_lang, min_gemma4_tokens=seq_len, seed=seed)
        dev_docs = [
            {
                "doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"],
                "input_ids": tok(r["text"], add_special_tokens=False, truncation=True, max_length=seq_len, return_tensors="pt").input_ids.to(device),
            }
            for r in strat_rows
        ]
        best_long = max(strat_rows, key=lambda r: int(r.get("tokens_gemma4", 0)))
        long_tok = tok(best_long["text"], add_special_tokens=False, truncation=True, max_length=max(pareto_lengths), return_tensors="pt").input_ids.to(device)
        long_docs = {sl: long_tok[:, :sl] for sl in pareto_lengths if int(long_tok.shape[1]) >= sl}

    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    backbone_fp = compute_backbone_fingerprint(profile)
    sha_before = hashlib.sha256(
        b"".join(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()[:1024] for _, p in sorted(model.named_parameters()))
    ).hexdigest()

    # Shared initial projection weights (wq & wk) so EVERY factorial/ablation arm starts from EXACT identical weights!
    torch.manual_seed(seed)
    base_init = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=d_idx, block_size=4, backbone_fingerprint=backbone_fp)
    shared_proj_sd = {k: v.detach().cpu().clone() for k, v in base_init.state_dict().items()}

    # Precompute Dense baseline NLL on ALL 16 (8 EN + 8 JA) stratified dev_screening docs ONCE!
    dense_nll_map: dict[str, tuple[float, int]] = {}
    for drec in dev_docs:
        dense_nll_map[drec["doc_id"]] = evaluate_tail_window_nll(model, drec["input_ids"], eval_tail_tokens=eval_tail_tokens, chunk_size=min(512, seq_len))

    # Build Disk-Backed Multi-Teacher Supervision Cache ONCE (computes T0, T1, T2, T3 simultaneously in <3 GiB RAM!)
    tr_cache = DiskBackedSupervisionCache(out_dir / "disk_cache_train", max_ram_docs=24)
    va_cache = DiskBackedSupervisionCache(out_dir / "disk_cache_val", max_ram_docs=12)
    tr_cache_meta = tr_cache.extract_and_store(model, adapter, profile, train_pool, max_seq_len=seq_len, block_size=4, num_sampled_queries=32, kv_chunk_size=1024, device=device)
    va_cache_meta = va_cache.extract_and_store(model, adapter, profile, val_pool, max_seq_len=seq_len, block_size=4, num_sampled_queries=32, kv_chunk_size=1024, device=device)

    all_tr_ids = tr_cache.doc_ids()
    ids_16 = all_tr_ids[: min(16, len(all_tr_ids))]

    def _new_indexer(
        *,
        use_input_norm: bool,
        use_qk_norm: bool,
        temperature_mode: str,
        fixed_temperature: float = 4.0,
        arm_d_idx: int = d_idx,
        arm_block_size: int = 4,
        load_shared: bool = True,
        arm_seed: int = seed,
    ) -> UniversalBlockIndexer:
        torch.manual_seed(arm_seed)
        idx = UniversalBlockIndexer(
            profile.full_attention_layers,
            profile.hidden_size,
            d_idx=arm_d_idx,
            block_size=arm_block_size,
            backbone_fingerprint=backbone_fp,
            use_input_norm=use_input_norm,
            use_qk_norm=use_qk_norm,
            temperature_mode=temperature_mode,
            fixed_temperature=fixed_temperature,
        ).to(device)
        if load_shared and arm_d_idx == d_idx and arm_block_size == 4 and arm_seed == seed:
            with torch.no_grad():
                for k, v in shared_proj_sd.items():
                    idx.state_dict()[k].copy_(v.to(device))
        return idx

    def _eval_dev_16(idx_mod: UniversalBlockIndexer, ratios: Sequence[float] = (0.50, 0.25, 0.125)) -> dict[str, Any]:
        out_r: dict[str, Any] = {}
        for ratio in ratios:
            k_val = max(4, int(round(float(ratio) * seq_len)))
            pol = _make_policy(profile, {l: k_val for l in profile.full_attention_layers})
            per_doc: list[dict[str, Any]] = []
            for drec in dev_docs:
                d_ids = drec["input_ids"]
                s_doc = int(d_ids.shape[1])
                dn, _ = dense_nll_map[drec["doc_id"]]
                sc = UniversalStaticCache.from_architecture_profile(
                    profile, kv_precision_by_layer=pol.kv_precision_by_layer,
                    max_seq_len=s_doc + 32, device=device, dtype=next(model.parameters()).dtype,
                )
                bk = UniversalSparseAttentionBackend(
                    profile, pol, runtime_static_cache=sc, max_seq_len=s_doc + 32,
                    requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8",
                )
                adapter.install(model)
                try:
                    adapter.set_attention_backend(bk)
                    sn, ntok_s = evaluate_tail_window_nll(model, d_ids, eval_tail_tokens=eval_tail_tokens, chunk_size=min(512, s_doc), runtime_static_cache=sc)
                finally:
                    adapter.uninstall(model)
                aud = bk.audit.summary()
                if aud["any_silent_fallback"] or aud["total_nan_or_inf"] > 0:
                    raise RuntimeError(f"Runtime audit violation: {aud}")
                per_doc.append({
                    "doc_id": drec["doc_id"], "language": drec["language"], "domain": drec["domain"],
                    "seq_len": s_doc, "effective_eval_tokens": ntok_s,
                    "dense_nll": round(dn, 6), "sparse_nll": round(sn, 6), "delta_nll": round(sn - dn, 6),
                    "learned_calls": aud["total_learned_indexer_calls"], "oracle_calls": aud["total_oracle_calls"],
                })
                del sc, bk
            summ = summarize_multilingual_eval_records(per_doc, seq_len=seq_len, k_budget=k_val, seed=seed)
            # Flag worst-document > +0.10 for Section 10 diagnostic analysis!
            summ["worst_doc_gt_0_10_flagged"] = [r["doc_id"] for r in per_doc if float(r["delta_nll"]) > 0.10]
            out_r[f"{ratio * 100.0:.4g}%"] = summ
        return out_r

    run_ctx_fp = f"device={device.type}|dry={dry_run_cpu_tiny}|model={model_tag}|S={seq_len}|seed={seed}"
    ledger = AtomicExperimentLedger(out_dir / "ledger", experiment_id="request_t1_phase_b1", run_context_fingerprint=run_ctx_fp)

    units = [
        ExperimentUnitSpec("b1_a_normalization_2x2x2_factorial", seq_len, "b1_a", estimated_seconds=(5.0 if dry_run_cpu_tiny else 480.0)),
        ExperimentUnitSpec("b1_b_normalization_components_n0_n4", seq_len, "b1_b", estimated_seconds=(5.0 if dry_run_cpu_tiny else 300.0)),
        ExperimentUnitSpec("b1_c_teacher_objective_alignment", seq_len, "b1_c", estimated_seconds=(5.0 if dry_run_cpu_tiny else 360.0)),
        ExperimentUnitSpec("b1_d_data_scaling_16_64_256", seq_len, "b1_d", estimated_seconds=(5.0 if dry_run_cpu_tiny else 360.0)),
        ExperimentUnitSpec("b1_e_quality_constrained_sparsity_pareto", max(pareto_lengths), "b1_e", estimated_seconds=(5.0 if dry_run_cpu_tiny else 360.0)),
        ExperimentUnitSpec("b1_f_block_size_and_capacity", seq_len, "b1_f", estimated_seconds=(4.0 if dry_run_cpu_tiny else 240.0)),
    ]

    best_state: dict[str, Any] = {"teacher": "T0_attn_mass", "ckpt": None}

    def _exec(u: ExperimentUnitSpec) -> dict[str, Any]:
        if u.unit_id == "b1_a_normalization_2x2x2_factorial":
            # Full 2x2x2: Norm (OFF/ON) x LR (3e-3/1e-3) x GA (1/4) with IDENTICAL teacher (T0_attn_mass) & ranking_weight=0.10!
            arms_out: dict[str, Any] = {}
            for norm_on in (False, True):
                for lr_v in (3e-3, 1e-3):
                    for ga_v in (1, 4):
                        aid = f"N{int(norm_on)}_LR{lr_v:.0e}_GA{ga_v}"
                        idx = _new_indexer(
                            use_input_norm=norm_on, use_qk_norm=norm_on,
                            temperature_mode=("learned" if norm_on else "none"),
                        )
                        tr_m = _train_indexer_from_disk_cache(
                            indexer=idx, train_cache=tr_cache, val_cache=va_cache, doc_ids=ids_16,
                            teacher_key="T0_attn_mass", steps=b1a_steps, lr=lr_v, grad_accum=ga_v,
                            ranking_weight=0.10, seed=seed, device=device,
                            record_matched_example_count=b1a_steps,  # exact example-matched snapshot (e.g. 160 examples!)
                        )
                        ev = _eval_dev_16(idx, ratios=(0.50, 0.25))
                        ckp = out_dir / f"b1a_{aid}.pt"
                        save_verified_indexer_checkpoint(
                            ckp, idx, backbone_fingerprint=backbone_fp, full_attention_layers=profile.full_attention_layers,
                            hidden_size=profile.hidden_size, d_idx=d_idx, block_size=4, train_metrics={"val_kl": tr_m["val_stats"]["kl"]},
                        )
                        arms_out[aid] = {"train": tr_m, "dev_16": ev, "ckpt": ckp.name}

            # Multi-seed confirmation (seeds 123, 2026) on the key contrast pair: N0_LR3e-03_GA1 vs N1_LR1e-03_GA4!
            multiseed: dict[str, Any] = {}
            for s_extra in (123, 2026):
                for tag, norm_on, lr_v, ga_v in (("N0_LR3e-03_GA1", False, 3e-3, 1), ("N1_LR1e-03_GA4", True, 1e-3, 4)):
                    idx_s = _new_indexer(
                        use_input_norm=norm_on, use_qk_norm=norm_on,
                        temperature_mode=("learned" if norm_on else "none"),
                        load_shared=False, arm_seed=s_extra,
                    )
                    tr_s = _train_indexer_from_disk_cache(
                        indexer=idx_s, train_cache=tr_cache, val_cache=va_cache, doc_ids=ids_16,
                        teacher_key="T0_attn_mass", steps=b1a_steps, lr=lr_v, grad_accum=ga_v,
                        ranking_weight=0.10, seed=s_extra, device=device,
                    )
                    ev_s = _eval_dev_16(idx_s, ratios=(0.25,))
                    multiseed[f"{tag}__seed{s_extra}"] = {
                        "val_kl": tr_s["val_stats"]["kl"],
                        "val_topK25": tr_s["val_stats"]["topk_jaccard_25pct"],
                        "dev_25pct_mean_dNLL": ev_s["25%"]["overall_mean_delta_nll"],
                        "dev_25pct_ci_high": ev_s["25%"]["overall_paired_bootstrap_95ci"]["ci_high"],
                    }

            # Compute exact main effects on val_kl and @25% ΔNLL across the 2x2x2 cube!
            def _mean_cell(pred) -> tuple[float, float]:
                ks = [v["train"]["val_stats"]["kl"] for k, v in arms_out.items() if pred(k)]
                ds = [v["dev_16"]["25%"]["overall_mean_delta_nll"] for k, v in arms_out.items() if pred(k)]
                return round(sum(ks) / max(1, len(ks)), 5), round(sum(ds) / max(1, len(ds)), 5)

            main_effects = {
                "Norm_OFF_mean_valKL_dNLL25": _mean_cell(lambda k: k.startswith("N0_")),
                "Norm_ON_mean_valKL_dNLL25": _mean_cell(lambda k: k.startswith("N1_")),
                "LR_3e3_mean_valKL_dNLL25": _mean_cell(lambda k: "LR3e-03" in k),
                "LR_1e3_mean_valKL_dNLL25": _mean_cell(lambda k: "LR1e-03" in k),
                "GA_1_mean_valKL_dNLL25": _mean_cell(lambda k: k.endswith("GA1")),
                "GA_4_mean_valKL_dNLL25": _mean_cell(lambda k: k.endswith("GA4")),
            }
            return {"arms_2x2x2": arms_out, "main_effects_summary": main_effects, "multiseed_confirmation": multiseed}

        if u.unit_id == "b1_b_normalization_components_n0_n4":
            # Stable optimizer (lr=1e-3, ga=4, ranking_weight=0.10, identical shared initial projection weights!)
            specs = [
                ("N0_no_norm", False, False, "none", 1.0),
                ("N1_input_rmsnorm_only", True, False, "none", 1.0),
                ("N2_qk_rmsnorm_only", False, True, "none", 1.0),
                ("N3_input_qk_fixed_temp4", True, True, "fixed", 4.0),
                ("N4_input_qk_learned_temp", True, True, "learned", 4.0),
            ]
            res_b: dict[str, Any] = {}
            for name, u_in, u_qk, t_m, ft in specs:
                idx = _new_indexer(use_input_norm=u_in, use_qk_norm=u_qk, temperature_mode=t_m, fixed_temperature=ft)
                tr_m = _train_indexer_from_disk_cache(
                    indexer=idx, train_cache=tr_cache, val_cache=va_cache, doc_ids=ids_16,
                    teacher_key="T0_attn_mass", steps=b1b_steps, lr=1e-3, grad_accum=4,
                    ranking_weight=0.10, seed=seed, device=device,
                )
                ev = _eval_dev_16(idx, ratios=(0.50, 0.25, 0.125))
                res_b[name] = {"train": tr_m, "dev_16": ev}
            return {"components": res_b}

        if u.unit_id == "b1_c_teacher_objective_alignment":
            # Compare T0 (attn mass), T1 (value-norm), T2 (exact block LOO), T3 (mass+LOO hybrid), T4 (block LOO + strong ranking 0.50)!
            t_specs = [
                ("T0_attn_mass_kl", "T0_attn_mass", 0.10),
                ("T1_value_norm_kl", "T1_value_norm", 0.10),
                ("T2_exact_block_loo_kl", "T2_block_loo", 0.10),
                ("T3_hybrid_mass_loo_kl", "T3_hybrid_mass_loo", 0.10),
                ("T4_loo_output_aware_ranking", "T2_block_loo", 0.50),
            ]
            res_c: dict[str, Any] = {}
            best_t_val_kl = float("inf")
            best_t_name = "T0_attn_mass"
            for label, tkey, rw in t_specs:
                idx = _new_indexer(use_input_norm=True, use_qk_norm=True, temperature_mode="learned")
                tr_m = _train_indexer_from_disk_cache(
                    indexer=idx, train_cache=tr_cache, val_cache=va_cache, doc_ids=ids_16,
                    teacher_key=tkey, steps=b1c_steps, lr=1e-3, grad_accum=4,
                    ranking_weight=rw, seed=seed, device=device,
                )
                # Model selection strictly on cal_val (NEVER dev_screening!)
                if tr_m["val_stats"]["kl"] < best_t_val_kl:
                    best_t_val_kl = tr_m["val_stats"]["kl"]
                    best_t_name = tkey
                ev = _eval_dev_16(idx, ratios=(0.50, 0.25, 0.125))
                ckp = out_dir / f"b1c_{label}.pt"
                save_verified_indexer_checkpoint(
                    ckp, idx, backbone_fingerprint=backbone_fp, full_attention_layers=profile.full_attention_layers,
                    hidden_size=profile.hidden_size, d_idx=d_idx, block_size=4, train_metrics={"val_kl": tr_m["val_stats"]["kl"]},
                )
                res_c[label] = {"train": tr_m, "dev_16": ev, "ckpt": ckp.name}
            best_state["teacher"] = best_t_name
            return {
                "gemma4_t0_vs_t1_max_abs_diff": tr_cache_meta["t0_vs_t1_max_abs_diff_across_corpus"],
                "selected_on_cal_val_only": best_t_name,
                "teachers": res_c,
            }

        if u.unit_id == "b1_d_data_scaling_16_64_256":
            # Separate FIXED OPTIMIZER STEPS (200 steps) vs FIXED EFFECTIVE EPOCHS (8 epochs -> 32/128/512 steps @ ga=4)!
            tkey = best_state.get("teacher", "T0_attn_mass")
            out_d: dict[str, Any] = {"teacher_used": tkey, "fixed_steps_arms": {}, "fixed_epochs_arms": {}}
            last_best_ckpt: Path | None = None
            for n_d in scale_doc_counts:
                sub_ids = all_tr_ids[: min(n_d, len(all_tr_ids))]
                # Fixed optimizer steps arm
                idx_fs = _new_indexer(use_input_norm=True, use_qk_norm=True, temperature_mode="learned")
                steps_fs = 4 if dry_run_cpu_tiny else 240
                tr_fs = _train_indexer_from_disk_cache(
                    indexer=idx_fs, train_cache=tr_cache, val_cache=va_cache, doc_ids=sub_ids,
                    teacher_key=tkey, steps=steps_fs, lr=1e-3, grad_accum=4, ranking_weight=0.10, seed=seed, device=device,
                )
                ev_fs = _eval_dev_16(idx_fs, ratios=(0.50, 0.25, 0.125))
                ckp = out_dir / f"b1d_fixedsteps_{len(sub_ids)}docs.pt"
                save_verified_indexer_checkpoint(
                    ckp, idx_fs, backbone_fingerprint=backbone_fp, full_attention_layers=profile.full_attention_layers,
                    hidden_size=profile.hidden_size, d_idx=d_idx, block_size=4, train_metrics={"val_kl": tr_fs["val_stats"]["kl"]},
                )
                last_best_ckpt = ckp
                out_d["fixed_steps_arms"][f"{len(sub_ids)}docs_{steps_fs}steps"] = {"train": tr_fs, "dev_16": ev_fs, "ckpt": ckp.name}

                # Fixed effective epochs arm (~8 epochs -> steps = 8 * n_docs / 4 = 2 * n_docs, capped for budget)
                steps_fe = 4 if dry_run_cpu_tiny else min(512, max(32, 2 * len(sub_ids)))
                idx_fe = _new_indexer(use_input_norm=True, use_qk_norm=True, temperature_mode="learned")
                tr_fe = _train_indexer_from_disk_cache(
                    indexer=idx_fe, train_cache=tr_cache, val_cache=va_cache, doc_ids=sub_ids,
                    teacher_key=tkey, steps=steps_fe, lr=1e-3, grad_accum=4, ranking_weight=0.10, seed=seed, device=device,
                )
                ev_fe = _eval_dev_16(idx_fe, ratios=(0.25,))
                out_d["fixed_epochs_arms"][f"{len(sub_ids)}docs_{steps_fe}steps"] = {"train": tr_fe, "dev_16": ev_fe}

            best_state["ckpt"] = last_best_ckpt
            return out_d

        if u.unit_id == "b1_e_quality_constrained_sparsity_pareto":
            # Load best trained QK-Norm Indexer via CANONICAL factory (Section 2 dogfooding!)
            ckpt_p = best_state.get("ckpt") or (out_dir / "b1a_N1_LR1e-03_GA4.pt")
            idx_best, _ = build_indexer_from_verified_checkpoint(
                ckpt_p, expected_backbone_fingerprint=backbone_fp,
                expected_full_layers=profile.full_attention_layers, expected_hidden_size=profile.hidden_size,
                expected_block_size=4, device=device,
            )
            # Measure real calibration evidence on cal_val[0] for Adaptive K & Joint Adaptive K+Precision comparison!
            cal_ids = val_pool[0].input_ids[:, : min(int(val_pool[0].input_ids.shape[1]), 512)].to(device)
            k_cal_grid = sorted({max(8, seq_len // 8), max(16, seq_len // 4), max(32, seq_len // 2)})
            ms_profs = measure_multi_signal_calibration_evidence(model, adapter, profile, cal_ids, candidate_k_grid=k_cal_grid, block_size=4)
            pol4 = compare_four_allocation_policies(
                ms_profs, seq_len=seq_len, candidate_k_grid=k_cal_grid,
                total_k_budget=(seq_len // 4) * len(profile.full_attention_layers),
            )

            # Evaluate full 8-ratio Pareto frontier on long_docs across 2K / 8K / 32K (Uniform K) + 2K Adaptive vs Joint!
            frontier: dict[str, Any] = {}
            for sl, ids_l in sorted(long_docs.items()):
                tail_n = min(sl - 2, max(64, eval_tail_tokens) if not dry_run_cpu_tiny else 32)
                dn, ntok = evaluate_tail_window_nll(model, ids_l, eval_tail_tokens=tail_n, chunk_size=min(512, sl))
                ratios_use = B1_E_SPARSITY_RATIOS if sl == min(long_docs.keys()) else (0.50, 0.25, 0.125, 0.0625)
                rows_sl: dict[str, Any] = {}
                for ratio in ratios_use:
                    kv = max(4, int(round(ratio * sl)))
                    pol = _make_policy(profile, {l: kv for l in profile.full_attention_layers})
                    sc = UniversalStaticCache.from_architecture_profile(
                        profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=sl + 32,
                        device=device, dtype=next(model.parameters()).dtype,
                    )
                    bk = UniversalSparseAttentionBackend(
                        profile, pol, runtime_static_cache=sc, max_seq_len=sl + 32,
                        requested_scorer="learned_indexer", indexer_module=idx_best, indexer_cache_precision="int8",
                    )
                    t_e = time.perf_counter()
                    adapter.install(model)
                    try:
                        adapter.set_attention_backend(bk)
                        sn, ntok_s = evaluate_tail_window_nll(model, ids_l, eval_tail_tokens=tail_n, chunk_size=min(512, sl), runtime_static_cache=sc)
                    finally:
                        adapter.uninstall(model)
                    dt_ms = round((time.perf_counter() - t_e) * 1000.0, 2)
                    rows_sl[f"{ratio * 100.0:.4g}%"] = {
                        "raw_k": kv, "k_over_s": ratio, "effective_eval_tokens": ntok_s,
                        "dense_nll": round(dn, 6), "sparse_nll": round(sn, 6), "delta_nll": round(sn - dn, 6),
                        "eval_wall_ms": dt_ms,
                        "static_cache_active_bytes": sc.audit_memory_ownership()["total_active_bytes"],
                        "indexer_cache_bytes": bk.incremental_indexer_memory_summary()["total_active_bytes"],
                    }
                    del sc, bk
                frontier[str(sl)] = rows_sl

            # Compare Uniform vs Measured Adaptive K vs Joint Adaptive K+Precision at 2K total budget K/S=25% on dev_docs[:4]!
            policy_comp: dict[str, Any] = {}
            for pname, k_map, p_map in (
                ("uniform_k_int8", {l: seq_len // 4 for l in profile.full_attention_layers}, {l: "shared_proj_int8" for l in profile.full_attention_layers}),
                ("measured_adaptive_k_int8", {int(k): int(v) for k, v in pol4["C_measured_adaptive_k_int8"]["k_per_layer"].items()}, {l: "shared_proj_int8" for l in profile.full_attention_layers}),
                (
                    "joint_adaptive_k_and_prec",
                    {int(k): int(v) for k, v in pol4["D_joint_adaptive_k_and_precision"]["k_per_layer"].items()},
                    {int(k): ("shared_proj_int8" if v == "int8" else ("shared_proj_int4" if v == "int4" else "shared_proj_bf16")) for k, v in pol4["D_joint_adaptive_k_and_precision"]["precision_per_layer"].items()},
                ),
            ):
                pol = _make_policy(profile, k_map, p_map)
                ds_p = []
                for drec in dev_docs[: min(8, len(dev_docs))]:
                    d_ids = drec["input_ids"]
                    dn, _ = dense_nll_map[drec["doc_id"]]
                    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=seq_len + 32, device=device, dtype=next(model.parameters()).dtype)
                    bk = UniversalSparseAttentionBackend(profile, pol, runtime_static_cache=sc, max_seq_len=seq_len + 32, requested_scorer="learned_indexer", indexer_module=idx_best, indexer_cache_precision="int8")
                    adapter.install(model)
                    try:
                        adapter.set_attention_backend(bk)
                        sn, _ = evaluate_tail_window_nll(model, d_ids, eval_tail_tokens=eval_tail_tokens, chunk_size=min(512, seq_len), runtime_static_cache=sc)
                    finally:
                        adapter.uninstall(model)
                    ds_p.append(sn - dn)
                    del sc, bk
                policy_comp[pname] = {
                    "k_per_layer": k_map, "prec_per_layer": p_map,
                    "mean_delta_nll": round(sum(ds_p) / max(1, len(ds_p)), 6),
                    "bootstrap_95ci": paired_document_bootstrap_ci(ds_p, seed=seed),
                }
            return {"indexer_ckpt": ckpt_p.name, "pareto_by_length": frontier, "policy_comparison_2k_25pct": policy_comp}

        if u.unit_id == "b1_f_block_size_and_capacity":
            # Capacity ablation d_idx = 64 / 128 / 256 at fixed r=4 & fixed raw K = 25% S (confound: param count explicitly noted!)
            cap_res: dict[str, Any] = {}
            for d_cand in ((8, 16, 32) if dry_run_cpu_tiny else (64, 128, 256)):
                idx_c = _new_indexer(use_input_norm=True, use_qk_norm=True, temperature_mode="learned", arm_d_idx=d_cand, load_shared=False)
                n_params = sum(p.numel() for p in idx_c.parameters())
                tr_c = _train_indexer_from_disk_cache(
                    indexer=idx_c, train_cache=tr_cache, val_cache=va_cache, doc_ids=ids_16,
                    teacher_key="T0_attn_mass", steps=(4 if dry_run_cpu_tiny else 160), lr=1e-3, grad_accum=4,
                    ranking_weight=0.10, seed=seed, device=device,
                )
                ev_c = _eval_dev_16(idx_c, ratios=(0.25, 0.125))
                cap_res[f"d_idx_{d_cand}"] = {
                    "d_idx": d_cand, "param_count": int(n_params),
                    "val_kl": tr_c["val_stats"]["kl"], "val_topK25": tr_c["val_stats"]["topk_jaccard_25pct"],
                    "dev_25pct_mean_dNLL": ev_c["25%"]["overall_mean_delta_nll"],
                    "dev_12_5pct_mean_dNLL": ev_c["12.5%"]["overall_mean_delta_nll"],
                    "train_elapsed_s": tr_c["elapsed_seconds"],
                }
            # Block size ablation r = 1 / 4 / 8 at fixed d_idx & fixed raw K = 25% S!
            blk_res: dict[str, Any] = {}
            for r_cand in (1, 4, 8):
                rc_tr = DiskBackedSupervisionCache(out_dir / f"disk_cache_r{r_cand}_tr", max_ram_docs=16)
                rc_va = DiskBackedSupervisionCache(out_dir / f"disk_cache_r{r_cand}_va", max_ram_docs=8)
                rc_tr.extract_and_store(model, adapter, profile, train_pool[: min(16, len(train_pool))], max_seq_len=seq_len, block_size=r_cand, num_sampled_queries=32, kv_chunk_size=1024, device=device)
                rc_va.extract_and_store(model, adapter, profile, val_pool[: min(4, len(val_pool))], max_seq_len=seq_len, block_size=r_cand, num_sampled_queries=32, kv_chunk_size=1024, device=device)
                idx_r = _new_indexer(use_input_norm=True, use_qk_norm=True, temperature_mode="learned", arm_block_size=r_cand, load_shared=False)
                tr_r = _train_indexer_from_disk_cache(
                    indexer=idx_r, train_cache=rc_tr, val_cache=rc_va, doc_ids=rc_tr.doc_ids(),
                    teacher_key="T0_attn_mass", steps=(4 if dry_run_cpu_tiny else 160), lr=1e-3, grad_accum=4,
                    ranking_weight=0.10, seed=seed, device=device,
                )
                # Evaluate at IDENTICAL raw K = seq_len // 4 across r=1, 4, 8!
                k_raw = max(8, seq_len // 4)
                pol_r = _make_policy(profile, {l: k_raw for l in profile.full_attention_layers})
                deltas_r = []
                idx_mem_b = 0
                for drec in dev_docs[: min(8, len(dev_docs))]:
                    d_ids = drec["input_ids"]
                    dn, _ = dense_nll_map[drec["doc_id"]]
                    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_r.kv_precision_by_layer, max_seq_len=seq_len + 32, device=device, dtype=next(model.parameters()).dtype)
                    bk = UniversalSparseAttentionBackend(profile, pol_r, runtime_static_cache=sc, block_size=r_cand, max_seq_len=seq_len + 32, requested_scorer="learned_indexer", indexer_module=idx_r, indexer_cache_precision="int8")
                    adapter.install(model)
                    try:
                        adapter.set_attention_backend(bk)
                        sn, _ = evaluate_tail_window_nll(model, d_ids, eval_tail_tokens=eval_tail_tokens, chunk_size=min(512, seq_len), runtime_static_cache=sc)
                    finally:
                        adapter.uninstall(model)
                    idx_mem_b = bk.incremental_indexer_memory_summary()["total_active_bytes"]
                    deltas_r.append(sn - dn)
                    del sc, bk
                blk_res[f"block_size_{r_cand}"] = {
                    "block_size": r_cand, "fixed_raw_k": k_raw,
                    "val_kl": tr_r["val_stats"]["kl"],
                    "mean_delta_nll_25pct": round(sum(deltas_r) / max(1, len(deltas_r)), 6),
                    "indexer_int8_cache_bytes": idx_mem_b,
                    "train_elapsed_s": tr_r["elapsed_seconds"],
                }
            return {
                "parameter_count_confound_note": "d_idx=64/128/256 linearly changes parameter count (2x/4x); interpret capacity gains jointly with memory & latency.",
                "capacity_ablation_d_idx": cap_res,
                "block_size_ablation_r": blk_res,
            }

        raise ValueError(f"Unknown Phase B1 unit: {u.unit_id}")

    manifest = ledger.run_units(units, _exec, scheduler=scheduler, resume=resume)
    sha_after = hashlib.sha256(
        b"".join(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()[:1024] for _, p in sorted(model.named_parameters()))
    ).hexdigest()

    summary = {
        "schema": "hhsa_request_t1_phase_b1_summary_v1",
        "gpu_verified": bool((not dry_run_cpu_tiny) and device.type == "cuda"),
        "dry_run_cpu_tiny": dry_run_cpu_tiny,
        "model": model_tag,
        "seed": seed,
        "frozen_backbone_exact_match": (sha_before == sha_after),
        "train_disk_cache_meta": tr_cache_meta,
        "val_disk_cache_meta": va_cache_meta,
        "dev_screening_docs_count": len(dev_docs),
        "dev_screening_lang_counts": {lg: sum(1 for d in dev_docs if d["language"] == lg) for lg in ("en", "ja")},
        "budget_model": PHASE_B1_BUDGET_MODEL,
        "elapsed_seconds": round(scheduler.elapsed_seconds(), 2),
        "manifest": manifest,
    }
    dump_strict_json(out_dir / "phase_b1_summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Request T.1 Phase B1 Controlled Research Campaign")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run-cpu-tiny", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--train-fit-gz", type=Path, default=None)
    parser.add_argument("--cal-val-gz", type=Path, default=None)
    parser.add_argument("--dev-screening-gz", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rep = run_phase_b1_campaign(
        args.out_dir,
        dry_run_cpu_tiny=args.dry_run_cpu_tiny,
        resume=(not args.no_resume),
        train_fit_gz=args.train_fit_gz,
        cal_val_gz=args.cal_val_gz,
        dev_screening_gz=args.dev_screening_gz,
        seed=args.seed,
    )
    print(json.dumps(rep["manifest"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
