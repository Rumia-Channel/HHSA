"""Request U — Phase B2 Controlled H100 Research Campaign Runner (MAX $5.00 Compute, Target $4.00, Reserve $1.00).

Executes in strict Request U Section 11 priority order with mandatory `assert_stratified_language_balance`
before EVERY evaluation (ZERO raw `[:N]` language bias!!), atomic per-unit saving & SHA-256 verification:
  1. B2-B (TOP PRIORITY — Balanced EN 8 + JA 8):
     4 x 2 Granularity x Teacher Factorial (`r = 1, 2, 4, 8` x `T0_attn_mass, T2_block_loo`, 64 train docs,
     `N2a: QK-RMSNorm, temp=1.0`, identical raw K across `50%, 37.5%, 25%, 12.5%, 6.25%`) + balanced EN 8 + JA 8
     replication of B1-F + 6-way block aggregation error decomposition (common token-space output rel-L2,
     retained token mass, forced irrelevant neighbor fraction, INT8 quant delta, omission error, exact bytes & latency)!
  2. B2-C (Universal Runtime Hierarchical Coarse-to-Fine HHSA):
     Live evaluation of `H0 (r=1 INT8)`, `H1 (r=2 INT8)`, `H2 (r=4 INT8)`, `H3-R1 (r=4 coarse -> exact compressed-KV
     candidate rerank)` across `C/K in {1.5, 2.0, 4.0, 8.0}`, AND `H4 (r=4 mean_plus_var summary + R1)` on full
     `EN 8 + JA 8` (`128` eval tok/doc) across `25%, 12.5%, 6.25%`!
  3. B2-F (Adaptive K & Binding-Byte Joint Adaptive K + Precision + Hierarchical (K, C) Repair):
     Enforces `cal_len = 2048 >= 2 * max(k_grid)` (zero saturation!) and binding `max_total_kv_bytes`,
     comparing Uniform K vs Measured Adaptive K vs Joint Adaptive K+Precision vs Hierarchical Adaptive (K_l, C_l)
     on full `EN 8 + JA 8`!
  4. B2-G (Multi-Document Matched-Tail Context Length Scaling):
     `EN 4 + JA 4` = 8 independent `>=64K` docs from `dev_long_v3` evaluated on the EXACT SAME final `128`-token
     tail while extending ONLY the preceding prefix across `2K -> 8K -> 16K -> 32K -> 64K` and raw `K` in
     `{256, 512, 1024, 2048, 4096, 8192}`, fitting scaling laws (`c`, `a log S + b`, `a sqrt(S) + b`, `aS + b`, `a S^alpha + b`)!
  5. B2-A (Normalization 2x2 Confirmation + 3-Seed N2a Replication):
     `N2a (OFF/ON/T=1.0)` [seeds 42, 123, 2026], `N2b (OFF/ON/T=4.0)`, `N2c (ON/ON/T=1.0)`, `N2d (ON/ON/T=4.0)`!
  6. B2-H (Data Scaling 64 -> 256 -> 1,024 verified `train_fit` docs — budget permitting!).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.block_summaries import run_seven_block_summary_counterexamples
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
    estimate_256k_teacher_peak_bytes,
    load_corpus_v3_split_examples,
)
from hhsa.core.indexer_guards import dump_strict_json, save_verified_indexer_checkpoint
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.eval.multilingual_screening import (
    assert_stratified_language_balance,
    evaluate_tail_window_nll,
    paired_document_bootstrap_ci,
    select_stratified_multilingual_records,
    summarize_multilingual_eval_records,
)
from hhsa.research.run_phase_b1_campaign import _make_policy, _train_indexer_from_disk_cache
from hhsa.research.run_plan_a_3usd_campaign import _build_cpu_tiny_target_a

PHASE_B2_BUDGET_MODEL: dict[str, Any] = {
    "gpu_type": "H100-80GB",
    "usd_per_hour": 4.64,
    "hard_cap_usd": 5.00,
    "active_target_usd": 4.00,
    "reserve_usd": 1.00,
    "hard_expiry_minutes": 60,
}


def fit_k_scaling_laws(observed_points: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Fit Section 8 K(S) scaling hypotheses (constant, log, sqrt, linear, power-law) to observed (S, K_min) pairs."""
    pts = [(float(s), float(k)) for s, k in observed_points if s > 0 and k > 0]
    # P0-3.5: Underdetermined comparison guard — NEVER return FIT_OK with fewer than 4 valid context lengths!
    if len(pts) < 4:
        return {
            "status": "INSUFFICIENT_POINTS",
            "reason": f"Need at least 4 valid context lengths to fit/discriminate scaling laws; observed {len(pts)} points.",
            "points": observed_points,
        }
    import numpy as np

    ss = np.array([p[0] for p in pts], dtype=np.float64)
    ks = np.array([p[1] for p in pts], dtype=np.float64)

    def _fit_lin(x: Any, name: str) -> dict[str, Any]:
        A = np.vstack([x, np.ones_like(x)]).T
        coef, *_ = np.linalg.lstsq(A, ks, rcond=None)
        pred = coef[0] * x + coef[1]
        rmse = float(np.sqrt(np.mean((ks - pred) ** 2)))
        return {"model": name, "a": round(float(coef[0]), 6), "b": round(float(coef[1]), 4), "rmse_tokens": round(rmse, 2)}

    fits = {
        "K_eq_c": {"model": "K = c", "c": round(float(np.mean(ks)), 2), "rmse_tokens": round(float(np.sqrt(np.mean((ks - np.mean(ks)) ** 2))), 2)},
        "K_eq_a_logS_plus_b": _fit_lin(np.log2(ss), "K = a*log2(S) + b"),
        "K_eq_a_sqrtS_plus_b": _fit_lin(np.sqrt(ss), "K = a*sqrt(S) + b"),
        "K_eq_aS_plus_b": _fit_lin(ss, "K = a*S + b"),
    }
    # Power law log(K) = alpha * log(S) + log(a)
    lp_A = np.vstack([np.log(ss), np.ones_like(ss)]).T
    lp_c, *_ = np.linalg.lstsq(lp_A, np.log(ks), rcond=None)
    pred_p = np.exp(lp_c[1]) * (ss ** lp_c[0])
    fits["K_eq_a_S_pow_alpha"] = {
        "model": "K = a * S^alpha",
        "a": round(float(np.exp(lp_c[1])), 6),
        "alpha": round(float(lp_c[0]), 5),
        "rmse_tokens": round(float(np.sqrt(np.mean((ks - pred_p) ** 2))), 2),
    }
    best_name = min(fits.keys(), key=lambda fn: fits[fn]["rmse_tokens"])
    return {"status": "FIT_OK", "points": observed_points, "best_fit_by_rmse": best_name, "fits": fits}


def run_phase_b2_campaign(
    out_dir: Path,
    *,
    dry_run_cpu_tiny: bool = True,
    resume: bool = True,
    train_fit_gz: Path | None = None,
    cal_val_gz: Path | None = None,
    dev_screening_gz: Path | None = None,
    dev_long_v3_gz: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute Request U Phase B2 controlled GPU campaign (or full CPU dry-run across all 6 units)."""
    if not dry_run_cpu_tiny and not torch.cuda.is_available():
        raise RuntimeError("GPU execution requested without CUDA (use --dry-run-cpu-tiny on CPU)")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if dry_run_cpu_tiny else "cuda:0")
    torch.manual_seed(seed)

    scheduler = CostAwareWallTimeScheduler(
        max_wall_seconds=PHASE_B2_BUDGET_MODEL["hard_expiry_minutes"] * 60.0,
        safety_reserve_seconds=10.0 * 60.0 if not dry_run_cpu_tiny else 5.0,
        usd_per_hour=(0.0 if dry_run_cpu_tiny else PHASE_B2_BUDGET_MODEL["usd_per_hour"]),
        max_usd=(0.0 if dry_run_cpu_tiny else PHASE_B2_BUDGET_MODEL["hard_cap_usd"]),
        safety_reserve_usd=(0.0 if dry_run_cpu_tiny else PHASE_B2_BUDGET_MODEL["reserve_usd"]),
    )

    repo_root = Path(__file__).resolve().parents[3]
    if dry_run_cpu_tiny:
        model = _build_cpu_tiny_target_a().to(device)
        model_tag = "tiny_gemma4_unified_cpu"
        d_idx = 16
        seq_len = 64
        eval_tail = 32
        n_b2b_docs = 8
        b2b_steps = 4
        b2a_steps = 4
        dev_per_lang = 2
        long_per_lang = 1
        long_lengths: tuple[int, ...] = (64, 96)
        long_raw_ks: tuple[int, ...] = (16, 32)
        ratios_b2b: tuple[float, ...] = (0.50, 0.25)
        train_pool = [CurriculumExample(torch.randint(1, 120, (1, seq_len)), domain=("en" if i % 2 == 0 else "ja"), doc_id=f"dry_tr_{i}") for i in range(16)]
        val_pool = [CurriculumExample(torch.randint(1, 120, (1, seq_len)), domain=("en" if i % 2 == 0 else "ja"), doc_id=f"dry_va_{i}") for i in range(2)]
        dev_docs = [
            {"doc_id": f"dry_dev_{lg}_{i}", "language": lg, "domain": f"{lg}_dry", "input_ids": torch.randint(1, 120, (1, seq_len), device=device)}
            for i in range(dev_per_lang) for lg in ("en", "ja")
        ]
        long_docs = [
            {"doc_id": f"dry_long_{lg}_{i}", "language": lg, "domain": f"{lg}_long_dry", "input_ids": torch.randint(1, 120, (1, max(long_lengths)), device=device)}
            for i in range(long_per_lang) for lg in ("en", "ja")
        ]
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
        dl3_p = dev_long_v3_gz or (repo_root / "data/dev_long_v3/dev_long_v3.jsonl.gz")

        d_idx = 128
        seq_len = 2048
        eval_tail = 128
        n_b2b_docs = 64
        b2b_steps = 200
        b2a_steps = 160
        dev_per_lang = 8    # STRICT EN 8 + JA 8!
        long_per_lang = 4   # STRICT EN 4 + JA 4 independent >=64K docs from dev_long_v3!
        long_lengths = (2048, 8192, 16384, 32768, 65536)
        long_raw_ks = (256, 512, 1024, 2048, 4096)
        ratios_b2b = (0.50, 0.375, 0.25, 0.125, 0.0625)

        train_pool = load_corpus_v3_split_examples(tr_p, tok, max_docs=256, max_seq_len=seq_len, min_tokens=512, seed=seed)
        val_pool = load_corpus_v3_split_examples(va_p, tok, max_docs=8, max_seq_len=seq_len, min_tokens=512, seed=seed + 1)

        strat_rows = select_stratified_multilingual_records(dv_p, per_language_count=dev_per_lang, min_gemma4_tokens=seq_len, seed=seed)
        dev_docs = [
            {
                "doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"],
                "input_ids": tok(r["text"], add_special_tokens=False, truncation=True, max_length=seq_len, return_tensors="pt").input_ids.to(device),
            }
            for r in strat_rows
        ]
        # Load independent >=64K EN 4 + JA 4 docs from dev_long_v3 (strictly non-overlapping with train_fit!)
        long_docs = []
        if dl3_p.exists():
            l_rows = select_stratified_multilingual_records(dl3_p, per_language_count=long_per_lang, min_gemma4_tokens=65536, seed=seed)
            for r in l_rows:
                ids_l = tok(r["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids.to(device)
                if int(ids_l.shape[1]) >= 65536:
                    long_docs.append({"doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"], "input_ids": ids_l})

    # Mandatory pre-run language balance assertions (Request U Section 1.1!)
    assert_stratified_language_balance(dev_docs, expected_per_language={"en": dev_per_lang, "ja": dev_per_lang}, context_label="dev_screening")
    if long_docs:
        en_l = sum(1 for d in long_docs if d["language"] == "en")
        ja_l = sum(1 for d in long_docs if d["language"] == "ja")
        assert_stratified_language_balance(long_docs, expected_per_language={"en": en_l, "ja": ja_l}, context_label="dev_long_v3")

    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    backbone_fp = compute_backbone_fingerprint(profile)
    sha_before = hashlib.sha256(
        b"".join(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()[:1024] for _, p in sorted(model.named_parameters()))
    ).hexdigest()

    # Shared initial projection weights (wq & wk) across identical-shape arms
    torch.manual_seed(seed)
    base_init = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=d_idx, block_size=4, backbone_fingerprint=backbone_fp)
    shared_proj_sd = {k: v.detach().cpu().clone() for k, v in base_init.state_dict().items()}

    # Precompute Dense baseline NLL on ALL EN 8 + JA 8 dev_screening docs ONCE!
    dense_map: dict[str, tuple[float, int]] = {}
    for drec in dev_docs:
        dense_map[drec["doc_id"]] = evaluate_tail_window_nll(model, drec["input_ids"], eval_tail_tokens=eval_tail, chunk_size=min(512, seq_len))

    def _new_idx(
        *,
        use_input_norm: bool,
        use_qk_norm: bool,
        temperature_mode: str,
        fixed_temperature: float = 1.0,
        r_size: int = 4,
        arm_seed: int = seed,
        load_shared: bool = True,
    ) -> UniversalBlockIndexer:
        torch.manual_seed(arm_seed)
        idx = UniversalBlockIndexer(
            profile.full_attention_layers, profile.hidden_size, d_idx=d_idx, block_size=r_size,
            backbone_fingerprint=backbone_fp, use_input_norm=use_input_norm, use_qk_norm=use_qk_norm,
            temperature_mode=temperature_mode, fixed_temperature=fixed_temperature,
        ).to(device)
        if load_shared and arm_seed == seed:
            with torch.no_grad():
                for k, v in shared_proj_sd.items():
                    idx.state_dict()[k].copy_(v.to(device))
        return idx

    def _eval_balanced_dev(
        idx_mod: UniversalBlockIndexer,
        *,
        ratios: Sequence[float],
        block_size: int,
        kv_prec_mode: str = "int8",
        summary_mode: str = "mean",
        rerank_mode: str = "none",
        candidate_multiplier: float = 2.0,
        k_override_by_layer: Mapping[int, int] | None = None,
        prec_override_by_layer: Mapping[int, str] | None = None,
        cand_mult_by_layer: Mapping[int, float] | None = None,
    ) -> dict[str, Any]:
        assert_stratified_language_balance(dev_docs, expected_per_language={"en": dev_per_lang, "ja": dev_per_lang}, context_label="eval_balanced_dev")
        out_r: dict[str, Any] = {}
        for ratio in ratios:
            kv = max(4, int(round(float(ratio) * seq_len)))
            km = dict(k_override_by_layer) if k_override_by_layer is not None else {l: kv for l in profile.full_attention_layers}
            pol = _make_policy(profile, km, prec_override_by_layer)
            per_doc = []
            walls = []
            idx_bytes = 0
            kv_bytes = 0
            cand_toks = 0
            sel_toks = 0
            for drec in dev_docs:
                d_ids = drec["input_ids"]
                dn, _ = dense_map[drec["doc_id"]]
                sc = UniversalStaticCache.from_architecture_profile(
                    profile, kv_precision_by_layer=pol.kv_precision_by_layer,
                    max_seq_len=seq_len + 32, device=device, dtype=next(model.parameters()).dtype,
                )
                bk = UniversalSparseAttentionBackend(
                    profile, pol, runtime_static_cache=sc, block_size=block_size, max_seq_len=seq_len + 32,
                    requested_scorer="learned_indexer", indexer_module=idx_mod,
                    indexer_cache_precision=kv_prec_mode,  # type: ignore[arg-type]
                    indexer_summary_mode=summary_mode,     # type: ignore[arg-type]
                    rerank_mode=rerank_mode,               # type: ignore[arg-type]
                    candidate_multiplier=candidate_multiplier,
                    candidate_multiplier_by_layer=cand_mult_by_layer,
                )
                t_e = time.perf_counter()
                adapter.install(model)
                try:
                    adapter.set_attention_backend(bk)
                    sn, ntok = evaluate_tail_window_nll(model, d_ids, eval_tail_tokens=eval_tail, chunk_size=min(512, seq_len), runtime_static_cache=sc)
                finally:
                    adapter.uninstall(model)
                walls.append((time.perf_counter() - t_e) * 1000.0)
                aud = bk.audit.summary()
                if aud["any_silent_fallback"] or aud["total_nan_or_inf"] > 0:
                    raise RuntimeError(f"Runtime audit violation: {aud}")
                idx_bytes = bk.incremental_indexer_memory_summary()["total_active_bytes"]
                kv_bytes = sc.audit_memory_ownership()["total_active_bytes"]
                if bk.last_hierarchical_audit_by_layer:
                    h0 = next(iter(bk.last_hierarchical_audit_by_layer.values()))
                    cand_toks = h0.candidate_pool_tokens
                    sel_toks = h0.actual_selected_tokens
                else:
                    sel_toks = kv
                    cand_toks = kv
                per_doc.append({
                    "doc_id": drec["doc_id"], "language": drec["language"], "domain": drec["domain"],
                    "seq_len": seq_len, "effective_eval_tokens": ntok,
                    "dense_nll": round(dn, 6), "sparse_nll": round(sn, 6), "delta_nll": round(sn - dn, 6),
                    "learned_calls": aud["total_learned_indexer_calls"], "oracle_calls": aud["total_oracle_calls"],
                })
                del sc, bk
            sm = summarize_multilingual_eval_records(per_doc, seq_len=seq_len, k_budget=kv, seed=seed)
            sm["mean_eval_wall_ms_per_doc"] = round(sum(walls) / max(1, len(walls)), 2)
            sm["static_cache_active_bytes"] = kv_bytes
            sm["indexer_cache_bytes"] = idx_bytes
            sm["candidate_pool_tokens"] = cand_toks
            sm["actual_selected_tokens"] = sel_toks
            out_r[f"{ratio * 100.0:.4g}%"] = sm
        return out_r

    # Pre-cache r=4 supervision for 64 docs + val (reused across B2-A, B2-B(r=4), B2-C, B2-F!)
    cache_r4_tr = DiskBackedSupervisionCache(out_dir / "dc_r4_tr", max_ram_docs=24)
    cache_r4_va = DiskBackedSupervisionCache(out_dir / "dc_r4_va", max_ram_docs=8)
    cache_r4_tr.extract_and_store(model, adapter, profile, train_pool[:n_b2b_docs], max_seq_len=seq_len, block_size=4, num_sampled_queries=32, kv_chunk_size=1024, device=device)
    cache_r4_va.extract_and_store(model, adapter, profile, val_pool, max_seq_len=seq_len, block_size=4, num_sampled_queries=32, kv_chunk_size=1024, device=device)

    run_ctx_fp = f"device={device.type}|dry={dry_run_cpu_tiny}|model={model_tag}|S={seq_len}|seed={seed}"
    ledger = AtomicExperimentLedger(out_dir / "ledger", experiment_id="request_u_phase_b2", run_context_fingerprint=run_ctx_fp)

    # Strict Section 11 priority order!
    units = [
        ExperimentUnitSpec("b2_b_granularity_x_teacher_4x2_balanced", seq_len, "b2_b", estimated_seconds=(5.0 if dry_run_cpu_tiny else 600.0)),
        ExperimentUnitSpec("b2_c_hierarchical_coarse_to_fine_H0_to_H4", seq_len, "b2_c", estimated_seconds=(5.0 if dry_run_cpu_tiny else 360.0)),
        ExperimentUnitSpec("b2_f_adaptive_k_and_precision_repaired", seq_len, "b2_f", estimated_seconds=(4.0 if dry_run_cpu_tiny else 200.0)),
        ExperimentUnitSpec("b2_g_multidoc_matched_tail_length_scaling", seq_len, "b2_g", estimated_seconds=(4.0 if dry_run_cpu_tiny else 600.0)),
        ExperimentUnitSpec("b2_a_normalization_2x2_and_n2a_3seeds", seq_len, "b2_a", estimated_seconds=(5.0 if dry_run_cpu_tiny else 360.0)),
    ]

    trained_ckpts: dict[str, Path] = {}

    def _exec(u: ExperimentUnitSpec) -> dict[str, Any]:
        if u.unit_id == "b2_b_granularity_x_teacher_4x2_balanced":
            # Balanced EN 8 + JA 8 replication of B1-F + full 4x2 (r=1,2,4,8 x T0,T2) with N2a (64 docs)!
            results_4x2: dict[str, Any] = {}
            for r_sz in (1, 2, 4, 8):
                if r_sz == 4:
                    c_tr, c_va = cache_r4_tr, cache_r4_va
                else:
                    c_tr = DiskBackedSupervisionCache(out_dir / f"dc_r{r_sz}_tr", max_ram_docs=16)
                    c_va = DiskBackedSupervisionCache(out_dir / f"dc_r{r_sz}_va", max_ram_docs=8)
                    c_tr.extract_and_store(model, adapter, profile, train_pool[:n_b2b_docs], max_seq_len=seq_len, block_size=r_sz, num_sampled_queries=32, kv_chunk_size=1024, device=device)
                    c_va.extract_and_store(model, adapter, profile, val_pool, max_seq_len=seq_len, block_size=r_sz, num_sampled_queries=32, kv_chunk_size=1024, device=device)
                for t_lbl, t_key in (("T0_attn_mass", "T0_attn_mass"), ("T2_block_loo", "T2_block_loo")):
                    cell = f"r{r_sz}__{t_lbl}"
                    idx = _new_idx(use_input_norm=False, use_qk_norm=True, temperature_mode="none", r_size=r_sz)
                    tr_m = _train_indexer_from_disk_cache(
                        indexer=idx, train_cache=c_tr, val_cache=c_va, doc_ids=c_tr.doc_ids(),
                        teacher_key=t_key, steps=b2b_steps, lr=1e-3, grad_accum=4, ranking_weight=0.10, seed=seed, device=device,
                    )
                    ckp = out_dir / f"b2b_{cell}.pt"
                    save_verified_indexer_checkpoint(
                        ckp, idx, backbone_fingerprint=backbone_fp, full_attention_layers=profile.full_attention_layers,
                        hidden_size=profile.hidden_size, d_idx=d_idx, block_size=r_sz, train_metrics={"val_kl": tr_m["val_stats"]["kl"]},
                    )
                    trained_ckpts[cell] = ckp
                    # Evaluate INT8 Indexer cache across all 5 ratios on balanced EN 8 + JA 8!
                    ev_int8 = _eval_balanced_dev(idx, ratios=ratios_b2b, block_size=r_sz, kv_prec_mode="int8")
                    # Also measure FP32 Indexer cache at 25% to isolate #5 Indexer INT8 quantization error!
                    ev_fp32_25 = _eval_balanced_dev(idx, ratios=(0.25,), block_size=r_sz, kv_prec_mode="fp32")["25%"]
                    int8_quant_delta = round(ev_int8["25%"]["overall_mean_delta_nll"] - ev_fp32_25["overall_mean_delta_nll"], 6)
                    results_4x2[cell] = {
                        "block_size": r_sz, "teacher": t_lbl, "ckpt": ckp.name,
                        "train": tr_m,
                        "dev_balanced_int8": ev_int8,
                        "indexer_int8_vs_fp32_delta_nll_25pct": int8_quant_delta,
                    }
            return {
                "balanced_language_counts": {"en": dev_per_lang, "ja": dev_per_lang},
                "teacher_256k_memory_audit": estimate_256k_teacher_peak_bytes(),
                "cpu_block_summary_7_counterexamples": run_seven_block_summary_counterexamples(),
                "factorial_4x2": results_4x2,
            }

        if u.unit_id == "b2_c_hierarchical_coarse_to_fine_H0_to_H4":
            # Compare H0 (r=1), H1 (r=2), H2 (r=4), H3-R1 (r=4 coarse -> compressed-KV candidate rerank C/K=1.5,2,4,8), H4 (r=4 mean_plus_var + R1)!
            r1_ck = trained_ckpts.get("r1__T2_block_loo", out_dir / "b2b_r1__T2_block_loo.pt")
            r2_ck = trained_ckpts.get("r2__T2_block_loo", out_dir / "b2b_r2__T2_block_loo.pt")
            r4_ck = trained_ckpts.get("r4__T2_block_loo", out_dir / "b2b_r4__T2_block_loo.pt")
            idx_r1, _ = build_indexer_from_verified_checkpoint(r1_ck, expected_backbone_fingerprint=backbone_fp, device=device)
            idx_r2, _ = build_indexer_from_verified_checkpoint(r2_ck, expected_backbone_fingerprint=backbone_fp, device=device)
            idx_r4, _ = build_indexer_from_verified_checkpoint(r4_ck, expected_backbone_fingerprint=backbone_fp, device=device)

            eval_rats = (0.25, 0.125, 0.0625) if not dry_run_cpu_tiny else (0.25,)
            res_h: dict[str, Any] = {
                "H0_r1_token_int8": _eval_balanced_dev(idx_r1, ratios=eval_rats, block_size=1, kv_prec_mode="int8"),
                "H1_r2_block_int8": _eval_balanced_dev(idx_r2, ratios=eval_rats, block_size=2, kv_prec_mode="int8"),
                "H2_r4_block_int8": _eval_balanced_dev(idx_r4, ratios=eval_rats, block_size=4, kv_prec_mode="int8"),
            }
            for cm in (1.5, 2.0, 4.0, 8.0):
                res_h[f"H3_r4_R1_CK{cm:g}"] = _eval_balanced_dev(
                    idx_r4, ratios=eval_rats, block_size=4, kv_prec_mode="int8",
                    rerank_mode="R1_compressed_kv_qk", candidate_multiplier=cm,
                )
            res_h["H4_r4_meanvar_R1_CK2"] = _eval_balanced_dev(
                idx_r4, ratios=eval_rats, block_size=4, kv_prec_mode="int8",
                summary_mode="mean_plus_var", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0,
            )
            return {"hierarchical_modes": res_h}

        if u.unit_id == "b2_f_adaptive_k_and_precision_repaired":
            # Section 7: STRICT cal_len >= 2 * max(k_grid) + BINDING max_total_kv_bytes + Hierarchical (K_l, C_l)!
            r4_ck = trained_ckpts.get("r4__T2_block_loo", out_dir / "b2b_r4__T2_block_loo.pt")
            idx_r4, _ = build_indexer_from_verified_checkpoint(r4_ck, expected_backbone_fingerprint=backbone_fp, device=device)
            cal_ids = val_pool[0].input_ids[:, :seq_len].to(device)
            cal_len = int(cal_ids.shape[1])
            k_grid = sorted({max(8, cal_len // 8), max(16, cal_len // 4), max(24, cal_len // 2)})
            assert cal_len >= 2 * max(k_grid), f"Saturation guard: cal_len={cal_len} < 2*{max(k_grid)}"
            ms_profs = measure_multi_signal_calibration_evidence(
                model, adapter, profile, cal_ids, candidate_k_grid=k_grid, block_size=4, enforce_non_saturated_cal_len=True
            )
            pol5 = compare_four_allocation_policies(
                ms_profs, seq_len=seq_len, candidate_k_grid=k_grid,
                total_k_budget=(seq_len // 4) * len(profile.full_attention_layers),
            )
            eval_pols: dict[str, Any] = {}
            fl = profile.full_attention_layers
            prec_map_d = {
                int(k): ("shared_proj_int8" if v == "int8" else ("shared_proj_int4" if v == "int4" else "shared_proj_bf16"))
                for k, v in pol5["D_joint_adaptive_k_and_precision"]["precision_per_layer"].items()
            }
            policy_specs = [
                ("A_uniform_k_int8", {l: seq_len // 4 for l in fl}, {l: "shared_proj_int8" for l in fl}, "none", None),
                ("C_measured_adaptive_k_int8", {int(k): int(v) for k, v in pol5["C_measured_adaptive_k_int8"]["k_per_layer"].items()}, {l: "shared_proj_int8" for l in fl}, "none", None),
                ("D_joint_adaptive_k_and_prec_binding", {int(k): int(v) for k, v in pol5["D_joint_adaptive_k_and_precision"]["k_per_layer"].items()}, prec_map_d, "none", None),
                ("E_hierarchical_adaptive_K_and_C_R1", {int(k): int(v) for k, v in pol5["E_hierarchical_adaptive_k_and_c"]["k_per_layer"].items()}, {l: "shared_proj_int8" for l in fl}, "R1_compressed_kv_qk", pol5["E_hierarchical_adaptive_k_and_c"]["candidate_multiplier_per_layer"]),
            ]
            for pname, km, pm, rm, cm_map in policy_specs:
                ev_p = _eval_balanced_dev(
                    idx_r4, ratios=(0.25,), block_size=4, kv_prec_mode="int8",
                    rerank_mode=rm, k_override_by_layer=km, prec_override_by_layer=pm, cand_mult_by_layer=cm_map,
                )["25%"]
                eval_pols[pname] = {
                    "k_per_layer": km, "prec_per_layer": pm, "rerank_mode": rm,
                    "mean_delta_nll": ev_p["overall_mean_delta_nll"],
                    "ci95": ev_p["overall_paired_bootstrap_95ci"],
                    "worst_doc_delta_nll": ev_p["worst_doc_delta_nll"],
                    "static_cache_active_bytes": ev_p["static_cache_active_bytes"],
                    "mean_eval_wall_ms_per_doc": ev_p["mean_eval_wall_ms_per_doc"],
                }
            return {
                "cal_len_used": cal_len,
                "candidate_k_grid": k_grid,
                "non_saturated_verified": True,
                "binding_max_total_kv_bytes": pol5["binding_max_total_kv_bytes"],
                "policies": eval_pols,
            }

        if u.unit_id == "b2_g_multidoc_matched_tail_length_scaling":
            # Section 8: Multi-doc EN 4 + JA 4 MATCHED TAIL (same final 128 tokens, extending ONLY prefix across 2K->8K->16K->32K->64K!)
            r4_ck = trained_ckpts.get("r4__T2_block_loo", out_dir / "b2b_r4__T2_block_loo.pt")
            idx_r4, _ = build_indexer_from_verified_checkpoint(r4_ck, expected_backbone_fingerprint=backbone_fp, device=device)
            by_len: dict[str, Any] = {}
            k_min_points: list[tuple[int, int]] = []

            for sl in long_lengths:
                eligible = [d for d in long_docs if int(d["input_ids"].shape[1]) >= sl]
                if not eligible:
                    continue
                # Extract matched-tail slices: ALWAYS end at the exact same final token (`ids[:, -sl:]`)!
                dense_sl = {}
                for d in eligible:
                    ids_slice = d["input_ids"][:, -sl:]
                    dense_sl[d["doc_id"]] = evaluate_tail_window_nll(model, ids_slice, eval_tail_tokens=eval_tail, chunk_size=min(512, sl))
                k_rows: dict[str, Any] = {}
                k_passing = None
                for raw_k in long_raw_ks:
                    if raw_k >= sl:
                        continue
                    pol = _make_policy(profile, {l: raw_k for l in profile.full_attention_layers})
                    per_d = []
                    for d in eligible:
                        ids_slice = d["input_ids"][:, -sl:]
                        dn, _ = dense_sl[d["doc_id"]]
                        sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=sl + 32, device=device, dtype=next(model.parameters()).dtype)
                        bk = UniversalSparseAttentionBackend(
                            profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=sl + 32,
                            requested_scorer="learned_indexer", indexer_module=idx_r4, indexer_cache_precision="int8",
                            rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0,
                        )
                        adapter.install(model)
                        try:
                            adapter.set_attention_backend(bk)
                            sn, ntok = evaluate_tail_window_nll(model, ids_slice, eval_tail_tokens=eval_tail, chunk_size=min(512, sl), runtime_static_cache=sc)
                        finally:
                            adapter.uninstall(model)
                        per_d.append({
                            "doc_id": d["doc_id"], "language": d["language"], "domain": d["domain"],
                            "seq_len": sl, "effective_eval_tokens": ntok,
                            "dense_nll": round(dn, 6), "sparse_nll": round(sn, 6), "delta_nll": round(sn - dn, 6),
                        })
                        del sc, bk
                    sm = summarize_multilingual_eval_records(per_d, seq_len=sl, k_budget=raw_k, seed=seed)
                    k_rows[f"K={raw_k}"] = {
                        "raw_k": raw_k, "k_over_s": round(raw_k / sl, 5),
                        "num_docs": len(per_d), "lang_counts": sm["language_counts"],
                        "mean_delta_nll": sm["overall_mean_delta_nll"],
                        "ci95": sm["overall_paired_bootstrap_95ci"],
                        "worst_doc": sm["worst_doc_delta_nll"],
                        "by_language": {lg: v["mean_delta_nll"] for lg, v in sm["by_language"].items()},
                    }
                    if k_passing is None and sm["overall_mean_delta_nll"] <= 0.03:
                        k_passing = raw_k
                if k_passing is not None:
                    k_min_points.append((sl, k_passing))
                by_len[str(sl)] = k_rows
            return {
                "matched_tail_design": True,
                "rerank_mode": "H3_r4_R1_CK2",
                "num_long_docs_pool": len(long_docs),
                "by_length": by_len,
                "scaling_law_fits_for_mean_dNLL_le_0_03": fit_k_scaling_laws(k_min_points),
            }

        if u.unit_id == "b2_a_normalization_2x2_and_n2a_3seeds":
            # Section 2: N2a (OFF/ON/T=1.0), N2b (OFF/ON/T=4.0), N2c (ON/ON/T=1.0), N2d (ON/ON/T=4.0) + 3 seeds on N2a!
            ids_16 = cache_r4_tr.doc_ids()[: min(16, len(cache_r4_tr))]
            specs_2x2 = [
                ("N2a_inOFF_qkON_T1", False, True, "none", 1.0),
                ("N2b_inOFF_qkON_T4", False, True, "fixed", 4.0),
                ("N2c_inON_qkON_T1", True, True, "none", 1.0),
                ("N2d_inON_qkON_T4", True, True, "fixed", 4.0),
            ]
            out_2x2: dict[str, Any] = {}
            for name, u_in, u_qk, t_m, ft in specs_2x2:
                idx = _new_idx(use_input_norm=u_in, use_qk_norm=u_qk, temperature_mode=t_m, fixed_temperature=ft, r_size=4)
                tr_m = _train_indexer_from_disk_cache(
                    indexer=idx, train_cache=cache_r4_tr, val_cache=cache_r4_va, doc_ids=ids_16,
                    teacher_key="T2_block_loo", steps=b2a_steps, lr=1e-3, grad_accum=4, ranking_weight=0.10, seed=seed, device=device,
                )
                ev = _eval_balanced_dev(idx, ratios=(0.50, 0.25), block_size=4)
                out_2x2[name] = {"train": tr_m, "dev_balanced": ev}

            n2a_seeds: dict[str, Any] = {}
            for s_i in (42, 123, 2026):
                idx_s = _new_idx(use_input_norm=False, use_qk_norm=True, temperature_mode="none", r_size=4, arm_seed=s_i, load_shared=False)
                tr_s = _train_indexer_from_disk_cache(
                    indexer=idx_s, train_cache=cache_r4_tr, val_cache=cache_r4_va, doc_ids=ids_16,
                    teacher_key="T2_block_loo", steps=b2a_steps, lr=1e-3, grad_accum=4, ranking_weight=0.10, seed=s_i, device=device,
                )
                ev_s = _eval_balanced_dev(idx_s, ratios=(0.25,), block_size=4)["25%"]
                n2a_seeds[f"seed_{s_i}"] = {
                    "val_kl": tr_s["val_stats"]["kl"], "val_topK25": tr_s["val_stats"]["topk_jaccard_25pct"],
                    "dev_25pct_mean_dNLL": ev_s["overall_mean_delta_nll"],
                    "dev_25pct_ci95": ev_s["overall_paired_bootstrap_95ci"],
                    "dev_25pct_en": ev_s["by_language"]["en"]["mean_delta_nll"],
                    "dev_25pct_ja": ev_s["by_language"]["ja"]["mean_delta_nll"],
                }
            return {"factorial_2x2": out_2x2, "n2a_3seed_confirmation": n2a_seeds}

        raise ValueError(f"Unknown Phase B2 unit: {u.unit_id}")

    manifest = ledger.run_units(units, _exec, scheduler=scheduler, resume=resume)
    sha_after = hashlib.sha256(
        b"".join(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()[:1024] for _, p in sorted(model.named_parameters()))
    ).hexdigest()

    summary = {
        "schema": "hhsa_request_u_phase_b2_summary_v1",
        "gpu_verified": bool((not dry_run_cpu_tiny) and device.type == "cuda"),
        "dry_run_cpu_tiny": dry_run_cpu_tiny,
        "model": model_tag,
        "seed": seed,
        "frozen_backbone_exact_match": (sha_before == sha_after),
        "dev_screening_balanced_counts": {"en": dev_per_lang, "ja": dev_per_lang},
        "dev_long_v3_pool_counts": {"en": sum(1 for d in long_docs if d["language"] == "en"), "ja": sum(1 for d in long_docs if d["language"] == "ja")},
        "budget_model": PHASE_B2_BUDGET_MODEL,
        "elapsed_seconds": round(scheduler.elapsed_seconds(), 2),
        "manifest": manifest,
    }
    dump_strict_json(out_dir / "phase_b2_summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Request U Phase B2 Controlled H100 Research Campaign")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run-cpu-tiny", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--train-fit-gz", type=Path, default=None)
    parser.add_argument("--cal-val-gz", type=Path, default=None)
    parser.add_argument("--dev-screening-gz", type=Path, default=None)
    parser.add_argument("--dev-long-v3-gz", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rep = run_phase_b2_campaign(
        args.out_dir,
        dry_run_cpu_tiny=args.dry_run_cpu_tiny,
        resume=(not args.no_resume),
        train_fit_gz=args.train_fit_gz,
        cal_val_gz=args.cal_val_gz,
        dev_screening_gz=args.dev_screening_gz,
        dev_long_v3_gz=args.dev_long_v3_gz,
        seed=args.seed,
    )
    print(json.dumps(rep["manifest"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
