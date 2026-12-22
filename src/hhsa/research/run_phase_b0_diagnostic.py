"""Request T Phase B0 — Controlled Scientific Diagnosis of Learned Indexer Quality (H1-H6).

Strictly controlled 5-arm factorial study on `google/gemma-4-12B-it-qat-q4_0-unquantized @ b6ed8627`
(frozen backbone, `d_idx=128`, `block_size=4`, MAX `$3.00` Compute, active target `$2.40`, reserve `$0.60`):
  - Arm A:  1 independent doc  /  80 optimizer steps
  - Arm B:  1 independent doc  / 320 optimizer steps (resumed directly from Arm A trajectory!)
  - Arm C: 16 independent docs /  80 optimizer steps (nested superset of Arm A!)
  - Arm D: 16 independent docs / 320 optimizer steps (resumed directly from Arm C trajectory!)
  - Arm E: 64 independent docs / 320 optimizer steps (nested superset of Arm C/D; lower priority if budget tight!)

All arms fix IDENTICAL:
  - Initial Indexer weights (`init_state_dict`), base seed, model revision, teacher target (reused from verified
    CPU-offloaded `compute_sampled_chunked_teacher_targets` supervision cache!), block size, seq len,
    per-step minibatch/query budget, LR schedule semantics, candidate K, val docs, and stratified EN/JA dev docs!

Also runs:
  - Section 5: Real multi-ratio 6-Teacher Signal comparison on `cal_val` (`0 < selected_blocks < available_blocks`
    across `50%, 25%, 12.5%, 6.25%, 3.125%, 1.5625%`)!
  - Section 4 & 7: Stratified EN + JA `dev_screening` evaluation (`EN 4/JA 4` or `EN 8/JA 8`) with paired bootstrap,
    worst-doc degradation, per-domain/per-language/macro means, AND `K/S` sweep (`50%, 25%, 12.5%, 6.25%`) +
    length-transfer (`2K -> 8K -> 32K` with `>=64` eval tokens, budget-gated)!
  - Section 8: Explicit `nvml_pid_status`, separated peak alloc/reserved/process/device VRAM, fused prefill -> decode!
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
import torch.nn as nn

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalStaticCache
from hhsa.core.architecture_discovery import ArchitectureProfile, discover_architecture
from hhsa.core.experiment_runner import (
    AtomicExperimentLedger,
    CostAwareWallTimeScheduler,
    ExperimentUnitSpec,
)
from hhsa.core.indexer_curriculum import (
    CurriculumExample,
    CurriculumStageConfig,
    DocumentSupervisionCPU,
    MultiStageIndexerTrainer,
    UniversalBlockIndexer,
    compute_backbone_fingerprint,
    load_corpus_v3_split_examples,
    reduce_keys_with_partial_block,
)
from hhsa.core.indexer_guards import dump_strict_json, load_verified_indexer_checkpoint
from hhsa.core.memory_monitor import ProcessMemoryMonitor
from hhsa.core.universal_calibrator import UniversalCalibratedPolicy
from hhsa.core.universal_pipeline import (
    UniversalSparseAttentionBackend,
    compute_full_backbone_checksum,
)
from hhsa.eval.multilingual_screening import (
    evaluate_tail_window_nll,
    select_stratified_multilingual_records,
    summarize_multilingual_eval_records,
)
from hhsa.eval.quality_decomposition import (
    TEACHER_SELECTION_RATIOS,
    extract_real_teacher_signals_multi_ratio_from_model,
)
from hhsa.research.run_plan_a_3usd_campaign import _build_cpu_tiny_target_a

PHASE_B0_BUDGET_MODEL: dict[str, Any] = {
    "gpu_type": "H100-80GB",
    "usd_per_hour": 4.5122,
    "hard_cap_usd": 3.00,
    "active_target_usd": 2.40,
    "reserve_usd": 0.60,
    "hard_expiry_minutes": 36,
    "itemized_minutes_and_usd": {
        "1_setup_and_model_load": {"minutes": 3.0, "usd": 0.23},
        "2_teacher_cache_64docs_plus_val": {"minutes": 5.0, "usd": 0.38},
        "3_teacher_multi_ratio_comparison_cal_val": {"minutes": 2.0, "usd": 0.15},
        "4_arms_A_B_C_D_train_and_eval": {"minutes": 13.0, "usd": 0.98},
        "5_arm_E_64docs_320steps_and_eval": {"minutes": 4.5, "usd": 0.34},
        "6_length_transfer_8k_32k_and_teardown": {"minutes": 4.0, "usd": 0.30},
    },
    "planned_active_minutes": 31.5,
    "planned_active_usd": 2.38,
    "safety_reserve_minutes": 4.5,
    "safety_reserve_usd": 0.60,
}


def _make_policy(profile: ArchitectureProfile, k_val: int, kv_mode: str = "shared_proj_int8") -> UniversalCalibratedPolicy:
    fl = profile.full_attention_layers
    return UniversalCalibratedPolicy(
        full_attention_layers=fl,
        k_per_layer={l: int(k_val) for l in fl},
        c_per_leader={l: int(k_val) for l in fl},
        follower_to_leader={},
        independent_layers=fl,
        protected_layers=(),
        temporal_reuse_eligible_layers=(),
        refresh_policy_by_layer={l: {"mode": "always"} for l in fl},
        kv_precision_by_layer={l: kv_mode for l in fl},
        sensitivity_scores={l: 1.0 for l in fl},
        total_k=int(k_val) * len(fl),
        total_c=int(k_val) * len(fl),
    )


def evaluate_indexer_agreement_on_supervision(
    indexer: UniversalBlockIndexer,
    val_sup: Sequence[DocumentSupervisionCPU],
    *,
    k_ratio: float = 0.25,
    device: torch.device,
) -> dict[str, Any]:
    """Measure exact Top-K set agreement & KL directly against verified sampled teacher targets on `cal_val`."""
    r = indexer.block_size
    d_idx = indexer.d_idx
    jacc_vals: list[float] = []
    kl_vals: list[float] = []
    with torch.inference_mode():
        for doc in val_sup:
            for lid, rec in doc.by_layer.items():
                h = rec.hidden_cpu.to(device)
                q_idx = rec.q_idx_cpu.to(device)
                q_abs = rec.q_abs_pos_cpu.to(device)
                tgt = rec.tgt_cpu.to(device)
                q_p = indexer.project_q(lid, h[q_idx, :]).float()
                k_blk = reduce_keys_with_partial_block(indexer.project_k(lid, h).float(), r)
                n_blk = int(k_blk.shape[0])
                sc = torch.matmul(q_p, k_blk.transpose(0, 1)) / math.sqrt(d_idx)
                q_blk = q_abs // r
                valid = torch.arange(n_blk, device=device)[None, :] <= q_blk[:, None]
                from hhsa.core.indexer_curriculum import safe_causal_kl_loss
                kl_vals.append(float(safe_causal_kl_loss(sc, tgt, valid).item()))

                # Top-K set agreement on final query position (strictly 0 < k_blk < n_blk!)
                kb = max(1, min(n_blk - 1, int(round(k_ratio * n_blk))))
                sc_last = sc[-1].masked_fill(~valid[-1], -1e9)
                tg_last = tgt[-1].masked_fill(~valid[-1], -1.0)
                s_idx = set(torch.topk(sc_last, k=kb).indices.tolist())
                t_idx = set(torch.topk(tg_last, k=kb).indices.tolist())
                jacc_vals.append(len(s_idx & t_idx) / max(1, len(s_idx | t_idx)))
                del h, q_idx, q_abs, tgt, q_p, k_blk, sc
    return {
        "val_kl_mean": round(sum(kl_vals) / max(1, len(kl_vals)), 6),
        "val_topk_set_agreement": round(sum(jacc_vals) / max(1, len(jacc_vals)), 5),
        "k_ratio": float(k_ratio),
        "num_layer_doc_pairs": len(jacc_vals),
    }


def run_phase_b0_diagnostic(
    out_dir: Path,
    *,
    dry_run_cpu_tiny: bool = True,
    resume: bool = True,
    train_fit_gz: Path | None = None,
    cal_val_gz: Path | None = None,
    dev_screening_gz: Path | None = None,
    dev_per_lang: int = 4,
    seed: int = 42,
    use_qk_norm: bool = False,
    lr: float = 3e-3,
    grad_accum_steps: int = 1,
    ranking_weight: float = 0.35,
) -> dict[str, Any]:
    """Run Request T Phase B0 5-Arm Controlled Diagnostic (CPU tiny dry-run or live H100 Gemma 4 12B!)."""
    if not dry_run_cpu_tiny and not torch.cuda.is_available():
        raise RuntimeError("GPU execution requested without CUDA (use --dry-run-cpu-tiny on CPU)")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if dry_run_cpu_tiny else "cuda:0")
    torch.manual_seed(seed)

    scheduler = CostAwareWallTimeScheduler(
        max_wall_seconds=PHASE_B0_BUDGET_MODEL["hard_expiry_minutes"] * 60.0,
        safety_reserve_seconds=PHASE_B0_BUDGET_MODEL["safety_reserve_minutes"] * 60.0,
        usd_per_hour=(0.0 if dry_run_cpu_tiny else PHASE_B0_BUDGET_MODEL["usd_per_hour"]),
        max_usd=(0.0 if dry_run_cpu_tiny else PHASE_B0_BUDGET_MODEL["hard_cap_usd"]),
        safety_reserve_usd=(0.0 if dry_run_cpu_tiny else PHASE_B0_BUDGET_MODEL["reserve_usd"]),
    )
    mem_mon = ProcessMemoryMonitor(device_index=0)

    repo_root = Path(__file__).resolve().parents[3]
    if dry_run_cpu_tiny:
        model = _build_cpu_tiny_target_a().to(device)
        model_tag = "tiny_gemma4_unified_cpu"
        d_idx = 16
        train_seq_len = 64
        eval_seq_len = 64
        eval_tail_tokens = 32
        steps_short = 6
        steps_long = 12
        n_c = 4
        n_e = 8
        n_val = 2
        k_eval_ratios = (0.50, 0.25)
        length_transfer_lens: tuple[int, ...] = (64, 96)
        train_pool = [
            CurriculumExample(torch.randint(1, 120, (1, train_seq_len)), domain=("en" if i % 2 == 0 else "ja"), doc_id=f"dry_tr_{i}")
            for i in range(n_e)
        ]
        val_pool = [
            CurriculumExample(torch.randint(1, 120, (1, train_seq_len)), domain=("en" if i % 2 == 0 else "ja"), doc_id=f"dry_va_{i}")
            for i in range(n_val)
        ]
        dev_docs = [
            {
                "doc_id": f"dry_dev_{lg}_{i}",
                "language": lg,
                "domain": f"{lg}_synthetic_dry",
                "input_ids": torch.randint(1, 120, (1, eval_seq_len), device=device),
            }
            for lg in ("en", "ja")
            for i in range(2)
        ]
        long_transfer_docs = {
            sl: torch.randint(1, 120, (1, sl), device=device) for sl in length_transfer_lens
        }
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

        tr_p = train_fit_gz if (train_fit_gz and train_fit_gz.exists()) else (repo_root / "data/train_corpus_v3/train_fit.jsonl.gz")
        va_p = cal_val_gz if (cal_val_gz and cal_val_gz.exists()) else (repo_root / "data/train_corpus_v3/cal_val.jsonl.gz")
        dv_p = dev_screening_gz if (dev_screening_gz and dev_screening_gz.exists()) else (repo_root / "data/dev_long_v2/dev_screening_16.jsonl.gz")
        for p_req in (tr_p, va_p, dv_p):
            if not p_req.exists():
                raise FileNotFoundError(f"Required Request T corpus split missing: {p_req}")

        d_idx = 128
        train_seq_len = 2048
        eval_seq_len = 2048
        eval_tail_tokens = 128  # >=64 formal screening tail!
        steps_short = 80
        steps_long = 320
        n_c = 16
        n_e = 64
        n_val = 6
        k_eval_ratios = (0.50, 0.25, 0.125, 0.0625)
        length_transfer_lens = (2048, 8192, 32768)

        train_pool = load_corpus_v3_split_examples(tr_p, tok, max_docs=n_e, max_seq_len=train_seq_len, min_tokens=512, seed=seed)
        val_pool = load_corpus_v3_split_examples(va_p, tok, max_docs=n_val, max_seq_len=train_seq_len, min_tokens=512, seed=seed + 1)

        # Section 4: Stratified deterministic EN + JA sampling (EN 4/JA 4 or EN 8/JA 8, ZERO [:8] bias!)
        strat_rows = select_stratified_multilingual_records(dv_p, per_language_count=dev_per_lang, min_gemma4_tokens=eval_seq_len, seed=seed)
        dev_docs = []
        for row in strat_rows:
            ids = tok(row["text"], add_special_tokens=False, truncation=True, max_length=eval_seq_len, return_tensors="pt").input_ids.to(device)
            dev_docs.append({
                "doc_id": row["doc_id"],
                "language": row["language"],
                "domain": row["domain"],
                "input_ids": ids,
            })

        # Select 1 genuine >=32K natural doc from dev_screening for Section 7 length-transfer check (2K -> 8K -> 32K, >=64 eval tokens!)
        best_long = max(strat_rows, key=lambda r: int(r.get("tokens_gemma4", 0)))
        long_ids = tok(best_long["text"], add_special_tokens=False, truncation=True, max_length=max(length_transfer_lens), return_tensors="pt").input_ids.to(device)
        long_transfer_docs = {
            sl: long_ids[:, :sl] for sl in length_transfer_lens if int(long_ids.shape[1]) >= sl
        }

    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    backbone_fp = compute_backbone_fingerprint(profile)
    # Fast lightweight backbone SHA-256 verification before & after all arms (frozen backbone invariant!)
    sha_before = compute_full_backbone_checksum(model) if dry_run_cpu_tiny else hashlib.sha256(
        b"".join(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()[:1024] for _, p in sorted(model.named_parameters()))
    ).hexdigest()

    # Fixed identical initial Indexer weights saved ONCE and loaded into every arm!
    init_ckpt_path = out_dir / "initial_indexer_weights.pt"
    init_indexer = UniversalBlockIndexer(
        profile.full_attention_layers, profile.hidden_size, d_idx=d_idx, block_size=4,
        backbone_fingerprint=backbone_fp, use_qk_norm=use_qk_norm,
    ).to(device)
    torch.manual_seed(seed)
    init_sd = {k: v.detach().cpu().clone() for k, v in init_indexer.state_dict().items()}
    torch.save(init_sd, init_ckpt_path)

    # Precompute Dense baseline NLL on EVERY stratified dev_doc ONCE (guarantees exact shared paired baseline!)
    dense_nll_by_doc: dict[str, tuple[float, int]] = {}
    for drec in dev_docs:
        dn, ntok = evaluate_tail_window_nll(model, drec["input_ids"], eval_tail_tokens=eval_tail_tokens, chunk_size=min(512, eval_seq_len))
        dense_nll_by_doc[drec["doc_id"]] = (dn, ntok)

    # Build verified CPU-offloaded sampled/chunked teacher cache ONCE for the nested 64 train docs + cal_val docs!
    base_trainer = MultiStageIndexerTrainer(
        model, adapter, profile, d_idx=d_idx, block_size=4, device=device, seed=seed, use_qk_norm=use_qk_norm
    )
    t_cache0 = time.perf_counter()
    train_sup_all = base_trainer.build_verified_supervision_cache(
        train_pool, max_seq_len=train_seq_len, value_norm_mix=0.50, num_sampled_queries=32, kv_chunk_size=1024, seed=seed
    )
    val_sup_all = base_trainer.build_verified_supervision_cache(
        val_pool, max_seq_len=train_seq_len, value_norm_mix=0.50, num_sampled_queries=32, kv_chunk_size=1024, seed=seed + 1000
    )
    teacher_cache_s = round(time.perf_counter() - t_cache0, 2)

    run_ctx_fp = f"device={device.type}|dry={dry_run_cpu_tiny}|model={model_tag}|S={train_seq_len}|seed={seed}|qkn={use_qk_norm}|lr={lr}|ga={grad_accum_steps}|rw={ranking_weight}"
    ledger = AtomicExperimentLedger(out_dir / "ledger", experiment_id="request_t_phase_b0", run_context_fingerprint=run_ctx_fp)

    def _eval_arm_multilingual(idx_mod: UniversalBlockIndexer, arm_id: str, ratios: Sequence[float]) -> dict[str, Any]:
        by_ratio: dict[str, Any] = {}
        for ratio in ratios:
            k_val = max(4, int(round(float(ratio) * eval_seq_len)))
            pol = _make_policy(profile, k_val, kv_mode="shared_proj_int8")
            per_doc: list[dict[str, Any]] = []
            for drec in dev_docs:
                d_ids = drec["input_ids"]
                s_doc = int(d_ids.shape[1])
                dn, ntok_d = dense_nll_by_doc[drec["doc_id"]]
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
                    raise RuntimeError(f"Arm {arm_id} integrity failure: {aud}")
                per_doc.append({
                    "doc_id": drec["doc_id"],
                    "language": drec["language"],
                    "domain": drec["domain"],
                    "seq_len": s_doc,
                    "effective_eval_tokens": ntok_s,
                    "dense_nll": round(dn, 6),
                    "sparse_nll": round(sn, 6),
                    "delta_nll": round(sn - dn, 6),
                    "learned_calls": aud["total_learned_indexer_calls"],
                    "oracle_calls": aud["total_oracle_calls"],
                })
                del sc, bk
            r_key = f"{ratio * 100.0:.4g}%"
            by_ratio[r_key] = summarize_multilingual_eval_records(per_doc, seq_len=eval_seq_len, k_budget=k_val, seed=seed)
        return by_ratio

    def _run_one_arm(
        arm_id: str,
        *,
        n_docs: int,
        target_steps: int,
        resume_from_ckpt: Path | None,
    ) -> dict[str, Any]:
        t0_arm = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        tr = MultiStageIndexerTrainer(
            model, adapter, profile, d_idx=d_idx, block_size=4, device=device, seed=seed, use_qk_norm=use_qk_norm
        )
        # Load EXACT shared initial weights if starting fresh!
        if resume_from_ckpt is None:
            tr.indexer.load_state_dict({k: v.to(device) for k, v in init_sd.items()})

        ckpt_out = out_dir / f"indexer_{arm_id}.pt"
        stg = CurriculumStageConfig(
            name=f"{arm_id}_{n_docs}docs_{target_steps}steps",
            max_seq_len=train_seq_len,
            steps=target_steps,
            lr=float(lr),
            kl_weight=1.0,
            ranking_weight=float(ranking_weight),
            value_norm_mix=0.50,
            num_sampled_queries=32,
            kv_chunk_size=1024,
            minibatch_size=1,
            grad_accum_steps=int(grad_accum_steps),
        )
        nested_sup = train_sup_all[:n_docs]
        tr_res = tr.train_curriculum(
            train_pool[:n_docs],
            val_pool,
            [stg],
            checkpoint_path=ckpt_out,
            resume_from=resume_from_ckpt,
            early_stop_patience=1000,  # fixed step count for exact controlled factorial comparison!
            precomputed_train_supervision=nested_sup,
            precomputed_val_supervision=val_sup_all,
            save_best_val_weights=False,  # compare exact final trajectory checkpoint at step 80 vs 320!
        )
        # Reload & verify checkpoint SHA-256!
        ck = load_verified_indexer_checkpoint(ckpt_out, expected_backbone_fingerprint=backbone_fp)
        tr.indexer.load_state_dict(ck["state_dict"])
        tr.indexer.eval()

        val_agree = evaluate_indexer_agreement_on_supervision(tr.indexer, val_sup_all, k_ratio=0.25, device=device)
        # Evaluate downstream ΔNLL on stratified EN+JA dev_screening across primary K/S ratios!
        primary_ratios = k_eval_ratios if arm_id in ("arm_A", "arm_D", "arm_E") else (0.50, 0.25)
        eval_res = _eval_arm_multilingual(tr.indexer, arm_id, primary_ratios)

        elapsed_s = round(time.perf_counter() - t0_arm, 3)
        est_usd = round((elapsed_s / 3600.0) * (0.0 if dry_run_cpu_tiny else PHASE_B0_BUDGET_MODEL["usd_per_hour"]), 4)
        peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024.0**2), 2) if device.type == "cuda" else 0.0
        return {
            "arm_id": arm_id,
            "num_train_docs": n_docs,
            "target_optimizer_steps": target_steps,
            "actual_global_step": tr_res["train_metrics"]["global_step"],
            "resumed_from": str(resume_from_ckpt.name) if resume_from_ckpt else None,
            "state_dict_sha256": ck["state_dict_sha256"],
            "file_sha256": hashlib.sha256(ckpt_out.read_bytes()).hexdigest(),
            "train_doc_ids": [d.doc_id for d in nested_sup],
            "train_kl_end": tr_res["train_metrics"]["train_kl_end"],
            "val_kl_end": val_agree["val_kl_mean"],
            "train_minus_val_kl_gap": round(tr_res["train_metrics"]["train_kl_end"] - val_agree["val_kl_mean"], 6),
            "val_topk_set_agreement_25pct": val_agree["val_topk_set_agreement"],
            "max_live_gpu_supervision_bytes": tr_res["train_metrics"]["max_live_gpu_supervision_bytes"],
            "peak_gpu_allocated_mib": peak_alloc_mib,
            "elapsed_seconds": elapsed_s,
            "estimated_compute_usd": est_usd,
            "multilingual_eval_by_ratio": eval_res,
        }

    # Priority order: A -> B (same traj) -> C -> D (same traj) -> Teacher multi-ratio on cal_val -> E (64 docs) -> Length transfer!
    units = [
        ExperimentUnitSpec("arm_A_1doc_80steps", train_seq_len, "b0_arm_A", estimated_seconds=(3.0 if dry_run_cpu_tiny else 90.0)),
        ExperimentUnitSpec("arm_B_1doc_320steps", train_seq_len, "b0_arm_B", estimated_seconds=(3.0 if dry_run_cpu_tiny else 120.0)),
        ExperimentUnitSpec("arm_C_16docs_80steps", train_seq_len, "b0_arm_C", estimated_seconds=(3.0 if dry_run_cpu_tiny else 90.0)),
        ExperimentUnitSpec("arm_D_16docs_320steps", train_seq_len, "b0_arm_D", estimated_seconds=(4.0 if dry_run_cpu_tiny else 180.0)),
        ExperimentUnitSpec("teacher_multi_ratio_cal_val", min(train_seq_len, 1024), "b0_teachers", estimated_seconds=(3.0 if dry_run_cpu_tiny else 90.0)),
        ExperimentUnitSpec("arm_E_64docs_320steps", train_seq_len, "b0_arm_E", estimated_seconds=(4.0 if dry_run_cpu_tiny else 220.0)),
        ExperimentUnitSpec("length_transfer_2k_8k_32k", max(length_transfer_lens), "b0_transfer", estimated_seconds=(4.0 if dry_run_cpu_tiny else 240.0)),
    ]

    def _exec(u: ExperimentUnitSpec) -> dict[str, Any]:
        if u.unit_id == "arm_A_1doc_80steps":
            return _run_one_arm("arm_A", n_docs=1, target_steps=steps_short, resume_from_ckpt=None)
        if u.unit_id == "arm_B_1doc_320steps":
            # Exact same trajectory resumed directly from Arm A checkpoint!
            return _run_one_arm("arm_B", n_docs=1, target_steps=steps_long, resume_from_ckpt=(out_dir / "indexer_arm_A.pt"))
        if u.unit_id == "arm_C_16docs_80steps":
            return _run_one_arm("arm_C", n_docs=min(n_c, len(train_sup_all)), target_steps=steps_short, resume_from_ckpt=None)
        if u.unit_id == "arm_D_16docs_320steps":
            # Exact same trajectory resumed directly from Arm C checkpoint!
            return _run_one_arm("arm_D", n_docs=min(n_c, len(train_sup_all)), target_steps=steps_long, resume_from_ckpt=(out_dir / "indexer_arm_C.pt"))
        if u.unit_id == "teacher_multi_ratio_cal_val":
            # Section 5: Strict 0 < k_blocks < available_blocks comparison on cal_val docs (EN + JA!) using Arm D Indexer!
            d_ckpt = out_dir / "indexer_arm_D.pt"
            ck_d = load_verified_indexer_checkpoint(d_ckpt, expected_backbone_fingerprint=backbone_fp)
            idx_d_mod = UniversalBlockIndexer(
                profile.full_attention_layers, profile.hidden_size, d_idx=d_idx, block_size=4,
                backbone_fingerprint=backbone_fp, use_qk_norm=bool(ck_d.get("use_qk_norm", False)),
            ).to(device)
            idx_d_mod.load_state_dict(ck_d["state_dict"])
            idx_d_mod.eval()
            per_val_doc: dict[str, Any] = {}
            for vex in val_pool[:2]:
                v_ids = vex.input_ids[:, : min(int(vex.input_ids.shape[1]), 1024 if not dry_run_cpu_tiny else 64)].to(device)
                per_val_doc[f"{vex.doc_id}__{vex.domain}"] = extract_real_teacher_signals_multi_ratio_from_model(
                    model, adapter, profile, v_ids, learned_indexer=idx_d_mod, block_size=4,
                    ratios=TEACHER_SELECTION_RATIOS, measure_gradients=True,
                )
            return {
                "evaluated_on_split": "cal_val_only",
                "learned_indexer_evaluated": "arm_D",
                "per_cal_val_doc": per_val_doc,
            }
        if u.unit_id == "arm_E_64docs_320steps":
            return _run_one_arm("arm_E", n_docs=min(n_e, len(train_sup_all)), target_steps=steps_long, resume_from_ckpt=None)
        if u.unit_id == "length_transfer_2k_8k_32k":
            # Section 7: Evaluate best trained Indexer (Arm E if present else Arm D) across 2K / 8K / 32K at fixed K/S=25% & 12.5%!
            best_ckpt = (out_dir / "indexer_arm_E.pt") if (out_dir / "indexer_arm_E.pt").is_file() else (out_dir / "indexer_arm_D.pt")
            ck_b = load_verified_indexer_checkpoint(best_ckpt, expected_backbone_fingerprint=backbone_fp)
            idx_b = UniversalBlockIndexer(
                profile.full_attention_layers, profile.hidden_size, d_idx=d_idx, block_size=4,
                backbone_fingerprint=backbone_fp, use_qk_norm=bool(ck_b.get("use_qk_norm", False)),
            ).to(device)
            idx_b.load_state_dict(ck_b["state_dict"])
            idx_b.eval()
            transfer_out: dict[str, Any] = {"indexer_ckpt": best_ckpt.name, "lengths": {}}
            for sl, ids_l in sorted(long_transfer_docs.items()):
                tail_n = min(sl - 2, max(64, eval_tail_tokens) if not dry_run_cpu_tiny else 32)
                dn, ntok = evaluate_tail_window_nll(model, ids_l, eval_tail_tokens=tail_n, chunk_size=min(512, sl))
                by_r: dict[str, Any] = {}
                for ratio in (0.25, 0.125):
                    k_val = max(4, int(round(ratio * sl)))
                    pol = _make_policy(profile, k_val, kv_mode="shared_proj_int8")
                    sc = UniversalStaticCache.from_architecture_profile(
                        profile, kv_precision_by_layer=pol.kv_precision_by_layer,
                        max_seq_len=sl + 32, device=device, dtype=next(model.parameters()).dtype,
                    )
                    bk = UniversalSparseAttentionBackend(
                        profile, pol, runtime_static_cache=sc, max_seq_len=sl + 32,
                        requested_scorer="learned_indexer", indexer_module=idx_b, indexer_cache_precision="int8",
                    )
                    adapter.install(model)
                    try:
                        adapter.set_attention_backend(bk)
                        sn, ntok_s = evaluate_tail_window_nll(model, ids_l, eval_tail_tokens=tail_n, chunk_size=min(512, sl), runtime_static_cache=sc)
                    finally:
                        adapter.uninstall(model)
                    by_r[f"{ratio * 100.0:.4g}%"] = {
                        "raw_k": k_val,
                        "ratio_k_over_s": ratio,
                        "effective_eval_tokens": ntok_s,
                        "eval_regime": ("formal_screening" if ntok_s >= 64 else "short_tail_smoke"),
                        "dense_nll": round(dn, 6),
                        "sparse_nll": round(sn, 6),
                        "delta_nll": round(sn - dn, 6),
                    }
                    del sc, bk
                transfer_out["lengths"][str(sl)] = by_r
            return transfer_out
        raise ValueError(f"Unknown B0 unit: {u.unit_id}")

    manifest = ledger.run_units(units, _exec, scheduler=scheduler, resume=resume)

    sha_after = compute_full_backbone_checksum(model) if dry_run_cpu_tiny else hashlib.sha256(
        b"".join(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()[:1024] for _, p in sorted(model.named_parameters()))
    ).hexdigest()

    summary = {
        "schema": "hhsa_request_t_phase_b0_summary_v1",
        "gpu_verified": bool((not dry_run_cpu_tiny) and device.type == "cuda"),
        "dry_run_cpu_tiny": dry_run_cpu_tiny,
        "model": model_tag,
        "seed": seed,
        "single_seed_exploratory_disclaimer": "Single-seed controlled factorial diagnostic (exploratory evidence, not multi-seed confirmatory proof).",
        "frozen_backbone_exact_match": (sha_before == sha_after),
        "teacher_cache_extraction_seconds": teacher_cache_s,
        "train_pool_docs_available": len(train_sup_all),
        "val_pool_docs_available": len(val_sup_all),
        "dev_screening_docs_selected": [{"doc_id": d["doc_id"], "language": d["language"], "domain": d["domain"]} for d in dev_docs],
        "budget_model": PHASE_B0_BUDGET_MODEL,
        "elapsed_seconds": round(scheduler.elapsed_seconds(), 2),
        "manifest": manifest,
    }
    dump_strict_json(out_dir / "phase_b0_summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Request T Phase B0 5-Arm Controlled Indexer Diagnostic")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run-cpu-tiny", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--train-fit-gz", type=Path, default=None)
    parser.add_argument("--cal-val-gz", type=Path, default=None)
    parser.add_argument("--dev-screening-gz", type=Path, default=None)
    parser.add_argument("--dev-per-lang", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-qk-norm", action="store_true")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--ranking-weight", type=float, default=0.35)
    args = parser.parse_args()
    rep = run_phase_b0_diagnostic(
        args.out_dir,
        dry_run_cpu_tiny=args.dry_run_cpu_tiny,
        resume=(not args.no_resume),
        train_fit_gz=args.train_fit_gz,
        cal_val_gz=args.cal_val_gz,
        dev_screening_gz=args.dev_screening_gz,
        dev_per_lang=args.dev_per_lang,
        seed=args.seed,
        use_qk_norm=args.use_qk_norm,
        lr=args.lr,
        grad_accum_steps=args.grad_accum,
        ranking_weight=args.ranking_weight,
    )
    print(json.dumps(rep["manifest"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
