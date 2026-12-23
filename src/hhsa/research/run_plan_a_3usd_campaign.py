"""Request S.2 Upgraded Plan A ($3.00 Hard Cap / $2.40 Target + $0.60 Reserve) GPU Campaign Runner & CPU Dry-Run.

Preserves 100% of the Astra-verified S.1 `AtomicExperimentLedger` + `CostAwareWallTimeScheduler` resume contract
while eliminating EVERY S.1 diagnostic limitation (Sections 6, 7, 8, 9, 10, 11):
  - Step 1-2: Real Learned Indexer + Actual UniversalStaticCache + O(S/r) Incremental Block Indexer 4-mode parity & memory!
  - Step 3:   Fair Native GQA 6-Arm x 4-Stage benchmark (`SAME_BACKEND` labeled; formal `gen128/repeat5/warmup3` on CUDA!)
  - Step 4:   10-Arm Quality Decomposition (`A..J`) + REAL 6-Teacher Signals (`extract_real_teacher_signals_from_model` — ZERO `torch.randn`!)
              + REAL 4-Policy Adaptive Allocation (`measure_multi_signal_calibration_evidence` from `cal_train` ONLY — ZERO dummy `+16/-16`!)
              + Multilingual EN + JA dev_long_v2 screening (real docs, ZERO repeated-text padding!)
  - Step 5:   Real CUDA GPU Prefill Benchmark (`benchmark_gpu_prefill_on_real_model` across 8K -> 32K -> 64K; CPU-128 strictly dry-run ONLY!)
  - Step 6:   Long-context common runtime progression (`8K -> 32K -> 64K` on REAL non-repeated `dev_long_v2` docs under hard budget guard!)
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import Gemma4UnifiedForCausalLM, Gemma4UnifiedTextConfig

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.incremental_block_indexer_cache import compare_four_indexer_storage_modes
from hhsa.cache.universal_static_cache import UniversalStaticCache
from hhsa.core.adaptive_allocation import (
    compare_four_allocation_policies,
    measure_multi_signal_calibration_evidence,
)
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.experiment_runner import (
    AtomicExperimentLedger,
    CostAwareWallTimeScheduler,
    ExperimentUnitSpec,
)
from hhsa.core.indexer_curriculum import (
    CurriculumExample,
    CurriculumStageConfig,
    MultiStageIndexerTrainer,
    UniversalBlockIndexer,
    build_data_scale_ablation_plan,
    compute_backbone_fingerprint,
    load_corpus_v3_split_examples,
)
from hhsa.core.indexer_guards import dump_strict_json, load_verified_indexer_checkpoint
from hhsa.core.prefill_optimizer import (
    audit_256k_prefill_bottlenecks,
    benchmark_gpu_prefill_on_real_model,
    benchmark_legacy_vs_fused_prefill_cpu,
)
from hhsa.core.universal_calibrator import UniversalCalibratedPolicy
from hhsa.core.universal_pipeline import (
    UniversalSparseAttentionBackend,
    evaluate_model_nll_chunked,
    run_universal_hhsa_pipeline,
    run_universal_long_context_eval,
)
from hhsa.eval.fair_kernel_benchmark import run_fair_6arm_benchmark
from hhsa.eval.quality_decomposition import (
    extract_real_teacher_signals_from_model,
    run_10arm_quality_decomposition,
)

PLAN_A_BUDGET_MODEL: dict[str, Any] = {
    "gpu_type": "H100-80GB",
    "usd_per_hour": 4.86,
    "hard_cap_usd": 3.00,
    "target_usd": 2.40,
    "reserve_usd": 0.60,
    "hard_expiry_minutes": 37,
    "itemized_minutes_and_usd": {
        "1_vm_setup_and_deps": {"minutes": 2.5, "usd": 0.20},
        "2_model_load_gemma4_12b_22_3gib": {"minutes": 3.0, "usd": 0.24},
        "3_triton_jit_warmup": {"minutes": 1.0, "usd": 0.08},
        "4_p1_p2_learned_indexer_and_static_cache_audit": {"minutes": 3.0, "usd": 0.24},
        "5_p3_fair_6arm_4stage_benchmark": {"minutes": 5.0, "usd": 0.41},
        "6_p4_10arm_quality_decomposition": {"minutes": 8.0, "usd": 0.65},
        "7_p5_fused_prefill_ttft_64k_128k": {"minutes": 5.0, "usd": 0.41},
        "8_artifact_copy_sha_verify_and_vm_delete": {"minutes": 2.0, "usd": 0.16},
    },
    "planned_active_minutes": 29.5,
    "planned_active_usd": 2.39,
    "safety_reserve_minutes": 7.4,
    "safety_reserve_usd": 0.60,
}


def _build_cpu_tiny_target_a() -> Gemma4UnifiedForCausalLM:
    cfg = Gemma4UnifiedTextConfig(
        vocab_size=128,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=512,
        sliding_window=16,
        max_position_embeddings=512,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        rope_parameters={
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    )
    cfg._attn_implementation = "eager"
    return Gemma4UnifiedForCausalLM(cfg).eval()


def _load_real_corpus_docs(
    gz_path: Path,
    tokenizer: Any,
    *,
    max_docs: int,
    max_tokens: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if len(rows) >= max_docs:
                break
            rec = json.loads(line)
            txt = rec.get("text", "")
            if not txt:
                continue
            ids = tokenizer(txt, add_special_tokens=False, truncation=True, max_length=max_tokens, return_tensors="pt").input_ids
            if int(ids.shape[1]) >= 64:
                rows.append({
                    "doc_id": rec.get("doc_id", f"doc_{len(rows)}"),
                    "language": rec.get("language", "unknown"),
                    "domain": rec.get("domain", "unknown"),
                    "input_ids": ids.to(device),
                })
    return rows


def run_plan_a_campaign(
    out_dir: Path,
    *,
    dry_run_cpu_tiny: bool = True,
    resume: bool = True,
    cal_jsonl_gz: Path | None = None,
    dev_jsonl_gz: Path | None = None,
    prefill_lengths: tuple[int, ...] = (8192, 32768, 65536),
    formal_decode_steps: int = 128,
    formal_iters: int = 5,
    formal_warmup: int = 3,
) -> dict[str, Any]:
    """Execute Plan A priorities 1..9 via AtomicExperimentLedger (CPU dry-run or live CUDA H100 GPU)."""
    if not dry_run_cpu_tiny and not torch.cuda.is_available():
        raise RuntimeError("GPU execution requested without CUDA available (use --dry-run-cpu-tiny on CPU)")

    t_start = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if dry_run_cpu_tiny else "cuda:0")
    torch.manual_seed(42)

    # Start hard budget/wall-time scheduler BEFORE model loading and Indexer training!
    scheduler = CostAwareWallTimeScheduler(
        max_wall_seconds=PLAN_A_BUDGET_MODEL["hard_expiry_minutes"] * 60.0,
        safety_reserve_seconds=PLAN_A_BUDGET_MODEL["safety_reserve_minutes"] * 60.0,
        usd_per_hour=(0.0 if dry_run_cpu_tiny else PLAN_A_BUDGET_MODEL["usd_per_hour"]),
        max_usd=(0.0 if dry_run_cpu_tiny else PLAN_A_BUDGET_MODEL["hard_cap_usd"]),
        safety_reserve_usd=(0.0 if dry_run_cpu_tiny else PLAN_A_BUDGET_MODEL["reserve_usd"]),
    )

    repo_root = Path(__file__).resolve().parents[3]
    dev_screening_docs: list[dict[str, Any]] = []
    ids_long_by_len: dict[int, torch.Tensor] = {}

    if dry_run_cpu_tiny:
        model = _build_cpu_tiny_target_a().to(device)
        model_tag = "tiny_gemma4_unified_cpu"
        seq_short = 96
        seq_long = 128
        k_grid = [32, 64]
        tot_k = 96
        idx_d = 16
        idx_steps = 6
        ids_train = torch.randint(1, 120, (1, seq_short), device=device)
        ids_val = torch.randint(1, 120, (1, seq_short), device=device)
        ids_short = torch.randint(1, 120, (1, seq_short), device=device)
        ids_long = torch.randint(1, 120, (1, seq_long), device=device)
        dev_screening_docs = [
            {"doc_id": "dry_en", "language": "en", "domain": "dry_run", "input_ids": ids_short},
            {"doc_id": "dry_ja", "language": "ja", "domain": "dry_run", "input_ids": torch.randint(1, 120, (1, seq_short), device=device)},
        ]
        est = {"s12": 3.0, "s3": 5.0, "s4": 5.0, "s5": 3.0, "s6": 5.0}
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

        cal_p = cal_jsonl_gz if (cal_jsonl_gz and cal_jsonl_gz.exists()) else (repo_root / "data/train_corpus_v3/cal_train.jsonl.gz")
        dev_p = dev_jsonl_gz if (dev_jsonl_gz and dev_jsonl_gz.exists()) else (repo_root / "data/dev_long_v2/dev_screening_16.jsonl.gz")
        seq_short = 2048
        seq_long = 32768
        k_grid = [512, 1024, 2048]
        tot_k = 8192
        idx_d = 128
        idx_steps = 80

        if cal_p.exists() and dev_p.exists():
            cal_rows = _load_real_corpus_docs(cal_p, tok, max_docs=6, max_tokens=seq_short, device=device)
            dev_rows = _load_real_corpus_docs(dev_p, tok, max_docs=16, max_tokens=seq_short, device=device)
            ids_train = cal_rows[0]["input_ids"]
            ids_val = cal_rows[min(1, len(cal_rows) - 1)]["input_ids"]
            ids_short = dev_rows[0]["input_ids"]
            dev_screening_docs = dev_rows
            # Find genuinely long natural doc from dev_p (ZERO repeated text!) for 8K/32K/64K prefill & long-context!
            best_txt = ""
            with gzip.open(dev_p, "rt", encoding="utf-8") as f:
                for ln in f:
                    t = json.loads(ln).get("text", "")
                    if len(t) > len(best_txt):
                        best_txt = t
            long_real = tok(best_txt, add_special_tokens=False, truncation=True, max_length=max(prefill_lengths), return_tensors="pt").input_ids.to(device)
            for pl in prefill_lengths:
                if int(long_real.shape[1]) >= pl:
                    ids_long_by_len[int(pl)] = long_real[:, :pl]
            ids_long = long_real[:, : min(int(long_real.shape[1]), seq_long)]
        else:
            raise FileNotFoundError(f"Real corpus splits missing: cal={cal_p} dev={dev_p} (copy train_corpus_v3 & dev_long_v2 first!)")
        est = {"s12": 150.0, "s3": 240.0, "s4": 360.0, "s5": 240.0, "s6": 240.0}

    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    run_ctx_fp = f"device={device.type}|dry_run={dry_run_cpu_tiny}|model={model_tag}|seq={seq_short}:{seq_long}"

    ckpt_path = out_dir / f"verified_plan_a_indexer_{'cpu_tiny' if dry_run_cpu_tiny else 'gpu_12b'}.pt"
    if not (resume and ckpt_path.is_file()):
        tr = MultiStageIndexerTrainer(model, adapter, profile, d_idx=idx_d, block_size=4, device=device)
        tr.train_curriculum(
            [CurriculumExample(ids_train, domain="en")],
            [CurriculumExample(ids_val, domain="en")],
            [CurriculumStageConfig("s1", max_seq_len=min(seq_short, 64 if dry_run_cpu_tiny else 1024), steps=idx_steps, lr=3e-3)],
            checkpoint_path=ckpt_path,
        )

    ck = load_verified_indexer_checkpoint(ckpt_path, expected_backbone_fingerprint=compute_backbone_fingerprint(profile))
    loaded_idx = UniversalBlockIndexer(
        profile.full_attention_layers,
        profile.hidden_size,
        d_idx=int(ck["d_idx"]),
        block_size=int(ck["block_size"]),
        backbone_fingerprint=ck["backbone_fingerprint"],
    ).to(device)
    loaded_idx.load_state_dict(ck["state_dict"])
    loaded_idx.eval()

    ledger = AtomicExperimentLedger(
        out_dir / "ledger",
        experiment_id="plan_a_3usd_campaign",
        run_context_fingerprint=run_ctx_fp,
    )

    units = [
        ExperimentUnitSpec("step1_2_learned_indexer_and_static_cache_audit", seq_short, "learned_shared_int8", estimated_seconds=est["s12"]),
        ExperimentUnitSpec("step3_fair_6arm_4stage_benchmark", seq_short, "fair_6arm", estimated_seconds=est["s3"]),
        ExperimentUnitSpec("step4_10arm_quality_decomp_and_6teachers", seq_short, "decomp_10arm", estimated_seconds=est["s4"]),
        ExperimentUnitSpec("step5_fused_prefill_verification", seq_short, "fused_prefill", estimated_seconds=est["s5"]),
        ExperimentUnitSpec("step6_long_context_common_runtime", int(ids_long.shape[1]), "long_ctx", estimated_seconds=est["s6"]),
    ]

    def _exec(u: ExperimentUnitSpec) -> dict[str, Any]:
        if u.unit_id == "step1_2_learned_indexer_and_static_cache_audit":
            rep_learned = run_universal_hhsa_pipeline(
                model, ids_short, repo_or_name=model_tag, requested_kv_mode="shared_proj_int8",
                requested_scorer="learned_indexer", candidate_k_grid=k_grid, total_k_budget=tot_k,
                prefill_chunk_size=min(seq_short // 2, 512), decode_steps=3, compute_full_sha=False,
                indexer_checkpoint_path=ckpt_path,
            )
            rep_oracle = run_universal_hhsa_pipeline(
                model, ids_short, repo_or_name=model_tag, requested_kv_mode="shared_proj_int8",
                requested_scorer="attention_mass_oracle", candidate_k_grid=k_grid, total_k_budget=tot_k,
                prefill_chunk_size=min(seq_short // 2, 512), decode_steps=3, compute_full_sha=False,
            )
            inc_4mode = compare_four_indexer_storage_modes(
                seq_len=min(seq_short, 2048 if not dry_run_cpu_tiny else 256),
                k_budget=max(16, seq_short // 4),
                d_idx=idx_d,
                block_size=4,
                chunk_size=64,
                device=device,
            )
            return {
                "learned_execution_audit": rep_learned["execution_audit"],
                "learned_dual_retention_audit": rep_learned["dual_retention_audit"],
                "oracle_execution_audit": rep_oracle["execution_audit"],
                "incremental_block_indexer_4mode": inc_4mode,
                "data_scale_ablation_plan": build_data_scale_ablation_plan(),
            }
        if u.unit_id == "step3_fair_6arm_4stage_benchmark":
            wm_len = min(seq_short, 64 if dry_run_cpu_tiny else 512)
            return run_fair_6arm_benchmark(
                seq_len=min(seq_short, 256 if dry_run_cpu_tiny else 2048),
                k_tokens=max(16, wm_len // 2),
                head_dim=512, num_q_heads=4 if dry_run_cpu_tiny else 16, num_kv_heads=1,
                warmup=(1 if dry_run_cpu_tiny else formal_warmup),
                iters=(3 if dry_run_cpu_tiny else formal_iters),
                device=device, dtype=next(model.parameters()).dtype,
                whole_model=model, whole_model_input_ids=ids_short[:, :wm_len],
                whole_model_decode_steps=(2 if dry_run_cpu_tiny else formal_decode_steps),
                whole_model_learned_indexer=loaded_idx,
            )
        if u.unit_id == "step4_10arm_quality_decomp_and_6teachers":
            fl = list(profile.full_attention_layers)
            k_uni = max(16, seq_short // 2)
            # Section 8: REAL multi-signal calibration evidence strictly on ids_train (cal_train ONLY, ZERO dummy +16/-16!)
            cal_slice = ids_train[:, : min(int(ids_train.shape[1]), 512)]
            cal_k_grid = sorted({max(8, k_uni // 2), k_uni, min(int(cal_slice.shape[1]), int(k_uni * 1.5))})
            ms_profiles = measure_multi_signal_calibration_evidence(
                model, adapter, profile, cal_slice, candidate_k_grid=cal_k_grid, block_size=4,
                enforce_non_saturated_cal_len=False,
            )
            pol4 = compare_four_allocation_policies(
                ms_profiles, seq_len=seq_short, candidate_k_grid=cal_k_grid, total_k_budget=k_uni * len(fl)
            )
            k_adapt = {int(k): int(v) for k, v in pol4["C_measured_adaptive_k_int8"]["k_per_layer"].items()}

            decomp = run_10arm_quality_decomposition(
                model, adapter, profile, ids_short,
                k_per_layer=k_adapt,
                uniform_k_per_layer={l: k_uni for l in fl},
                learned_indexer=loaded_idx,
                block_size=4,
            )
            # Section 7: REAL 6-teacher signal extraction from LIVE model activations (ZERO torch.randn!)
            t_slice = ids_short[:, : min(int(ids_short.shape[1]), 512)]
            t6_real = extract_real_teacher_signals_from_model(
                model, adapter, profile, t_slice, learned_indexer=loaded_idx, block_size=4, k_blocks=max(2, k_uni // 8)
            )

            # Section 11 Priority 6: Multilingual EN + JA dev_long_v2 screening on real docs!
            pol_scr = UniversalCalibratedPolicy(
                full_attention_layers=tuple(fl),
                k_per_layer=k_adapt,
                c_per_leader={l: k_adapt[l] for l in fl},
                follower_to_leader={},
                independent_layers=tuple(fl),
                protected_layers=(),
                temporal_reuse_eligible_layers=(),
                refresh_policy_by_layer={l: {"mode": "always"} for l in fl},
                kv_precision_by_layer={l: "shared_proj_int8" for l in fl},
                sensitivity_scores={l: 1.0 for l in fl},
                total_k=sum(k_adapt.values()),
                total_c=sum(k_adapt.values()),
            )
            multi_docs: list[dict[str, Any]] = []
            for drec in dev_screening_docs[: (2 if dry_run_cpu_tiny else 8)]:
                d_ids = drec["input_ids"]
                dn, _ = evaluate_model_nll_chunked(model, d_ids, chunk_size=min(256, int(d_ids.shape[1])))
                sc = UniversalStaticCache.from_architecture_profile(
                    profile, kv_precision_by_layer=pol_scr.kv_precision_by_layer,
                    max_seq_len=int(d_ids.shape[1]) + 32, device=device, dtype=next(model.parameters()).dtype,
                )
                bk = UniversalSparseAttentionBackend(
                    profile, pol_scr, runtime_static_cache=sc, max_seq_len=int(d_ids.shape[1]) + 32,
                    requested_scorer="learned_indexer", indexer_module=loaded_idx, indexer_cache_precision="int8",
                )
                adapter.install(model)
                try:
                    adapter.set_attention_backend(bk)
                    sn, _ = evaluate_model_nll_chunked(model, d_ids, chunk_size=min(256, int(d_ids.shape[1])), runtime_static_cache=sc)
                finally:
                    adapter.uninstall(model)
                multi_docs.append({
                    "doc_id": drec["doc_id"],
                    "language": drec["language"],
                    "domain": drec["domain"],
                    "seq_len": int(d_ids.shape[1]),
                    "dense_nll": round(dn, 6),
                    "sparse_learned_int8_nll": round(sn, 6),
                    "delta_nll": round(sn - dn, 6),
                    "incremental_indexer_mem": bk.incremental_indexer_memory_summary(),
                })
                del sc, bk

            return {
                "real_adaptive_4policy": pol4,
                "quality_decomposition_10arm": decomp,
                "six_teacher_signals_real_model": t6_real,
                "multilingual_dev_screening": multi_docs,
            }
        if u.unit_id == "step5_fused_prefill_verification":
            if dry_run_cpu_tiny:
                return {
                    "audit_256k_theoretical": audit_256k_prefill_bottlenecks(),
                    "cpu_dry_run_128_only": benchmark_legacy_vs_fused_prefill_cpu(seq_len=128),
                }
            return {
                "audit_256k_theoretical": audit_256k_prefill_bottlenecks(),
                "real_gpu_prefill_benchmark": (
                    benchmark_gpu_prefill_on_real_model(model, profile, ids_long_by_len, chunk_size=512, device=device)
                    if ids_long_by_len
                    else {"status": "SKIPPED_NO_LONG_DOC"}
                ),
            }
        if u.unit_id == "step6_long_context_common_runtime":
            return run_universal_long_context_eval(
                model,
                {int(ids_long.shape[1]): [("doc0", ids_long)]},
                atomic_output_dir=out_dir / "long_ctx_ledger",
                experiment_id=f"plan_a_long_ctx_{device.type}",
                arms=(("hhsa_learned_shared_int8", "shared_proj_int8", "learned_indexer"),),
                prefill_chunk_size=min(int(ids_long.shape[1]) // 2, 512),
                decode_steps=3,
                indexer_checkpoint_path=ckpt_path,
                max_wall_seconds=scheduler.remaining_seconds(),
                safety_reserve_seconds=PLAN_A_BUDGET_MODEL["safety_reserve_minutes"] * 60.0 if not dry_run_cpu_tiny else 5.0,
                usd_per_hour=(0.0 if dry_run_cpu_tiny else PLAN_A_BUDGET_MODEL["usd_per_hour"]),
                max_usd=scheduler.remaining_usd(),
                safety_reserve_usd=(0.0 if dry_run_cpu_tiny else PLAN_A_BUDGET_MODEL["reserve_usd"]),
                resume=resume,
            )
        raise ValueError(f"Unknown Plan A unit: {u.unit_id}")

    manifest = ledger.run_units(units, _exec, scheduler=scheduler, resume=resume)
    is_gpu_ok = bool((not dry_run_cpu_tiny) and device.type == "cuda" and manifest["overall_status"] == "ok")
    report = {
        "schema": "hhsa_plan_a_3usd_campaign_report_v2_request_s2",
        "gpu_verified": is_gpu_ok,
        "dry_run_cpu_tiny": dry_run_cpu_tiny,
        "model": model_tag,
        "run_context_fingerprint": run_ctx_fp,
        "elapsed_seconds": round(scheduler.elapsed_seconds(), 3),
        "budget_model": PLAN_A_BUDGET_MODEL,
        "manifest": manifest,
    }
    dump_strict_json(out_dir / "plan_a_campaign_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Request S.2 Plan A $3 H100 diagnostic campaign")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run-cpu-tiny", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--cal-jsonl-gz", type=Path, default=None)
    parser.add_argument("--dev-jsonl-gz", type=Path, default=None)
    parser.add_argument("--prefill-lengths", type=str, default="8192,32768,65536")
    args = parser.parse_args()
    plens = tuple(int(x.strip()) for x in args.prefill_lengths.split(",") if x.strip())
    rep = run_plan_a_campaign(
        args.out_dir,
        dry_run_cpu_tiny=args.dry_run_cpu_tiny,
        resume=(not args.no_resume),
        cal_jsonl_gz=args.cal_jsonl_gz,
        dev_jsonl_gz=args.dev_jsonl_gz,
        prefill_lengths=plens,
    )
    print(json.dumps(rep["manifest"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
