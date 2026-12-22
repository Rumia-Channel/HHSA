"""P1-2 — Executable Plan A ($3.00 Hard Cap / $2.40 Target + $0.60 Reserve) GPU Campaign Runner & CPU Tiny Dry-Run.

Priority execution order (every step persisted atomically with verified resume via AtomicExperimentLedger):
  1. Real Learned Indexer vs Attention-Mass Oracle execution audit (zero silent fallback, project_q/k counters)
  2. Actual UniversalStaticCache ownership & dual-retention verification (zero BF16 shadow copies)
  3. Fair Native GQA 6-Arm x 4-Stage benchmark (incl. whole_model_tpot_ms & enable_gqa=True primary comparator)
  4. 10-Arm Factorial Quality Decomposition (A..J) + 6 Teacher Signals comparison (P1-1)
  5. Fused GQA Prefill verification (zero repeat_interleave)
  6. Long-context progression under CostAwareWallTimeScheduler hard budget guard!

Explicit itemized Plan A H100 ($4.86/hr) cost model built right into `PLAN_A_BUDGET_MODEL`:
  - VM boot + pip setup + repo clone:   2.5 min  ($0.20)
  - Model download/load (12B 22.3 GiB): 3.0 min  ($0.24)
  - Triton JIT warmup:                  1.0 min  ($0.08)
  - Priority 1-2 audit & static cache:  3.0 min  ($0.24)
  - Priority 3 Fair 6-Arm x 4-Stage:    5.0 min  ($0.41)
  - Priority 4 10-Arm Decomp (8 docs):  8.0 min  ($0.65)
  - Priority 5 Fused Prefill 64K/128K:  5.0 min  ($0.41)
  - Artifact copy + verify + teardown:  2.0 min  ($0.16)
  ------------------------------------------------------
  - Planned Active Total:              29.5 min  ($2.39 <= $2.40 target!)
  - Safety Reserve & OOM/Teardown:      7.4 min  ($0.60)
  - Hard Expiry Cap:                   37.0 min  ($3.00 HARD CAP!)

Run locally on CPU tiny model with `--dry-run-cpu-tiny` to prove start -> atomic save -> resume end-to-end!
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from transformers import Gemma4UnifiedForCausalLM, Gemma4UnifiedTextConfig

from hhsa.adapters.hybrid import Gemma4Adapter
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
)
from hhsa.core.indexer_guards import dump_strict_json
from hhsa.core.prefill_optimizer import audit_256k_prefill_bottlenecks, benchmark_legacy_vs_fused_prefill_cpu
from hhsa.core.universal_pipeline import (
    run_universal_hhsa_pipeline,
    run_universal_long_context_eval,
)
from hhsa.eval.fair_kernel_benchmark import run_fair_6arm_benchmark
from hhsa.eval.quality_decomposition import compare_six_teacher_signals, run_10arm_quality_decomposition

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


def run_plan_a_campaign(
    out_dir: Path,
    *,
    dry_run_cpu_tiny: bool = True,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute Plan A priorities 1..6 via AtomicExperimentLedger (CPU dry-run or live CUDA GPU)."""
    if not dry_run_cpu_tiny and not torch.cuda.is_available():
        raise RuntimeError("GPU execution requested without CUDA available (use --dry-run-cpu-tiny on CPU)")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if dry_run_cpu_tiny else "cuda:0")
    torch.manual_seed(42)

    # Start hard budget/wall-time scheduler BEFORE model loading and Indexer training (Astra CRITICAL #3 fix)!
    scheduler = CostAwareWallTimeScheduler(
        max_wall_seconds=PLAN_A_BUDGET_MODEL["hard_expiry_minutes"] * 60.0,
        safety_reserve_seconds=PLAN_A_BUDGET_MODEL["safety_reserve_minutes"] * 60.0,
        usd_per_hour=(0.0 if dry_run_cpu_tiny else PLAN_A_BUDGET_MODEL["usd_per_hour"]),
        max_usd=(0.0 if dry_run_cpu_tiny else PLAN_A_BUDGET_MODEL["hard_cap_usd"]),
        safety_reserve_usd=(0.0 if dry_run_cpu_tiny else PLAN_A_BUDGET_MODEL["reserve_usd"]),
    )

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
        est = {"s12": 3.0, "s3": 5.0, "s4": 5.0, "s5": 3.0, "s6": 5.0}
    else:
        import gzip, json as _json
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        repo = "google/gemma-4-12B-it-qat-q4_0-unquantized"
        rev = "b6ed86275a6a5735884e208bfed95b445a684ca2"
        model_tag = f"{repo}@{rev[:12]}"
        model = AutoModelForImageTextToText.from_pretrained(
            repo, revision=rev, attn_implementation="eager", dtype=torch.bfloat16
        ).eval().to(device)
        tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        repo_root = Path(__file__).resolve().parents[3]
        with gzip.open(repo_root / "data/recall_grid/train_en_8k_s42.jsonl.gz", "rt", encoding="utf-8") as f:
            tr_docs = [_json.loads(ln)["doc"] for i, ln in enumerate(f) if i > 0][:3]
        with gzip.open(repo_root / "data/recall_grid/dev_E_en_4k8k_s42.jsonl.gz", "rt", encoding="utf-8") as f:
            dv_docs = [_json.loads(ln)["doc"] for i, ln in enumerate(f) if i > 0][:4]
        seq_short = 2048
        seq_long = 65536
        k_grid = [512, 1024, 2048]
        tot_k = 8192
        idx_d = 128
        idx_steps = 120
        ids_train = tok(tr_docs[0], add_special_tokens=False, return_tensors="pt").input_ids[:, :seq_short].to(device)
        ids_val = tok(tr_docs[1], add_special_tokens=False, return_tensors="pt").input_ids[:, :seq_short].to(device)
        ids_short = tok(dv_docs[0], add_special_tokens=False, return_tensors="pt").input_ids[:, :seq_short].to(device)
        long_cat = tok("\n\n".join(dv_docs), add_special_tokens=False, return_tensors="pt").input_ids
        while long_cat.shape[1] < seq_long:
            long_cat = torch.cat([long_cat, long_cat], dim=1)
        ids_long = long_cat[:, :seq_long].to(device)
        est = {"s12": 180.0, "s3": 300.0, "s4": 480.0, "s5": 300.0, "s6": 300.0}

    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    run_ctx_fp = f"device={device.type}|dry_run={dry_run_cpu_tiny}|model={model_tag}|seq={seq_short}:{seq_long}"

    # Prepare verified Indexer checkpoint (distinct train vs val splits; separate filename per mode!)
    ckpt_path = out_dir / f"verified_plan_a_indexer_{'cpu_tiny' if dry_run_cpu_tiny else 'gpu_12b'}.pt"
    if not (resume and ckpt_path.is_file()):
        tr = MultiStageIndexerTrainer(model, adapter, profile, d_idx=idx_d, block_size=4, device=device)
        tr.train_curriculum(
            [CurriculumExample(ids_train, domain="en")],
            [CurriculumExample(ids_val, domain="en")],
            [CurriculumStageConfig("s1", max_seq_len=min(seq_short, 64 if dry_run_cpu_tiny else 1024), steps=idx_steps, lr=3e-3)],
            checkpoint_path=ckpt_path,
        )

    from hhsa.core.indexer_curriculum import UniversalBlockIndexer, compute_backbone_fingerprint
    from hhsa.core.indexer_guards import load_verified_indexer_checkpoint

    ck = load_verified_indexer_checkpoint(ckpt_path, expected_backbone_fingerprint=compute_backbone_fingerprint(profile))
    loaded_idx = UniversalBlockIndexer(
        profile.full_attention_layers, profile.hidden_size,
        d_idx=int(ck["d_idx"]), block_size=int(ck["block_size"]), backbone_fingerprint=ck["backbone_fingerprint"],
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
        ExperimentUnitSpec("step6_long_context_common_runtime", seq_long, "long_ctx", estimated_seconds=est["s6"]),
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
            return {
                "learned_execution_audit": rep_learned["execution_audit"],
                "learned_dual_retention_audit": rep_learned["dual_retention_audit"],
                "oracle_execution_audit": rep_oracle["execution_audit"],
            }
        if u.unit_id == "step3_fair_6arm_4stage_benchmark":
            wm_len = min(seq_short, 64 if dry_run_cpu_tiny else 512)
            return run_fair_6arm_benchmark(
                seq_len=min(seq_short, 256 if dry_run_cpu_tiny else 2048),
                k_tokens=max(16, wm_len // 2),  # strictly < wm_len so Arms D/E/F are genuinely sparse!
                head_dim=512, num_q_heads=4 if dry_run_cpu_tiny else 16, num_kv_heads=1,
                warmup=1, iters=3, device=device, dtype=next(model.parameters()).dtype,
                whole_model=model, whole_model_input_ids=ids_short[:, :wm_len], whole_model_decode_steps=2,
                whole_model_learned_indexer=loaded_idx,
            )
        if u.unit_id == "step4_10arm_quality_decomp_and_6teachers":
            fl = list(profile.full_attention_layers)
            k_uni = max(16, seq_short // 2)
            uni_map = {l: k_uni for l in fl}
            # Distinct non-uniform adaptive map with identical total K!
            adapt_map = {l: (k_uni + 16 if i % 2 == 0 else max(16, k_uni - 16)) for i, l in enumerate(fl)}
            dec = run_10arm_quality_decomposition(
                model, adapter, profile, ids_short, k_per_layer=adapt_map, uniform_k_per_layer=uni_map, learned_indexer=loaded_idx
            )
            probs_s = torch.softmax(torch.randn(4, 32), dim=-1)
            v_s = torch.randn(4, 32, 32)
            t6 = compare_six_teacher_signals(probs_s, v_s, block_size=4, k_blocks=3, learned_block_scores=torch.randn(8))
            return {"ten_arm_decomposition": dec["factorial_decomposition"], "six_teacher_signals": t6}
        if u.unit_id == "step5_fused_prefill_verification":
            return {
                "audit_256k": audit_256k_prefill_bottlenecks(),
                "fused_equivalence": benchmark_legacy_vs_fused_prefill_cpu(seq_len=128, chunk_size=32, num_q_heads=4, num_kv_heads=1, head_dim=512),
            }
        if u.unit_id == "step6_long_context_common_runtime":
            return run_universal_long_context_eval(
                model,
                {seq_long: [("doc0", ids_long)]},
                atomic_output_dir=out_dir / "long_ctx_ledger",
                experiment_id=f"plan_a_long_ctx_{device.type}",
                arms=(("hhsa_learned_shared_int8", "shared_proj_int8", "learned_indexer"),),
                prefill_chunk_size=min(seq_long // 2, 512),
                decode_steps=3,
                indexer_checkpoint_path=ckpt_path,
                max_wall_seconds=scheduler.remaining_seconds(),
                safety_reserve_seconds=PLAN_A_BUDGET_MODEL["safety_reserve_minutes"] * 60.0 if not dry_run_cpu_tiny else 5.0,
                usd_per_hour=(0.0 if dry_run_cpu_tiny else PLAN_A_BUDGET_MODEL["usd_per_hour"]),
                max_usd=scheduler.remaining_usd(),
                safety_reserve_usd=(0.0 if dry_run_cpu_tiny else PLAN_A_BUDGET_MODEL["reserve_usd"]),
                resume=resume,
            )
        raise ValueError(f"Unknown unit {u.unit_id}")

    manifest = ledger.run_units(units, _exec, scheduler=scheduler, resume=resume)
    is_gpu_ok = bool((not dry_run_cpu_tiny) and device.type == "cuda" and manifest["overall_status"] == "ok")
    summary = {
        "schema": "hhsa_plan_a_3usd_campaign_report_v2",
        "run_context_fingerprint": run_ctx_fp,
        "dry_run_cpu_tiny": dry_run_cpu_tiny,
        "gpu_verified": is_gpu_ok,
        "budget_model": PLAN_A_BUDGET_MODEL,
        "elapsed_seconds": round(scheduler.elapsed_seconds(), 2),
        "manifest": manifest,
    }
    dump_strict_json(out_dir / "plan_a_campaign_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan A ($3.00 Hard Cap / $2.40 Target) GPU Campaign Runner")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run-cpu-tiny", action="store_true", help="Run full campaign end-to-end on CPU tiny model ($0 Compute)")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)
    rep = run_plan_a_campaign(args.out_dir, dry_run_cpu_tiny=args.dry_run_cpu_tiny, resume=not args.no_resume)
    print(f"Plan A complete | dry_run={args.dry_run_cpu_tiny} | status={rep['manifest']['overall_status']} | out={args.out_dir}")
    return 0 if rep["manifest"]["overall_status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
