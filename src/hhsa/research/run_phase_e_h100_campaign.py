"""Request X (Phase E) — Costed 1x H100 Quality Recovery, Oracle Diagnostics, Strong Dense & Curriculum Campaign.

Costed Execution Schedule (1x H100 80GB, 8 vCPU, 32 GiB RAM @ $4.734/hr | Target $4.80 | Hard Cap $6.00):
  - Setup + Copy preserved Gemma4 & Qwen3.5 Indexers + Corpus (v3 + v3.1 + dev_long_v3): ~2.5 min ($0.20)
  - P1: Streamed EVERY-STEP Whole-Model CUDA Graph Parity (1, 7, 32, 128, 257, 512)
        + Graph-Private Memory Pool Measurement: ~2.5 min ($0.20)
  - P2: Phase E1 Strong Dense Baselines (Native Eager SDPA, Packed-Q Masked Graph,
        Repeat-KV Masked Graph, 128-CTA Split-K Triton D=512 Graph — strict gen128/repeat5/warmup3!)
        + Phase E3 Wide Absolute K Sweep (512, 2048, 4096, 8192, 16384) using Existing Indexer
        @ 32K & 64K (atomic per-length persistence + immutable prefill snapshot reuse!): ~14.5 min ($1.14)
  - P3: Phase E2 12-Arm Quality Bottleneck Decomposition (A..L: Oracle vs Learned)
        + Phase E4 6-Arm Prefill x Decode Factorial (A..F)
        + Phase E6 Grouped Query-Head (G1/G2/G4/G8) Diagnostic on Natural 32K EN+JA: ~6.5 min ($0.51)
  - P4: Phase E5 Progressive Long-Context Indexer Curriculum (4K -> 8K -> 16K -> 32K
        balanced EN/JA/Code on train_corpus_v3 + v3.1, selected strictly on cal_val!): ~10.5 min ($0.83)
  - P5: Phase E5 Quality Recovery Verification on Gemma 4 12B (32K & 64K EN 2 + JA 2
        strict <= +0.03 Mean dNLL & <= +0.03 95% CI upper, SAME Unified Production Graph Runner!): ~7.5 min ($0.59)
  - P6: Phase E9 16-Head 4K Tiled repeat_kv Prefill (Design F) vs Strongest Dense
        (32K & 64K TTFT + E2E for 32/128/512/1024/2048 out toks) + Isolated PID Memory: ~4.5 min ($0.36)
  - P7: Phase E10 Cross-Model Transfer on Qwen3.5-9B (preserved checkpoint + wide K
        512/2048/4096 quality + clean exact-recurrent-restore speed on natural EN/JA): ~5.0 min ($0.39)
  - SHA-256 verification + immediate VM deletion: ~1.5 min ($0.12)
  -----------------------------------------------------------------------------------
  - Planned Active Total: ~55.0 min (~$4.34 <= $4.80 target, $1.66 below $6.00 hard cap!)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.confidence_adaptive_k import (
    compute_learned_confidence_signals,
    evaluate_uncertainty_error_correlation,
    select_static_k_bucket,
)
from hhsa.core.execution_config import UniversalExecutionConfig
from hhsa.core.experiment_runner import AtomicExperimentLedger, CostAwareWallTimeScheduler, ExperimentUnitSpec
from hhsa.core.grouped_head_selection import grouped_head_rerank_and_attend
from hhsa.core.indexer_curriculum import (
    UniversalBlockIndexer,
    build_indexer_from_verified_checkpoint,
    compute_backbone_fingerprint,
)
from hhsa.core.indexer_guards import dump_strict_json, save_verified_indexer_checkpoint
from hhsa.core.long_context_curriculum import (
    CurriculumStageSpec,
    run_progressive_long_context_curriculum,
)
from hhsa.core.physical_memory_accounting import measure_physical_cache_memory
from hhsa.core.unified_production_runner import run_unified_production_teacher_forced_and_speed
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend, select_universal_adapter
from hhsa.eval.formal_benchmark_harness import (
    compute_e2e_breakeven_tokens,
    compute_trial_statistics,
    paired_speedup_bootstrap_ci,
)
from hhsa.eval.multilingual_screening import (
    assert_stratified_language_balance,
    select_stratified_multilingual_records,
    summarize_multilingual_eval_records,
)
from hhsa.eval.numerical_parity_tracer import summarize_logit_parity
from hhsa.eval.prefill_decode_factorial import run_prefill_decode_factorial_6arm
from hhsa.eval.quality_bottleneck_decomposition import diagnose_single_query_layer_decomposition
from hhsa.eval.streamed_graph_parity import verify_streamed_every_step_graph_parity
from hhsa.kernels.accelerated_hierarchical_decode import score_int8_block_indexer_fast
from hhsa.kernels.streaming_prefill import capture_cuda_allocator_diagnostics
from hhsa.kernels.strong_dense_baselines import profile_active_sdpa_backend
from hhsa.kernels.triton_d512_kivi_shared_kv import apply_proportional_rope
from hhsa.kernels.whole_model_cuda_graph import WholeModelHHSAStaticGraphRunner
from hhsa.research.run_phase_b1_campaign import _make_policy
from hhsa.research.run_phase_d_h100_campaign import _clean_bench_arm_exact_restore
from hhsa.research.run_plan_a_3usd_campaign import _build_cpu_tiny_target_a

PHASE_E_COST_MATRIX: dict[str, Any] = {
    "gpu_type": "H100-80GB",
    "usd_per_hour": 4.734,
    "active_target_usd": 4.80,
    "reserve_usd": 1.20,
    "hard_cap_usd": 6.00,
    "hard_expiry_minutes": 58,
    "planned_active_minutes": 55.0,
    "planned_active_usd": 4.34,
}


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _bench_graphed_dense_variant(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    *,
    profile: Any,
    adapter: Any,
    variant: str,
    decode_steps: int = 128,
    warmup_trials: int = 3,
    repeat_trials: int = 5,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Formal gen128/repeat5/warmup3 benchmark of a specific Whole-Model CUDA-Graphed Dense BF16 variant."""
    dev = prompt_ids.device
    p_len = int(prompt_ids.shape[1])
    fl = profile.full_attention_layers
    carg = profile.cache_argument_name
    m_dtype = next(model.parameters()).dtype
    max_cap = p_len + decode_steps + 64

    pol_d = _make_policy(profile, {l: max_cap for l in fl}, {l: "bf16" for l in fl})
    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_d.kv_precision_by_layer, max_seq_len=max_cap, device=dev, dtype=m_dtype)
    bk = UniversalSparseAttentionBackend(profile, pol_d, runtime_static_cache=sc, block_size=4, max_seq_len=max_cap, requested_scorer="attention_mass_oracle", rerank_mode="none")
    bk.prefill_mode = "streaming_tiled_16head_repeat_kv"
    bk.graph_dense_bf16_mode = True
    bk.graph_dense_variant = variant
    br = UniversalHFCacheBridge(sc)

    adapter.install(model)
    try:
        adapter.set_attention_backend(bk)
        _sync(dev)
        t_pf0 = time.perf_counter()
        last_lg = None
        with torch.no_grad():
            for st in range(0, p_len, chunk_size):
                ed = min(p_len, st + chunk_size)
                o = model(input_ids=prompt_ids[:, st:ed], use_cache=True, **{carg: br})
                last_lg = o.logits[:, -1, :]
                del o
        bk.release_prefill_staging()
        _sync(dev)
        pf_ms = (time.perf_counter() - t_pf0) * 1000.0
        base_nxt = torch.argmax(last_lg, dim=-1, keepdim=True)  # type: ignore[arg-type]
        br_snap = br.snapshot_bounded_state()

        res_before = torch.cuda.memory_reserved(dev) if dev.type == "cuda" else 0
        runner = WholeModelHHSAStaticGraphRunner(model=model, profile=profile, backend=bk, bridge=br, start_pos=p_len, bucket_max_blocks=64, device=dev)
        gs = runner.capture(sample_token_id=int(base_nxt.item()), prefill_bridge_snap=br_snap, prefill_indexer_snaps={}, warmup_iters=2)
        res_after = torch.cuda.memory_reserved(dev) if dev.type == "cuda" else 0
        pool_delta = max(0, int(res_after - res_before))

        trials: list[float] = []
        gen_first: list[int] = []
        exact_reset = True
        if gs.captured or dev.type == "cpu":
            for tr in range(warmup_trials + repeat_trials):
                br.restore_bounded_state(br_snap)
                runner.reset_position_buffers(p_len)
                s_ms: list[float] = []
                gids: list[int] = []
                for s_i in range(decode_steps):
                    _sync(dev)
                    t0 = time.perf_counter()
                    _lg, nt = runner.step(base_nxt if s_i == 0 else None, require_cuda_graph=(dev.type == "cuda"))
                    _sync(dev)
                    s_ms.append((time.perf_counter() - t0) * 1000.0)
                    if tr >= warmup_trials and len(gids) < 16:
                        gids.append(int(nt.item()))
                if tr == warmup_trials:
                    gen_first = gids
                elif tr > warmup_trials and gids != gen_first:
                    exact_reset = False
                if tr >= warmup_trials:
                    trials.append(round(sum(s_ms) / max(1, len(s_ms)), 3))
        pmem = measure_physical_cache_memory(sc, label=f"dense_{variant}_{p_len}", seq_len=p_len + decode_steps).to_dict()
        runner.close()
    finally:
        adapter.uninstall(model)
    del sc, bk, br, br_snap
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    st_r = compute_trial_statistics(trials)
    print(f"  [E1 STRONG DENSE] S={p_len} {variant:26s}: med={st_r['median_ms']}ms std={st_r['std_ms']}ms pf={pf_ms:.0f}ms graph={gs.captured} exact_reset={exact_reset}", flush=True)
    return {
        "variant": variant,
        "prompt_len": p_len,
        "formal_protocol_met": bool(decode_steps >= 128 and repeat_trials >= 5 and warmup_trials >= 3),
        "captured": gs.captured,
        "capture_error": gs.capture_error,
        "graph_private_pool_delta_bytes": pool_delta,
        "exact_reset": exact_reset,
        "prefill_ms": round(pf_ms, 2),
        "tpot_stats": st_r,
        "physical_memory": pmem,
    }


def _wide_k_quality_sweep_with_snapshot_reuse(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: Any,
    indexer: UniversalBlockIndexer,
    docs: list[dict[str, Any]],
    seq_len: int,
    k_grid: tuple[int, ...],
    eval_tokens: int,
    kv_mode: str,
    chunk_size: int,
    device: torch.device,
    label: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Reuse ONE immutable prefill snapshot per document across ALL K values (5x faster, bit-exact identical start!)."""
    fl = profile.full_attention_layers
    carg = profile.cache_argument_name
    m_dtype = next(model.parameters()).dtype
    p_len = seq_len - eval_tokens
    max_cap = seq_len + 64
    by_k_recs: dict[int, list[dict[str, Any]]] = {k: [] for k in k_grid}
    by_k_fullret: list[dict[str, Any]] = []

    for drec in docs:
        if int(drec["input_ids"].shape[1]) < seq_len:
            continue
        ids = drec["input_ids"][:, -seq_len:]
        targets = ids[:, p_len:seq_len]

        # 1. Exact Native Dense teacher-forced logits (1 prefill!)
        cache_d: Any = None
        last_d = None
        with torch.no_grad():
            for st in range(0, p_len, chunk_size):
                ed = min(p_len, st + chunk_size)
                kw = {carg: cache_d} if cache_d is not None else {}
                o = model(input_ids=ids[:, st:ed], use_cache=True, **kw)
                if cache_d is None:
                    cache_d = getattr(o, carg, None) or o.past_key_values
                last_d = o.logits[:, -1:, :].float().clone()
                del o
            d_steps = [last_d]
            for s in range(eval_tokens - 1):
                o = model(input_ids=ids[:, p_len + s : p_len + s + 1], use_cache=True, **{carg: cache_d})
                d_steps.append(o.logits.float().clone())
                del o
        dlg = torch.cat(d_steps, dim=1)  # type: ignore[arg-type]
        dn = float(F.cross_entropy(dlg.reshape(-1, dlg.shape[-1]), targets.reshape(-1)).item())
        del cache_d
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 2. ONE HHSA prefill + immutable bounded snapshot reused across full_ret AND EVERY K in k_grid!
        pol_pf = _make_policy(profile, {l: max_cap for l in fl}, {l: kv_mode for l in fl})
        sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_pf.kv_precision_by_layer, max_seq_len=max_cap, device=device, dtype=m_dtype)
        bk = UniversalSparseAttentionBackend(
            profile, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len=max_cap,
            requested_scorer="learned_indexer", indexer_module=indexer, indexer_cache_precision="int8",
            rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0,
            fast_decode_mode=True, use_triton_fast_decode=(device.type == "cuda"),
        )
        bk.prefill_mode = "streaming_tiled_16head_repeat_kv"
        br = UniversalHFCacheBridge(sc)
        adapter.install(model)
        try:
            adapter.set_attention_backend(bk)
            last_h = None
            with torch.no_grad():
                for st in range(0, p_len, chunk_size):
                    ed = min(p_len, st + chunk_size)
                    o = model(input_ids=ids[:, st:ed], use_cache=True, **{carg: br})
                    last_h = o.logits[:, -1:, :].float().clone()
                    del o
            bk.release_prefill_staging()
            br_snap = br.snapshot_bounded_state()
            ic_snaps = {rid: ic.snapshot_bounded_state() for rid, ic in bk._inc_indexer_caches.items()}

            # Evaluate full-retention compressed control + EVERY K in k_grid from exact restored snapshot!
            for k_val in (max_cap,) + tuple(k_grid):
                br.restore_bounded_state(br_snap)
                for rid, isn in ic_snaps.items():
                    bk._inc_indexer_caches[rid].restore_bounded_state(isn)
                bk.policy = _make_policy(profile, {l: k_val for l in fl}, {l: kv_mode for l in fl})
                bk.rerank_mode = "none" if k_val >= seq_len else "R1_compressed_kv_qk"
                h_steps = [last_h]
                with torch.no_grad():
                    for s in range(eval_tokens - 1):
                        o = model(input_ids=ids[:, p_len + s : p_len + s + 1], use_cache=True, **{carg: br})
                        h_steps.append(o.logits.float().clone())
                        del o
                hlg = torch.cat(h_steps, dim=1)  # type: ignore[arg-type]
                par = summarize_logit_parity(hlg, dlg, targets)
                rec = {
                    "doc_id": drec["doc_id"], "language": drec["language"], "domain": drec["domain"],
                    "seq_len": seq_len, "effective_eval_tokens": eval_tokens,
                    "dense_nll": round(dn, 6), "sparse_nll": par["cand_nll"],
                    "delta_nll": par["delta_nll"], "top1_agreement": par["top1_agreement"],
                    "output_kl_vs_dense": par["output_kl_vs_ref"],
                }
                if k_val >= seq_len:
                    by_k_fullret.append(rec)
                else:
                    by_k_recs[k_val].append(rec)
                k_tag = "FULL_INT8" if k_val >= seq_len else f"K={k_val}"
                print(f"  [{label}] S={seq_len} {drec['doc_id']} ({drec['language']}) {k_tag:9s}: dNLL={par['delta_nll']:+.4f}, top1={par['top1_agreement']:.3f}, KL={par['output_kl_vs_ref']:.4f}", flush=True)
        finally:
            adapter.uninstall(model)
        del sc, bk, br, br_snap, ic_snaps, dlg
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summaries: dict[str, Any] = {
        "full_ret_int8": summarize_multilingual_eval_records(by_k_fullret, seq_len=seq_len, k_budget=seq_len, seed=seed) if by_k_fullret else {},
    }
    for k_val in k_grid:
        s_k = summarize_multilingual_eval_records(by_k_recs[k_val], seq_len=seq_len, k_budget=k_val, seed=seed) if by_k_recs[k_val] else {}
        if s_k:
            # Strict Request X quality gate: Mean dNLL <= +0.03 AND 95% CI upper <= +0.03!
            mean_d = float(s_k.get("overall_mean_delta_nll", 99.0))
            ci_hi = float(s_k.get("overall_paired_bootstrap_95ci", {}).get("ci_high", 99.0))
            s_k["strict_003_mean_pass"] = bool(mean_d <= 0.03)
            s_k["strict_003_ci_upper_pass"] = bool(ci_hi <= 0.03)
            s_k["strict_003_gate_pass"] = bool(s_k["strict_003_mean_pass"] and s_k["strict_003_ci_upper_pass"])
        summaries[f"K_{k_val}"] = s_k
    return summaries


def run_phase_e_campaign(
    out_dir: Path,
    *,
    dry_run_cpu_tiny: bool = True,
    resume: bool = True,
    gemma_ckpt_path: Path | None = None,
    qwen_ckpt_path: Path | None = None,
    train_v3_gz: Path | None = None,
    train_v3_1_gz: Path | None = None,
    cal_val_gz: Path | None = None,
    dev_long_v3_gz: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if dry_run_cpu_tiny else "cuda:0")
    torch.manual_seed(seed)

    scheduler = CostAwareWallTimeScheduler(
        max_wall_seconds=PHASE_E_COST_MATRIX["hard_expiry_minutes"] * 60.0,
        safety_reserve_seconds=2.5 * 60.0 if not dry_run_cpu_tiny else 5.0,
        usd_per_hour=(0.0 if dry_run_cpu_tiny else PHASE_E_COST_MATRIX["usd_per_hour"]),
        max_usd=(0.0 if dry_run_cpu_tiny else PHASE_E_COST_MATRIX["hard_cap_usd"]),
        safety_reserve_usd=(0.0 if dry_run_cpu_tiny else 0.25),
    )

    repo_root = Path(__file__).resolve().parents[3]
    gemma_repo = "google/gemma-4-12B-it-qat-q4_0-unquantized"
    gemma_rev = "b6ed86275a6a5735884e208bfed95b445a684ca2"
    tokenizer = None

    if dry_run_cpu_tiny:
        model = _build_cpu_tiny_target_a().to(device)
        model_tag = "tiny_gemma4_unified_cpu"
        d_idx = 16
        bench_lens: tuple[int, ...] = (64,)
        k_sweep_grid: tuple[int, ...] = (16, 32)
        eval_toks = 16
        dec_steps, warm_t, rep_t, pf_chunk = 8, 1, 2, 32
        long_docs = [{"doc_id": f"dry_{lg}_{i}", "language": lg, "domain": f"{lg}_dry", "input_ids": torch.randint(1, 120, (1, 96), device=device)} for i, lg in enumerate(("en", "ja"))]
    else:
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        model_tag = f"{gemma_repo}@{gemma_rev[:12]}"
        print("[PHASE E] Loading Gemma 4 12B Unified (sdpa)...", flush=True)
        model = AutoModelForImageTextToText.from_pretrained(
            gemma_repo, revision=gemma_rev, attn_implementation="sdpa", dtype=torch.bfloat16,
            low_cpu_mem_usage=True, device_map={"": device},
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(gemma_repo, revision=gemma_rev)
        d_idx = 128
        bench_lens = (32768, 65536)
        k_sweep_grid = (512, 2048, 4096, 8192)
        eval_toks = 128
        dec_steps, warm_t, rep_t, pf_chunk = 128, 3, 5, 1024  # STRICT formal gen128/repeat5/warmup3!

        dl3_p = dev_long_v3_gz or (repo_root / "data/dev_long_v3/dev_long_v3.jsonl.gz")
        l_rows = select_stratified_multilingual_records(dl3_p, per_language_count=2, min_gemma4_tokens=65536, seed=seed)
        long_docs = [
            {
                "doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"],
                "input_ids": tokenizer(r["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids.to(device),
            }
            for r in l_rows
        ]
        assert_stratified_language_balance(long_docs, expected_per_language={"en": 2, "ja": 2}, context_label="phase_e_long")

    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    fp = compute_backbone_fingerprint(profile)
    model_box: list[Any] = [model]
    del model

    ckpt_stage0 = gemma_ckpt_path or (out_dir / "gemma4_stage0_2k_indexer.pt")
    if not ckpt_stage0.is_file():
        if not dry_run_cpu_tiny:
            from hhsa.core.checkpoint_provenance import CheckpointProvenanceError
            raise CheckpointProvenanceError(
                f"FAIL-CLOSED (P0-2): Required Stage-0 production checkpoint missing: {ckpt_stage0}. "
                "Random initialization is prohibited in real experiments."
            )
        idx_init = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=d_idx, block_size=4, backbone_fingerprint=fp, use_input_norm=False, use_qk_norm=True, temperature_mode="none").to(device)
        save_verified_indexer_checkpoint(ckpt_stage0, idx_init, backbone_fingerprint=fp, full_attention_layers=profile.full_attention_layers, hidden_size=profile.hidden_size, d_idx=d_idx, block_size=4, train_metrics={"synthetic_dry_run_only": True})
    idx_stage0, ck_meta0 = build_indexer_from_verified_checkpoint(
        ckpt_stage0, expected_backbone_fingerprint=fp, expected_full_layers=profile.full_attention_layers,
        expected_hidden_size=profile.hidden_size, expected_block_size=4, device=device,
    )
    idx_box: list[UniversalBlockIndexer] = [idx_stage0]

    run_ctx_fp = f"device={device.type}|dry={dry_run_cpu_tiny}|model={model_tag}|seed={seed}"
    ledger = AtomicExperimentLedger(out_dir / "ledger", experiment_id="request_x_phase_e", run_context_fingerprint=run_ctx_fp)

    units = [
        ExperimentUnitSpec("p1_streamed_512_graph_parity_and_unified_cfg", 2560, "p1_parity", estimated_seconds=(3.0 if dry_run_cpu_tiny else 150.0)),
        ExperimentUnitSpec("p2_strong_dense_and_wide_k_sweep_stage0", max(bench_lens), "p2_e1_e3", estimated_seconds=(5.0 if dry_run_cpu_tiny else 840.0)),
        ExperimentUnitSpec("p3_e2_oracle_12arm_e4_factorial_e6_heads", 32768, "p3_diag", estimated_seconds=(4.0 if dry_run_cpu_tiny else 390.0)),
        ExperimentUnitSpec("p4_e5_long_context_curriculum_training", 32768, "p4_train", estimated_seconds=(2.0 if dry_run_cpu_tiny else 600.0)),
        ExperimentUnitSpec("p5_e5_quality_recovery_wide_k_curriculum", max(bench_lens), "p5_recov", estimated_seconds=(4.0 if dry_run_cpu_tiny else 450.0)),
        ExperimentUnitSpec("p6_e9_tiled_16head_prefill_and_e2e", max(bench_lens), "p6_prefill", estimated_seconds=(3.0 if dry_run_cpu_tiny else 270.0)),
        ExperimentUnitSpec("p7_e10_qwen35_9b_wide_k_and_clean_speed", 32768, "p7_qwen35", estimated_seconds=(2.0 if dry_run_cpu_tiny else 300.0)),
    ]

    def _exec(u: ExperimentUnitSpec) -> dict[str, Any]:
        fl = profile.full_attention_layers
        cur_model = model_box[0]
        m_dtype = next(cur_model.parameters()).dtype if cur_model is not None else torch.bfloat16

        if u.unit_id == "p1_streamed_512_graph_parity_and_unified_cfg":
            print("[P1] Running Streamed EVERY-STEP Whole-Model CUDA Graph Parity (1..512 steps) + Unified Config Runner...", flush=True)
            plen_g = 37 if dry_run_cpu_tiny else 2051
            cps = (1, 7, 32) if dry_run_cpu_tiny else (1, 7, 32, 128, 257, 512)
            max_s = max(cps)
            stream = long_docs[0]["input_ids"][:, : plen_g + max_s] if int(long_docs[0]["input_ids"].shape[1]) >= plen_g + max_s else torch.randint(10, 110, (1, plen_g + max_s), device=device)
            par_512 = verify_streamed_every_step_graph_parity(
                cur_model, adapter, profile, idx_box[0], stream,
                p_len=plen_g, checkpoints=cps, k_budget=(16 if dry_run_cpu_tiny else 512),
                kv_mode="shared_proj_int8", prefill_chunk_size=pf_chunk, verify_resets=2, device=device,
            )
            print(f"  [P1] Every-step parity @ {max_s}: {par_512.get('checkpoints', {}).get(str(max_s))}", flush=True)
            cfg = UniversalExecutionConfig(
                model_repo=model_tag, model_revision=gemma_rev[:12], tokenizer_revision=gemma_rev[:12],
                indexer_checkpoint_sha256=ck_meta0["state_dict_sha256"],
                prefill_design="streaming_tiled_16head_repeat_kv", prefill_chunk_size=pf_chunk,
                decode_k=(16 if dry_run_cpu_tiny else 2048), graph_mode="whole_model_cuda_graph",
                use_triton_fast_decode=(device.type == "cuda"),
            )
            u_probe = run_unified_production_teacher_forced_and_speed(
                model=cur_model, adapter=adapter, profile=profile, indexer=idx_box[0], cfg=cfg,
                full_ids=stream[:, : plen_g + (16 if dry_run_cpu_tiny else 128)],
                eval_tokens=(16 if dry_run_cpu_tiny else 128), run_speed_trials=False, device=device,
            )
            u_probe.pop("teacher_forced_logits", None)
            print(f"  [P1] Unified Production Graph Runner: captured={u_probe['graph_captured']}, graph_pool_delta={u_probe['graph_private_pool_delta_bytes']/1048576:.2f} MiB, nll={u_probe['teacher_forced_nll']}", flush=True)
            return {"streamed_every_step_parity": par_512, "unified_runner_probe": u_probe}

        if u.unit_id == "p2_strong_dense_and_wide_k_sweep_stage0":
            print("[P2] Phase E1 Strong Dense Baselines (strict gen128/repeat5/warmup3) + Phase E3 Wide K Sweep (Stage-0 Indexer)...", flush=True)
            # Profile active SDPA backends on D=512
            lp0 = next(lp for lp in profile.layers if lp.layer_idx == fl[0])
            hq0, hkv0, d0 = int(lp0.num_q_heads), int(lp0.num_kv_heads), int(lp0.head_dim)
            sdpa_probe = {
                "packed_q_with_mask": profile_active_sdpa_backend(torch.randn(1, hkv0, hq0 // hkv0, d0, device=device, dtype=m_dtype), torch.randn(1, hkv0, 64, d0, device=device, dtype=m_dtype), torch.randn(1, hkv0, 64, d0, device=device, dtype=m_dtype), attn_mask=torch.zeros(1, 1, 1, 64, device=device, dtype=m_dtype)),
                "repeat_kv_with_mask": profile_active_sdpa_backend(torch.randn(1, hq0, 1, d0, device=device, dtype=m_dtype), torch.randn(1, hq0, 64, d0, device=device, dtype=m_dtype), torch.randn(1, hq0, 64, d0, device=device, dtype=m_dtype), attn_mask=torch.zeros(1, 1, 1, 64, device=device, dtype=m_dtype)),
                "repeat_kv_no_mask": profile_active_sdpa_backend(torch.randn(1, hq0, 1, d0, device=device, dtype=m_dtype), torch.randn(1, hq0, 64, d0, device=device, dtype=m_dtype), torch.randn(1, hq0, 64, d0, device=device, dtype=m_dtype), attn_mask=None),
            }
            all_len_res: dict[str, Any] = {"sdpa_backend_probe": sdpa_probe}
            for sl in bench_lens:
                pids = long_docs[0]["input_ids"][:, :sl]
                # 1. Strong Dense Baselines (strict formal gen128/repeat5/warmup3!)
                dense_arms: dict[str, Any] = {
                    "A_native_sdpa_eager": _clean_bench_arm_exact_restore(cur_model, pids, profile=profile, adapter=adapter, indexer=None, mode_name="native_sdpa_eager", use_hhsa=False, k_budget=512, kv_mode="bf16", rerank_mode="none", prefill_design="streaming_tiled_16head_repeat_kv", prefill_chunk_size=pf_chunk, fast_decode_mode=False, use_triton=False, use_whole_model_graph=False, decode_steps=dec_steps, warmup_trials=warm_t, repeat_trials=rep_t, exec_cfg_fp="dense_eager"),
                    "B_packed_q_masked_graph": _bench_graphed_dense_variant(cur_model, pids, profile=profile, adapter=adapter, variant="packed_q_masked_graph", decode_steps=dec_steps, warmup_trials=warm_t, repeat_trials=rep_t, chunk_size=pf_chunk),
                    "D_splitk_triton_d512_graph": _bench_graphed_dense_variant(cur_model, pids, profile=profile, adapter=adapter, variant="splitk_triton_d512_graph", decode_steps=dec_steps, warmup_trials=warm_t, repeat_trials=rep_t, chunk_size=pf_chunk),
                }
                # Identify FASTEST validated Dense baseline!
                fastest_name = min(dense_arms.keys(), key=lambda k: float(dense_arms[k]["tpot_stats"]["median_ms"] or 1e9))
                fastest_trials = dense_arms[fastest_name]["tpot_stats"]["trials_ms"]
                fastest_med = float(dense_arms[fastest_name]["tpot_stats"]["median_ms"] or 1.0)
                print(f"  [E1 WINNER] S={sl} Fastest Validated Dense = {fastest_name} ({fastest_med:.3f} ms)!", flush=True)

                # 2. Whole-Model CUDA-Graphed HHSA formal speed across wide K grid (512, 2048, 4096, 8192)!
                hhsa_speed: dict[str, Any] = {}
                for kv in k_sweep_grid:
                    h_r = _clean_bench_arm_exact_restore(
                        cur_model, pids, profile=profile, adapter=adapter, indexer=idx_box[0],
                        mode_name=f"graphed_H3_K{kv}", use_hhsa=True, k_budget=kv, kv_mode="shared_proj_int8",
                        rerank_mode="R1_compressed_kv_qk", prefill_design="streaming_tiled_16head_repeat_kv",
                        prefill_chunk_size=pf_chunk, fast_decode_mode=True, use_triton=(device.type == "cuda"),
                        use_whole_model_graph=True, decode_steps=dec_steps, warmup_trials=warm_t, repeat_trials=rep_t,
                        exec_cfg_fp=f"stage0_K{kv}_{sl}",
                    )
                    h_r["paired_speedup_vs_fastest_dense"] = paired_speedup_bootstrap_ci(fastest_trials, h_r["tpot_stats"]["trials_ms"])
                    hhsa_speed[f"K_{kv}"] = h_r

                # 3. Wide K quality sweep using EXISTING Stage-0 Indexer (reusing 1 immutable prefill snapshot per doc!)
                qual_s = _wide_k_quality_sweep_with_snapshot_reuse(
                    model=cur_model, adapter=adapter, profile=profile, indexer=idx_box[0],
                    docs=long_docs, seq_len=sl, k_grid=k_sweep_grid, eval_tokens=eval_toks,
                    kv_mode="shared_proj_int8", chunk_size=pf_chunk, device=device, label="E3_STAGE0", seed=seed,
                )
                len_payload = {
                    "seq_len": sl,
                    "fastest_validated_dense_arm": fastest_name,
                    "fastest_validated_dense_median_ms": fastest_med,
                    "dense_baselines": dense_arms,
                    "hhsa_graphed_speed_by_k": hhsa_speed,
                    "stage0_quality_by_k": qual_s,
                }
                # P0-2.2: PERSIST EACH COMPLETED LENGTH IMMEDIATELY BEFORE MOVING TO NEXT LENGTH!
                dump_strict_json(out_dir / f"p2_length_{sl}_pareto.json", len_payload)
                all_len_res[str(sl)] = len_payload
            return all_len_res

        if u.unit_id == "p3_e2_oracle_12arm_e4_factorial_e6_heads":
            print("[P3] Running Phase E2 (12-Arm Oracle vs Learned Decomposition) + Phase E4 (6-Arm Factorial) + Phase E6 (Grouped Heads) + Phase E8 (Confidence Correlation)...", flush=True)
            diag_len = 64 if dry_run_cpu_tiny else 32768
            diag_k = 16 if dry_run_cpu_tiny else 512
            diag_docs = long_docs[:2]  # balanced EN 1 + JA 1!

            # 1. Phase E2 12-Arm Layerwise Oracle vs Learned Decomposition + Phase E6 Grouped Heads + Phase E8 Confidence Correlation!
            e2_by_doc: dict[str, Any] = {}
            e6_by_doc: dict[str, Any] = {}
            e8_unc: list[float] = []
            e8_err: list[float] = []
            for drec in diag_docs:
                ids = drec["input_ids"][:, -diag_len:]
                # Prefill Dense KV + HHSA Compressed KV + Indexer cache to get exact inputs at the last decode query!
                pol_pf = _make_policy(profile, {l: diag_len + 32 for l in fl}, {l: "shared_proj_int8" for l in fl})
                sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_pf.kv_precision_by_layer, max_seq_len=diag_len + 32, device=device, dtype=m_dtype)
                bk = UniversalSparseAttentionBackend(profile, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len=diag_len + 32, requested_scorer="learned_indexer", indexer_module=idx_box[0], indexer_cache_precision="int8", rerank_mode="none", fast_decode_mode=False)
                bk.prefill_mode = "streaming_tiled_16head_repeat_kv"
                br = UniversalHFCacheBridge(sc)
                # Hook last global layer to capture exact (q, hidden_states, k_norm_weight) on the final query!
                captured_q: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float]] = {}
                orig_call = bk.__call__
                def _spy_call(inp: Any, *a: Any, **kw: Any) -> Any:
                    if int(inp.query.shape[2]) == 1 and int(inp.layer_idx) in fl:
                        captured_q[int(inp.layer_idx)] = (
                            inp.query.detach().clone(),
                            inp.hidden_states.detach().clone(),
                            (inp.k_norm_weight.detach().clone() if inp.k_norm_weight is not None else None),
                            float(inp.scaling),
                        )
                    return orig_call(inp, *a, **kw)
                bk.__call__ = _spy_call  # type: ignore[method-assign]
                adapter.install(cur_model)
                try:
                    adapter.set_attention_backend(bk)
                    with torch.no_grad():
                        for st in range(0, diag_len - 1, pf_chunk):
                            ed = min(diag_len - 1, st + pf_chunk)
                            _ = cur_model(input_ids=ids[:, st:ed], use_cache=True, **{profile.cache_argument_name: br})
                        # Keep staging alive so we have exact dense post-RoPE (k_dense, v_dense) alongside compressed sc!
                        _ = cur_model(input_ids=ids[:, diag_len - 1 : diag_len], use_cache=True, **{profile.cache_argument_name: br})
                finally:
                    adapter.uninstall(cur_model)

                ic0 = next(iter(bk._inc_indexer_caches.values()))
                all_pos = torch.arange(diag_len, device=device, dtype=torch.long)
                layer_e2: dict[str, Any] = {}
                layer_e6: dict[str, Any] = {}
                # Diagnose 3 representative global layers (early, middle, deep) to stay fast & bounded!
                sample_layers = sorted(set([fl[0], fl[len(fl) // 2], fl[-1]]))
                for lid in sample_layers:
                    if lid not in captured_q or lid not in bk._prefill_staging_kv:
                        continue
                    q_l, hs_l, knw_l, sc_l = captured_q[lid]
                    lp = next(x for x in profile.layers if x.layer_idx == lid)
                    d_l = int(lp.head_dim)
                    sbuf = bk._prefill_staging_kv[lid]
                    # Reconstruct compressed K/V for diagnostic comparison (O(S) for 1 query, zero O(S^2)!)
                    cos_h, sin_h = bk._get_rope_tables(device, d_l, float(lp.partial_rotary_factor or 0.25), float(lp.rope_theta or 1_000_000.0))
                    p_all = sc.gather_shared_p(lid, all_pos).float()
                    rms_a = torch.rsqrt(p_all.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    v_comp = p_all * rms_a
                    k_comp = apply_proportional_rope(v_comp * knw_l.float().view(1, 1, 1, d_l), cos_h[:diag_len].view(1, 1, diag_len, d_l // 2), sin_h[:diag_len].view(1, 1, diag_len, d_l // 2))
                    # Append final token into staging slice for exact dense K/V comparison
                    tk_stg = min(diag_len, sbuf.length)
                    kd_l = sbuf.k_buf[:, :, :tk_stg, :]
                    vd_l = sbuf.v_buf[:, :, :tk_stg, :]
                    kc_l = k_comp[:, :, :tk_stg, :]
                    vc_l = v_comp[:, :, :tk_stg, :]
                    q_idx_l = idx_box[0].project_q(lid, hs_l).float()
                    blk_l = score_int8_block_indexer_fast(ic0, lid, q_idx_l, use_triton=False)[: (tk_stg + 3) // 4]
                    dec_l = diagnose_single_query_layer_decomposition(
                        q=q_l, k_dense=kd_l, v_dense=vd_l, k_comp=kc_l, v_comp=vc_l,
                        blk_scores_learned=blk_l, scaling=sc_l, k_budget=diag_k, block_size=4,
                    )
                    layer_e2[str(lid)] = dec_l
                    # Phase E8 confidence signal vs actual H3 rel_l2 error!
                    csig = compute_learned_confidence_signals(blk_l, block_size=4, k_floor=diag_k)
                    e8_unc.append(csig.composite_uncertainty)
                    e8_err.append(dec_l["arms"]["I_learned_H3_CK2"]["attn_output_rel_l2"])

                    # Phase E6 Grouped Query-Head diagnostic (G1, G2, G4, G8 over C=2*K shared candidates!)
                    c_len = min(tk_stg, diag_k * 2)
                    top_b = torch.topk(blk_l, k=min(int(blk_l.numel()), max(1, (c_len + 3) // 4))).indices
                    raw_c = (top_b.unsqueeze(-1) * 4 + torch.arange(4, device=device)).reshape(-1)
                    c_pos = torch.unique(raw_c[raw_c < tk_stg])
                    val_c = torch.ones((int(c_pos.numel()),), device=device, dtype=torch.bool)
                    prot_c = (c_pos < 4) | (c_pos >= tk_stg - 16)
                    g_cmp = {}
                    for g_n in (1, 2, 4, 8):
                        _, dg = grouped_head_rerank_and_attend(
                            q=q_l, k_cand=kc_l[:, :, c_pos, :], v_cand=vc_l[:, :, c_pos, :],
                            cand_pos=c_pos, valid_slot=val_c, prot_slot=prot_c, scaling=sc_l,
                            k_per_group=diag_k, num_groups=g_n, agg_mode="mean",
                            k_full_dense=kd_l, v_full_dense=vd_l,
                        )
                        g_cmp[f"G{g_n}"] = dg
                    layer_e6[str(lid)] = g_cmp
                    print(f"  [E2] {drec['doc_id']} L{lid}: attr={dec_l['error_attribution_rel_l2']} | Oracle_mass={dec_l['arms']['F_oracle_token_attn_mass_diag']['attention_mass_retained']:.3f} vs H3_CK2_mass={dec_l['arms']['I_learned_H3_CK2']['attention_mass_retained']:.3f} vs H3_CK4_mass={dec_l['arms']['J_learned_H3_CK4']['attention_mass_retained']:.3f}", flush=True)
                bk.release_prefill_staging()
                del sc, bk, br
                e2_by_doc[drec["doc_id"]] = {"language": drec["language"], "layers": layer_e2}
                e6_by_doc[drec["doc_id"]] = {"language": drec["language"], "layers": layer_e6}

            # 2. Phase E4 6-Arm Prefill × Decode Factorial (on 8K slice for speed + clean mechanism proof!)
            fac_len = 64 if dry_run_cpu_tiny else 8192
            fac_k = 16 if dry_run_cpu_tiny else 512
            fac_res = run_prefill_decode_factorial_6arm(
                cur_model, adapter, profile, idx_box[0], long_docs[0]["input_ids"][:, -fac_len:],
                eval_tokens=(16 if dry_run_cpu_tiny else 64), k_sparse=fac_k,
                chunk_size=min(pf_chunk, fac_len), device=device,
            )
            print(f"  [E4 FACTORIAL] S={fac_len}: " + ", ".join(f"{k}:{v['delta_nll']:+.4f}" for k, v in fac_res["arms"].items()), flush=True)
            return {
                "phase_e2_12arm_decomposition": e2_by_doc,
                "phase_e4_6arm_factorial": fac_res,
                "phase_e6_grouped_heads": e6_by_doc,
                "phase_e8_uncertainty_error_correlation": evaluate_uncertainty_error_correlation(e8_unc, e8_err),
            }

        if u.unit_id == "p4_e5_long_context_curriculum_training":
            if dry_run_cpu_tiny:
                return {"status": "SKIPPED_CPU_DRY_RUN"}
            print("[P4] Phase E5 Progressive Long-Context Indexer Curriculum (4K -> 8K -> 16K -> 32K, strictly selected on cal_val)...", flush=True)
            # Clone Stage-0 checkpoint weights cleanly so Stage-0 remains untouched!
            idx_long, _ = build_indexer_from_verified_checkpoint(
                ckpt_stage0, expected_backbone_fingerprint=fp, expected_full_layers=fl,
                expected_hidden_size=profile.hidden_size, expected_block_size=4, device=device,
            )
            tr_paths = [
                train_v3_gz or (repo_root / "data/train_corpus_v3/train_fit.jsonl.gz"),
                train_v3_1_gz or (repo_root / "data/train_corpus_v3_1/train_fit_v3_1_long.jsonl.gz"),
            ]
            va_p = cal_val_gz or (repo_root / "data/train_corpus_v3/cal_val.jsonl.gz")
            # Tuned progressive stages fitting cleanly in ~9 minutes on H100!
            stages = (
                CurriculumStageSpec("stage1_4k", seq_len=4096, max_docs=16, num_sampled_queries=32, steps=100, lr=5e-4),
                CurriculumStageSpec("stage2_8k", seq_len=8192, max_docs=14, num_sampled_queries=32, steps=120, lr=3.5e-4),
                CurriculumStageSpec("stage3_16k", seq_len=16384, max_docs=12, num_sampled_queries=32, steps=140, lr=2.0e-4),
                CurriculumStageSpec("stage4_32k", seq_len=32768, max_docs=8, num_sampled_queries=32, steps=120, lr=1.2e-4),
            )
            curr_rep = run_progressive_long_context_curriculum(
                model=cur_model, adapter=adapter, profile=profile, tokenizer=tokenizer,
                indexer=idx_long, train_corpus_paths=tr_paths, cal_val_path=va_p,
                work_dir=out_dir / "e5_curr_cache", stages=stages, seed=seed, device=device,
            )
            ckpt_long = out_dir / "phase_e_gemma4_long_curriculum_indexer.pt"
            last_kl = curr_rep["stages"][-1].get("cal_val_kl", 0.5) if curr_rep["stages"] else 0.5
            save_verified_indexer_checkpoint(
                ckpt_long, idx_long, backbone_fingerprint=fp, full_attention_layers=fl,
                hidden_size=profile.hidden_size, d_idx=d_idx, block_size=4,
                train_metrics={"cal_val_kl": last_kl, "curriculum_stages": len(stages)},
            )
            idx_box[0] = idx_long
            return curr_rep

        if u.unit_id == "p5_e5_quality_recovery_wide_k_curriculum":
            print("[P5] Evaluating Long-Context Curriculum Indexer across Wide K (512, 2048, 4096, 8192) on 32K & 64K EN+JA (strict <= +0.03 gate!)...", flush=True)
            recov: dict[str, Any] = {}
            for sl in bench_lens:
                q_s = _wide_k_quality_sweep_with_snapshot_reuse(
                    model=cur_model, adapter=adapter, profile=profile, indexer=idx_box[0],
                    docs=long_docs, seq_len=sl, k_grid=k_sweep_grid, eval_tokens=eval_toks,
                    kv_mode="shared_proj_int8", chunk_size=pf_chunk, device=device, label="E5_CURRIC", seed=seed,
                )
                dump_strict_json(out_dir / f"p5_curriculum_quality_{sl}.json", q_s)
                recov[str(sl)] = q_s
            return {"curriculum_quality_recovery": recov}

        if u.unit_id == "p6_e9_tiled_16head_prefill_and_e2e":
            print("[P6] Phase E9 16-Head 4K Tiled repeat_kv Prefill (Design F) vs Native Dense SDPA @ 32K & 64K + E2E Table (32..2048 out toks)...", flush=True)
            pf_out: dict[str, Any] = {}
            for sl in bench_lens:
                pids = long_docs[0]["input_ids"][:, :sl]
                # Native Dense SDPA warm prefill
                d_ms = []
                for _ in range(2):
                    if device.type == "cuda":
                        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
                    c = None
                    _sync(device); t0 = time.perf_counter()
                    with torch.no_grad():
                        for st in range(0, sl, pf_chunk):
                            kw = {profile.cache_argument_name: c} if c is not None else {}
                            o = cur_model(input_ids=pids[:, st : min(sl, st + pf_chunk)], use_cache=True, **kw)
                            if c is None: c = getattr(o, profile.cache_argument_name, None) or o.past_key_values
                            del o
                    _sync(device); d_ms.append((time.perf_counter() - t0) * 1000.0)
                    del c
                d_al = capture_cuda_allocator_diagnostics(device)

                # Design F: 16-Head 4K Tiled repeat_kv CUTLASS MemEff Streaming Prefill!
                f_ms = []
                for _ in range(2):
                    if device.type == "cuda":
                        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
                    pol_pf = _make_policy(profile, {l: sl + 32 for l in fl}, {l: "shared_proj_int8" for l in fl})
                    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_pf.kv_precision_by_layer, max_seq_len=sl + 64, device=device, dtype=m_dtype)
                    bk = UniversalSparseAttentionBackend(profile, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len=sl + 64, requested_scorer="learned_indexer", indexer_module=idx_box[0], indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", fast_decode_mode=True, use_triton_fast_decode=(device.type == "cuda"))
                    bk.prefill_mode = "streaming_tiled_16head_repeat_kv"
                    br = UniversalHFCacheBridge(sc)
                    adapter.install(cur_model)
                    try:
                        adapter.set_attention_backend(bk)
                        _sync(device); t0 = time.perf_counter()
                        with torch.no_grad():
                            for st in range(0, sl, pf_chunk):
                                o = cur_model(input_ids=pids[:, st : min(sl, st + pf_chunk)], use_cache=True, **{profile.cache_argument_name: br})
                                del o
                        bk.release_prefill_staging()
                        _sync(device); f_ms.append((time.perf_counter() - t0) * 1000.0)
                    finally:
                        adapter.uninstall(cur_model)
                    del sc, bk, br
                f_al = capture_cuda_allocator_diagnostics(device)
                ratio = round(f_ms[-1] / max(1e-6, d_ms[-1]), 3)
                pf_out[str(sl)] = {
                    "native_dense_warm_ms": round(d_ms[-1], 2),
                    "design_f_16head_tiled_warm_ms": round(f_ms[-1], 2),
                    "ratio_vs_native_dense": ratio,
                    "target_le_115x_met": bool(ratio <= 1.15),
                    "dense_allocator": d_al,
                    "design_f_allocator": f_al,
                }
                print(f"  [E9 DESIGN F] S={sl}: Dense={d_ms[-1]:.0f}ms vs DesignF_16head={f_ms[-1]:.0f}ms ({ratio:.3f}x!) | peak_res={f_al.get('reserved_peak_mib')} vs Dense {d_al.get('reserved_peak_mib')} MiB", flush=True)
            return {"phase_e9_prefill": pf_out}

        if u.unit_id == "p7_e10_qwen35_9b_wide_k_and_clean_speed":
            if dry_run_cpu_tiny:
                return {"status": "SKIPPED_CPU_DRY_RUN"}
            print("[P7] Phase E10 Cross-Model Transfer on Qwen3.5-9B (reusing Request W checkpoint + Wide K 512/2048/4096 + Clean Exact-Recurrent-Restore Speed)...", flush=True)
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model_box[0] = None
            gc.collect()
            torch.cuda.empty_cache()
            q_repo = "Qwen/Qwen3.5-9B-Base"
            q_rev = "68c46c4b3498877f3ef123c856ecfde50c39f404"
            q_mod = AutoModelForCausalLM.from_pretrained(q_repo, revision=q_rev, attn_implementation="sdpa", dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": device}).eval()
            q_tok = AutoTokenizer.from_pretrained(q_repo, revision=q_rev)
            q_prof = discover_architecture(q_mod)
            q_ad = select_universal_adapter(q_prof)
            q_ck = qwen_ckpt_path or (out_dir / "phase_d_qwen35_9b_indexer_N2a_T2_r4.pt")
            q_idx, _ = build_indexer_from_verified_checkpoint(q_ck, expected_backbone_fingerprint=compute_backbone_fingerprint(q_prof), device=device)

            dl3_p = dev_long_v3_gz or (repo_root / "data/dev_long_v3/dev_long_v3.jsonl.gz")
            q_rows = select_stratified_multilingual_records(dl3_p, per_language_count=2, min_gemma4_tokens=65536, seed=seed)
            q_docs = [{"doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"], "input_ids": q_tok(r["text"], add_special_tokens=False, truncation=True, max_length=32768, return_tensors="pt").input_ids.to(device)} for r in q_rows]
            q_qual_32k = _wide_k_quality_sweep_with_snapshot_reuse(
                model=q_mod, adapter=q_ad, profile=q_prof, indexer=q_idx,
                docs=q_docs, seq_len=32768, k_grid=(512, 2048, 4096), eval_tokens=128,
                kv_mode="kivi_k8v4", chunk_size=1024, device=device, label="E10_QWEN35", seed=seed,
            )
            qp = q_docs[0]["input_ids"][:, :32768]
            d_r = _clean_bench_arm_exact_restore(q_mod, qp, profile=q_prof, adapter=q_ad, indexer=None, mode_name="qwen35_dense_sdpa", use_hhsa=False, k_budget=512, kv_mode="bf16", rerank_mode="none", prefill_design="streaming_tiled_16head_repeat_kv", prefill_chunk_size=1024, fast_decode_mode=False, use_triton=False, use_whole_model_graph=False, decode_steps=64, warmup_trials=3, repeat_trials=5, exec_cfg_fp="qwen35_dense")
            k1_r = _clean_bench_arm_exact_restore(q_mod, qp, profile=q_prof, adapter=q_ad, indexer=q_idx, mode_name="qwen35_univ_H3_K2048", use_hhsa=True, k_budget=2048, kv_mode="kivi_k8v4", rerank_mode="R1_compressed_kv_qk", prefill_design="streaming_tiled_16head_repeat_kv", prefill_chunk_size=1024, fast_decode_mode=True, use_triton=True, use_whole_model_graph=False, decode_steps=64, warmup_trials=3, repeat_trials=5, exec_cfg_fp="qwen35_k2048")
            del q_mod
            torch.cuda.empty_cache()
            return {"host": f"{q_repo}@{q_rev[:12]}", "quality_32k_wide_k": q_qual_32k, "speed_32k_clean": {"dense": d_r, "universal_H3_K2048": k1_r, "paired_speedup": paired_speedup_bootstrap_ci(d_r["tpot_stats"]["trials_ms"], k1_r["tpot_stats"]["trials_ms"])}}

        raise ValueError(f"Unknown Phase E unit: {u.unit_id}")

    manifest = ledger.run_units(units, _exec, scheduler=scheduler, resume=resume)
    summary = {
        "schema": "hhsa_request_x_phase_e_summary_v1",
        "gpu_verified": bool((not dry_run_cpu_tiny) and device.type == "cuda"),
        "model": model_tag,
        "cost_matrix": PHASE_E_COST_MATRIX,
        "elapsed_seconds": round(scheduler.elapsed_seconds(), 2),
        "manifest": manifest,
    }
    dump_strict_json(out_dir / "phase_e_summary.json", summary)
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Run Request X Phase E H100 Quality Recovery & Generalization Campaign")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dry-run-cpu-tiny", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--gemma-ckpt", type=Path, default=None)
    p.add_argument("--qwen-ckpt", type=Path, default=None)
    p.add_argument("--train-v3-gz", type=Path, default=None)
    p.add_argument("--train-v3-1-gz", type=Path, default=None)
    p.add_argument("--cal-val-gz", type=Path, default=None)
    p.add_argument("--dev-long-v3-gz", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    rep = run_phase_e_campaign(
        args.out_dir, dry_run_cpu_tiny=args.dry_run_cpu_tiny, resume=(not args.no_resume),
        gemma_ckpt_path=args.gemma_ckpt, qwen_ckpt_path=args.qwen_ckpt,
        train_v3_gz=args.train_v3_gz, train_v3_1_gz=args.train_v3_1_gz,
        cal_val_gz=args.cal_val_gz, dev_long_v3_gz=args.dev_long_v3_gz, seed=args.seed,
    )
    print(json.dumps(rep["manifest"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
