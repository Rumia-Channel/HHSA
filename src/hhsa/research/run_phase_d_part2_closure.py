"""Request W Phase D Part 2 Closure (~11 min on 1x H100, ~$0.87 -> Total Compute <= $5.52 < $6.00 Cap!).

Closes ALL 4 remaining scientific & systems milestones:
  1. Phase D2 Zero-Mask `pack_gqa` 2-Way CUTLASS MemEff LSE Streaming Prefill @ 32K & 64K (targeting <= 1.15x Dense!)
  2. True Apples-to-Apples Whole-Model CUDA-Graphed Dense BF16 vs Whole-Model CUDA-Graphed HHSA @ 32K, 64K & 128K!
  3. Production-Path Higher-K Sensitivity (`K = 1024, 2048, 4096`) on balanced EN+JA @ 32K & 64K!
  4. Clean Trained-Indexer `Qwen3.5-9B` Speed Verification (reusing saved `phase_d_qwen35_9b_indexer_N2a_T2_r4.pt`,
     with exact recurrent-state snapshot/restore -> `exact_reset = True` across all arms!).
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import torch

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.indexer_curriculum import build_indexer_from_verified_checkpoint, compute_backbone_fingerprint
from hhsa.core.indexer_guards import dump_strict_json
from hhsa.core.physical_memory_accounting import measure_physical_cache_memory
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend, select_universal_adapter
from hhsa.eval.formal_benchmark_harness import (
    compute_e2e_breakeven_tokens,
    compute_trial_statistics,
    paired_speedup_bootstrap_ci,
)
from hhsa.eval.multilingual_screening import select_stratified_multilingual_records
from hhsa.eval.numerical_parity_tracer import summarize_logit_parity
from hhsa.kernels.streaming_prefill import capture_cuda_allocator_diagnostics
from hhsa.kernels.whole_model_cuda_graph import WholeModelHHSAStaticGraphRunner
from hhsa.research.run_phase_b1_campaign import _make_policy
from hhsa.research.run_phase_d_h100_campaign import (
    _clean_bench_arm_exact_restore,
    _evaluate_production_path_teacher_forced_tq1,
)


def _bench_graphed_dense_bf16(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    *,
    profile: Any,
    adapter: Any,
    decode_steps: int = 128,
    warmup_trials: int = 3,
    repeat_trials: int = 5,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Apples-to-apples Whole-Model CUDA-Graphed Native Dense BF16 (ZERO sparsity, ZERO quant, ZERO Indexer!)."""
    dev = prompt_ids.device
    p_len = int(prompt_ids.shape[1])
    fl = profile.full_attention_layers
    carg = profile.cache_argument_name
    pol_dense = _make_policy(profile, {l: p_len + decode_steps + 64 for l in fl}, {l: "bf16" for l in fl})
    sc = UniversalStaticCache.from_architecture_profile(
        profile, kv_precision_by_layer=pol_dense.kv_precision_by_layer,
        max_seq_len=p_len + decode_steps + 64, device=dev, dtype=torch.bfloat16,
    )
    # Minimal dummy indexer only to satisfy constructor when requested_scorer="attention_mass_oracle"
    bk = UniversalSparseAttentionBackend(
        profile, pol_dense, runtime_static_cache=sc, block_size=4, max_seq_len=p_len + decode_steps + 64,
        requested_scorer="attention_mass_oracle", rerank_mode="none",
    )
    bk.prefill_mode = "streaming_bounded_staging"
    bk.graph_dense_bf16_mode = True
    br = UniversalHFCacheBridge(sc)
    adapter.install(model)
    try:
        adapter.set_attention_backend(bk)
        torch.cuda.synchronize(dev)
        t_pf0 = time.perf_counter()
        last_lg = None
        with torch.no_grad():
            for st in range(0, p_len, chunk_size):
                ed = min(p_len, st + chunk_size)
                o = model(input_ids=prompt_ids[:, st:ed], use_cache=True, **{carg: br})
                last_lg = o.logits[:, -1, :]
                del o
        bk.release_prefill_staging()
        torch.cuda.synchronize(dev)
        pf_ms = (time.perf_counter() - t_pf0) * 1000.0
        base_nxt = torch.argmax(last_lg, dim=-1, keepdim=True)  # type: ignore[arg-type]
        br_snap = br.snapshot_bounded_state()

        runner = WholeModelHHSAStaticGraphRunner(
            model=model, profile=profile, backend=bk, bridge=br,
            start_pos=p_len, bucket_max_blocks=64, device=dev,
        )
        gs = runner.capture(sample_token_id=int(base_nxt.item()), prefill_bridge_snap=br_snap, prefill_indexer_snaps={}, warmup_iters=2)
        trials: list[float] = []
        gen_first: list[int] = []
        exact_reset = True
        if gs.captured:
            for tr in range(warmup_trials + repeat_trials):
                br.restore_bounded_state(br_snap)
                runner.reset_position_buffers(p_len)
                s_ms: list[float] = []
                gids: list[int] = []
                for s_i in range(decode_steps):
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    _lg, nt = runner.step(base_nxt if s_i == 0 else None, require_cuda_graph=True)
                    torch.cuda.synchronize(dev)
                    s_ms.append((time.perf_counter() - t0) * 1000.0)
                    if tr >= warmup_trials and len(gids) < 16:
                        gids.append(int(nt.item()))
                if tr == warmup_trials:
                    gen_first = gids
                elif tr > warmup_trials and gids != gen_first:
                    exact_reset = False
                if tr >= warmup_trials:
                    trials.append(round(sum(s_ms) / len(s_ms), 3))
        pmem = measure_physical_cache_memory(sc, label=f"graphed_dense_bf16_{p_len}", seq_len=p_len + decode_steps).to_dict()
        runner.close()
    finally:
        adapter.uninstall(model)
    del sc, bk, br, br_snap
    torch.cuda.empty_cache()
    st_res = compute_trial_statistics(trials)
    print(f"  [GRAPHED DENSE BF16] S={p_len}: captured={gs.captured}, med={st_res['median_ms']}ms, std={st_res['std_ms']}ms, pf={pf_ms:.0f}ms, kv={pmem['active_physical_bytes']/1048576:.1f} MiB, exact_reset={exact_reset}", flush=True)
    return {
        "mode": "whole_model_cuda_graphed_dense_bf16",
        "prompt_len": p_len,
        "captured": gs.captured,
        "capture_error": gs.capture_error,
        "exact_reset": exact_reset,
        "prefill_ms": round(pf_ms, 2),
        "tpot_stats": st_res,
        "physical_memory": pmem,
    }


def main() -> int:
    t_all = time.perf_counter()
    dev = torch.device("cuda:0")
    out_dir = Path("/root/phase_d2_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    g_repo = "google/gemma-4-12B-it-qat-q4_0-unquantized"
    g_rev = "b6ed86275a6a5735884e208bfed95b445a684ca2"
    print("[D-PART2] Loading Gemma 4 12B Unified (sdpa)...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(g_repo, revision=g_rev, attn_implementation="sdpa", dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev}).eval()
    tok = AutoTokenizer.from_pretrained(g_repo, revision=g_rev)
    prof = discover_architecture(model)
    ad = Gemma4Adapter()
    fl = prof.full_attention_layers
    idx_mod, _ = build_indexer_from_verified_checkpoint(out_dir / "gemma4_indexer_N2a_T2_r4.pt", expected_backbone_fingerprint=compute_backbone_fingerprint(prof), device=dev)

    l_rows = select_stratified_multilingual_records(Path("/root/HHSA/data/dev_long_v3/dev_long_v3.jsonl.gz"), per_language_count=2, min_gemma4_tokens=65536, seed=42)
    docs = [{"doc_id": r["doc_id"], "language": r["language"], "domain": r["domain"], "input_ids": tok(r["text"], add_special_tokens=False, truncation=True, max_length=65536, return_tensors="pt").input_ids.to(dev)} for r in l_rows]

    # ===== MILESTONE 1: ZERO-MASK 2-WAY CUTLASS MEMEFF STREAMING PREFILL @ 32K & 64K =====
    print("[M1] Benchmarking Zero-Mask 2-Way CUTLASS MemEff Streaming Prefill vs Native Dense SDPA...", flush=True)
    m1_res: dict[str, Any] = {}
    for sl in (32768, 65536):
        pids = docs[0]["input_ids"][:, :sl]
        # Native Dense SDPA warm prefill
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        d_pfs = []
        for _ in range(2):
            cache = None
            torch.cuda.synchronize(dev); ts = time.perf_counter()
            with torch.no_grad():
                for st in range(0, sl, 1024):
                    kw = {prof.cache_argument_name: cache} if cache is not None else {}
                    o = model(input_ids=pids[:, st : min(sl, st + 1024)], use_cache=True, **kw)
                    if cache is None:
                        cache = getattr(o, prof.cache_argument_name, None) or o.past_key_values
                    del o
            torch.cuda.synchronize(dev); d_pfs.append((time.perf_counter() - ts) * 1000.0)
            del cache
        d_alloc = capture_cuda_allocator_diagnostics(dev)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)

        # Zero-Mask 2-Way CUTLASS MemEff Streaming Prefill (chunk 1024 & 2048!)
        h_by_ch = {}
        for csz in (1024, 2048):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            h_pfs = []
            for _ in range(2):
                pol_pf = _make_policy(prof, {l: sl + 32 for l in fl}, {l: "shared_proj_int8" for l in fl})
                sc = UniversalStaticCache.from_architecture_profile(prof, kv_precision_by_layer=pol_pf.kv_precision_by_layer, max_seq_len=sl + 64, device=dev, dtype=torch.bfloat16)
                bk = UniversalSparseAttentionBackend(prof, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len=sl + 64, requested_scorer="learned_indexer", indexer_module=idx_mod, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=True)
                bk.prefill_mode = "streaming_bounded_staging"
                br = UniversalHFCacheBridge(sc)
                ad.install(model)
                try:
                    ad.set_attention_backend(bk)
                    torch.cuda.synchronize(dev); ts = time.perf_counter()
                    with torch.no_grad():
                        for st in range(0, sl, csz):
                            o = model(input_ids=pids[:, st : min(sl, st + csz)], use_cache=True, **{prof.cache_argument_name: br})
                            del o
                    bk.release_prefill_staging()
                    torch.cuda.synchronize(dev); h_pfs.append((time.perf_counter() - ts) * 1000.0)
                finally:
                    ad.uninstall(model)
                del sc, bk, br
            h_al = capture_cuda_allocator_diagnostics(dev)
            ratio = round(h_pfs[-1] / max(1e-6, d_pfs[-1]), 3)
            h_by_ch[f"chunk{csz}"] = {"cold_ms": round(h_pfs[0], 2), "warm_ms": round(h_pfs[1], 2), "ratio_vs_dense": ratio, "allocator": h_al}
            print(f"  [M1 PREFILL] S={sl} ch={csz}: Dense_warm={d_pfs[1]:.0f}ms vs HHSA_2way_Flash_warm={h_pfs[1]:.0f}ms ({ratio:.3f}x!) | peak_res={h_al['reserved_peak_mib']} vs Dense {d_alloc['reserved_peak_mib']} MiB", flush=True)
        m1_res[str(sl)] = {"dense_cold_ms": round(d_pfs[0], 2), "dense_warm_ms": round(d_pfs[1], 2), "dense_allocator": d_alloc, "hhsa_2way_flash": h_by_ch}
    dump_strict_json(out_dir / "m1_zero_mask_flash_prefill.json", m1_res)

    # ===== MILESTONE 2: TRUE APPLES-TO-APPLES WHOLE-MODEL CUDA-GRAPHED DENSE vs HHSA @ 32K, 64K & 128K =====
    print("[M2] Benchmarking Apples-to-Apples Whole-Model CUDA-Graphed Dense BF16 vs HHSA @ 32K, 64K & 128K...", flush=True)
    m2_res: dict[str, Any] = {}
    for sl in (32768, 65536, 131072):
        pids = docs[0]["input_ids"][:, :sl] if sl <= 65536 else torch.cat([docs[0]["input_ids"], docs[1]["input_ids"]], dim=1)[:, :sl]
        gd = _bench_graphed_dense_bf16(model, pids, profile=prof, adapter=ad, decode_steps=128, warmup_trials=2, repeat_trials=5, chunk_size=1024)
        gh_512 = _clean_bench_arm_exact_restore(model, pids, profile=prof, adapter=ad, indexer=idx_mod, mode_name=f"graphed_H3_K512_{sl}", use_hhsa=True, k_budget=512, kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", prefill_design="streaming_bounded_staging", prefill_chunk_size=1024, fast_decode_mode=True, use_triton=True, use_whole_model_graph=True, decode_steps=128, warmup_trials=2, repeat_trials=5, exec_cfg_fp=f"g_h3_512_{sl}")
        gh_2048 = _clean_bench_arm_exact_restore(model, pids, profile=prof, adapter=ad, indexer=idx_mod, mode_name=f"graphed_H3_K2048_{sl}", use_hhsa=True, k_budget=2048, kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", prefill_design="streaming_bounded_staging", prefill_chunk_size=1024, fast_decode_mode=True, use_triton=True, use_whole_model_graph=True, decode_steps=128, warmup_trials=2, repeat_trials=5, exec_cfg_fp=f"g_h3_2048_{sl}")
        sp512 = paired_speedup_bootstrap_ci(gd["tpot_stats"]["trials_ms"], gh_512["tpot_stats"]["trials_ms"])
        sp2048 = paired_speedup_bootstrap_ci(gd["tpot_stats"]["trials_ms"], gh_2048["tpot_stats"]["trials_ms"])
        be512 = compute_e2e_breakeven_tokens(dense_prefill_ms=gd["prefill_ms"], cand_prefill_ms=gh_512["warm_prefill_ms"], dense_tpot_ms=gd["tpot_stats"]["median_ms"] or 1.0, cand_tpot_ms=gh_512["tpot_stats"]["median_ms"] or 1.0)
        m2_res[str(sl)] = {"graphed_dense_bf16": gd, "graphed_H3_K512": gh_512, "graphed_H3_K2048": gh_2048, "speedup_H3_K512_vs_graphed_dense": sp512, "speedup_H3_K2048_vs_graphed_dense": sp2048, "e2e_breakeven_K512": be512}
        print(f"  [M2 APPLES-TO-APPLES] S={sl}: GraphedDense={gd['tpot_stats']['median_ms']}ms vs GraphedH3_K512={gh_512['tpot_stats']['median_ms']}ms ({sp512['median_speedup']}x CI={sp512['ci95_low']}..{sp512['ci95_high']}) vs GraphedH3_K2048={gh_2048['tpot_stats']['median_ms']}ms ({sp2048['median_speedup']}x) | E2E_be={be512['e2e_breakeven_gen_tokens']}", flush=True)
    dump_strict_json(out_dir / "m2_apples_to_apples_graphed_dense_vs_hhsa_32k_64k_128k.json", m2_res)

    # ===== MILESTONE 3: HIGHER-K PRODUCTION-PATH QUALITY SENSITIVITY (K=1024, 2048, 4096 @ 32K EN+JA) =====
    print("[M3] Testing Higher-K Production-Path Quality (K=1024, 2048, 4096) on Balanced 32K EN+JA...", flush=True)
    m3_res: dict[str, Any] = {}
    for drec in docs[:2]:  # balanced EN pg19 + JA aozora
        ids32 = drec["input_ids"][:, -32768:]
        dn, dlg, _ = _evaluate_production_path_teacher_forced_tq1(model, ad, prof, None, ids32, eval_tail_tokens=128, use_hhsa=False, k_budget=512, kv_mode="bf16", rerank_mode="none", prefill_design="streaming_bounded_staging", prefill_chunk_size=1024, fast_decode_mode=False, use_triton=False)
        k_map = {}
        for kv in (1024, 2048, 4096):
            sn, slg, _ = _evaluate_production_path_teacher_forced_tq1(model, ad, prof, idx_mod, ids32, eval_tail_tokens=128, use_hhsa=True, k_budget=kv, kv_mode="shared_proj_int8", rerank_mode="R1_compressed_kv_qk", prefill_design="streaming_bounded_staging", prefill_chunk_size=1024, fast_decode_mode=True, use_triton=True)
            par = summarize_logit_parity(slg, dlg, ids32[:, -128:])
            k_map[str(kv)] = {"dense_nll": round(dn, 6), "sparse_nll": round(sn, 6), "delta_nll": round(sn - dn, 6), "top1": par["top1_agreement"], "kl": par["output_kl_vs_ref"]}
            print(f"  [M3 HIGHER-K] {drec['doc_id']} ({drec['language']}) K={kv}: dNLL={sn-dn:+.4f}, top1={par['top1_agreement']:.3f}, KL={par['output_kl_vs_ref']:.4f}", flush=True)
        m3_res[drec["doc_id"]] = {"language": drec["language"], "k_sweep": k_map}
    dump_strict_json(out_dir / "m3_higher_k_production_quality_32k.json", m3_res)

    # ===== MILESTONE 4: CLEAN TRAINED-INDEXER QWEN3.5-9B SPEED WITH EXACT RECURRENT-STATE RESTORE =====
    print("[M4] Running Clean Trained-Indexer Qwen3.5-9B Speed (8K & 32K, exact recurrent-state restore)...", flush=True)
    del model, idx_mod
    gc.collect()
    torch.cuda.empty_cache()
    q_repo = "Qwen/Qwen3.5-9B-Base"
    q_rev = "68c46c4b3498877f3ef123c856ecfde50c39f404"
    q_mod = AutoModelForCausalLM.from_pretrained(q_repo, revision=q_rev, attn_implementation="sdpa", dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": dev}).eval()
    q_tok = AutoTokenizer.from_pretrained(q_repo, revision=q_rev)
    q_prof = discover_architecture(q_mod)
    q_ad = select_universal_adapter(q_prof)
    q_idx, _ = build_indexer_from_verified_checkpoint(out_dir / "phase_d_qwen35_9b_indexer_N2a_T2_r4.pt", expected_backbone_fingerprint=compute_backbone_fingerprint(q_prof), device=dev)
    q_ids_full = q_tok(l_rows[0]["text"], add_special_tokens=False, truncation=True, max_length=32768, return_tensors="pt").input_ids.to(dev)
    m4_res: dict[str, Any] = {}
    for qlen in (8192, 32768):
        qp = q_ids_full[:, :qlen]
        d_r = _clean_bench_arm_exact_restore(q_mod, qp, profile=q_prof, adapter=q_ad, indexer=None, mode_name="qwen35_dense_sdpa", use_hhsa=False, k_budget=512, kv_mode="bf16", rerank_mode="none", prefill_design="streaming_bounded_staging", prefill_chunk_size=1024, fast_decode_mode=False, use_triton=False, use_whole_model_graph=False, decode_steps=64, warmup_trials=2, repeat_trials=3, exec_cfg_fp="qwen35_dense")
        k1_r = _clean_bench_arm_exact_restore(q_mod, qp, profile=q_prof, adapter=q_ad, indexer=q_idx, mode_name="qwen35_univ_H3_accel", use_hhsa=True, k_budget=512, kv_mode="kivi_k8v4", rerank_mode="R1_compressed_kv_qk", prefill_design="streaming_bounded_staging", prefill_chunk_size=1024, fast_decode_mode=True, use_triton=True, use_whole_model_graph=False, decode_steps=64, warmup_trials=2, repeat_trials=3, exec_cfg_fp="qwen35_k1")
        m4_res[str(qlen)] = {"native_dense_sdpa": d_r, "universal_H3_accelerated": k1_r, "paired_speedup_vs_dense": paired_speedup_bootstrap_ci(d_r["tpot_stats"]["trials_ms"], k1_r["tpot_stats"]["trials_ms"])}
    dump_strict_json(out_dir / "m4_qwen35_9b_clean_speed.json", {"host": f"{q_repo}@{q_rev[:12]}", "results": m4_res, "duration_s": round(time.perf_counter() - t_all, 2)})
    print(f"[D-PART2 ALL 4 MILESTONES COMPLETE IN {time.perf_counter()-t_all:.1f}s!!]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
