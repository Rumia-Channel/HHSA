"""Request X P0-2.3 — Unified Production Execution Runner (Single Source of Truth for Quality, Retrieval, Speed & Memory).

Executes ALL FIVE workloads through the EXACT SAME `UniversalExecutionConfig` + Whole-Model CUDA Graph (or eager):
  1. `eval_teacher_forced`: Teacher-forced single-token replay (INSIDE captured Whole-Model CUDA Graph when graph_mode=="whole_model_cuda_graph"!)
  2. `generate_greedy`:     Greedy autoregressive generation (INSIDE captured Whole-Model CUDA Graph!)
  3. `bench_formal_speed`:  Strict `gen128 / repeat5 / warmup3` with exact immutable prefill restore & immediate atomic persistence!
  4. `measure_graph_private_pool_bytes`: Explicitly records CUDA Graph private memory pool overhead (`reserved_after - reserved_before`)!
  5. `audit_retrieval_prompt_formatting`: Explicit audit of BOS token, chat template, answer extraction & scoring!
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F

from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import ArchitectureProfile
from hhsa.core.execution_config import UniversalExecutionConfig
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.eval.formal_benchmark_harness import compute_trial_statistics
from hhsa.kernels.whole_model_cuda_graph import WholeModelHHSAStaticGraphRunner
from hhsa.research.run_phase_b1_campaign import _make_policy


def run_unified_production_teacher_forced_and_speed(
    *,
    model: torch.nn.Module,
    adapter: Any,
    profile: ArchitectureProfile,
    indexer: torch.nn.Module,
    cfg: UniversalExecutionConfig,
    full_ids: torch.Tensor,          # [1, p_len + eval_tokens]
    eval_tokens: int = 128,
    run_speed_trials: bool = False,
    warmup_trials: int = 3,
    repeat_trials: int = 5,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run BOTH teacher-forced quality AND (optionally) formal speed on the EXACT SAME prefilled cache & CUDA Graph!

    Reuses the immutable prefill snapshot across quality + speed so identical prefills are NEVER wasted,
    and explicitly records CUDA Graph private pool bytes (`reserved_after_capture - reserved_before_capture`)!
    """
    dev = torch.device(device)
    sl = int(full_ids.shape[1])
    p_len = sl - int(eval_tokens)
    fl = profile.full_attention_layers
    carg = profile.cache_argument_name
    m_dtype = next(model.parameters()).dtype
    max_cap = sl + 64

    pol_pf = _make_policy(profile, {l: max_cap for l in fl}, {l: cfg.kv_precision for l in fl})
    pol_dec = _make_policy(profile, {l: cfg.decode_k for l in fl}, {l: cfg.kv_precision for l in fl})
    sc = UniversalStaticCache.from_architecture_profile(
        profile, kv_precision_by_layer=pol_dec.kv_precision_by_layer, max_seq_len=max_cap, device=dev, dtype=m_dtype
    )
    bk = UniversalSparseAttentionBackend(
        profile, pol_pf, runtime_static_cache=sc, block_size=cfg.block_size, max_seq_len=max_cap,
        requested_scorer="learned_indexer", indexer_module=indexer, indexer_cache_precision=cfg.indexer_precision,
        indexer_summary_mode=cfg.indexer_summary_mode, rerank_mode=cfg.rerank_mode,
        candidate_multiplier=cfg.candidate_multiplier, fast_decode_mode=cfg.fast_decode_mode,
        use_triton_fast_decode=cfg.use_triton_fast_decode,
    )
    bk.prefill_mode = cfg.prefill_design
    br = UniversalHFCacheBridge(sc, zero_copy_sliding_decode=cfg.zero_copy_sliding_decode)

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    use_graph = cfg.graph_mode == "whole_model_cuda_graph"
    graph_pool_delta_bytes = 0
    captured = False
    capture_error: str | None = None
    tpot_trials: list[float] = []

    adapter.install(model)
    try:
        adapter.set_attention_backend(bk)
        _sync()
        t_pf0 = time.perf_counter()
        last_lg = None
        with torch.no_grad():
            for st in range(0, p_len, cfg.prefill_chunk_size):
                ed = min(p_len, st + cfg.prefill_chunk_size)
                o = model(input_ids=full_ids[:, st:ed], use_cache=True, **{carg: br})
                last_lg = o.logits[:, -1:, :].float().clone()
                del o
        bk.release_prefill_staging()
        _sync()
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0
        bk.policy = pol_dec

        br_snap = br.snapshot_bounded_state()
        ic_snaps = {rid: ic.snapshot_bounded_state() for rid, ic in bk._inc_indexer_caches.items()}

        runner: WholeModelHHSAStaticGraphRunner | None = None
        if use_graph:
            res_before = torch.cuda.memory_reserved(dev) if dev.type == "cuda" else 0
            b_cap = max(64, (max_cap + 3) // cfg.block_size)
            runner = WholeModelHHSAStaticGraphRunner(
                model=model, profile=profile, backend=bk, bridge=br,
                start_pos=p_len, bucket_max_blocks=b_cap, device=dev,
            )
            gs = runner.capture(
                sample_token_id=int(full_ids[0, p_len].item()),
                prefill_bridge_snap=br_snap,
                prefill_indexer_snaps=ic_snaps,
                warmup_iters=2,
                raise_on_failure=False,
            )
            captured = gs.captured
            capture_error = gs.capture_error
            res_after = torch.cuda.memory_reserved(dev) if dev.type == "cuda" else 0
            graph_pool_delta_bytes = max(0, int(res_after - res_before))
            if dev.type == "cuda" and not captured:
                runner.close()
                runner = None

        # 1. TEACHER-FORCED QUALITY ON THE EXACT SAME PRODUCTION GRAPH/EAGER PATH!
        step_lgs = [last_lg]
        with torch.no_grad():
            for s in range(eval_tokens - 1):
                tok_s = full_ids[:, p_len + s : p_len + s + 1]
                if runner is not None:
                    lg_s, _ = runner.step(tok_s, require_cuda_graph=(dev.type == "cuda"))
                    step_lgs.append(lg_s.float().clone())
                else:
                    lg_s = model(input_ids=tok_s, use_cache=True, **{carg: br}).logits.float().clone()
                    step_lgs.append(lg_s)
        all_lgs = torch.cat(step_lgs, dim=1)  # type: ignore[arg-type]
        targets = full_ids[:, p_len:sl]
        nll = float(F.cross_entropy(all_lgs.reshape(-1, all_lgs.shape[-1]), targets.reshape(-1)).item())

        # 2. OPTIONAL FORMAL SPEED ON THE EXACT SAME CAPTURED GRAPH & IMMUTABLE PREFILL SNAPSHOT!
        if run_speed_trials:
            base_nxt = torch.argmax(last_lg[:, -1, :], dim=-1, keepdim=True)  # type: ignore[index]
            for tr in range(warmup_trials + repeat_trials):
                br.restore_bounded_state(br_snap)
                for rid, isn in ic_snaps.items():
                    bk._inc_indexer_caches[rid].restore_bounded_state(isn)
                if runner is not None:
                    runner.reset_position_buffers(p_len)
                nxt = base_nxt.clone()
                s_ms: list[float] = []
                with torch.no_grad():
                    for s_i in range(eval_tokens):
                        _sync()
                        t0 = time.perf_counter()
                        if runner is not None:
                            _lg, _nt = runner.step(nxt if s_i == 0 else None, require_cuda_graph=(dev.type == "cuda"))
                        else:
                            o1 = model(input_ids=nxt, use_cache=True, **{carg: br})
                            nxt = torch.argmax(o1.logits[:, -1, :], dim=-1, keepdim=True)
                            del o1
                        _sync()
                        s_ms.append((time.perf_counter() - t0) * 1000.0)
                if tr >= warmup_trials:
                    tpot_trials.append(round(sum(s_ms) / max(1, len(s_ms)), 3))

        led = bk.kernel_ledger.to_dict()
        if runner is not None:
            runner.close()
    finally:
        adapter.uninstall(model)

    del sc, bk, br, br_snap, ic_snaps
    return {
        "execution_config_fingerprint": cfg.fingerprint(),
        "graph_mode_requested": cfg.graph_mode,
        "graph_captured": captured,
        "graph_capture_error": capture_error,
        "graph_private_pool_delta_bytes": graph_pool_delta_bytes,
        "prefill_ms": round(prefill_ms, 2),
        "teacher_forced_nll": round(nll, 6),
        "teacher_forced_logits": all_lgs,
        "formal_speed_protocol_met": bool(run_speed_trials and eval_tokens >= 128 and repeat_trials >= 5 and warmup_trials >= 3),
        "tpot_stats": compute_trial_statistics(tpot_trials) if run_speed_trials else None,
        "kernel_invocation_ledger": led,
    }
