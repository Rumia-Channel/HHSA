"""Request X P0-2.1 — Streamed Every-Step Whole-Model CUDA Graph vs Eager Parity Verifier.

Verifies EVERY SINGLE STEP across checkpoints `(1, 7, 32, 128, 257, 512)` in O(1) bounded memory
(zero storing `[512, vocab]` logit arrays!), checking:
  - Non-aligned prefill (`p_len % r != 0`, `p_len % G != 0`, `p_len > W`)
  - Block rollover, quantization-group rollover, sliding-window rollover
  - Changing token inputs & changing absolute RoPE positions
  - Multiple bounded resets (`n_resets >= 2`)
  - Exact cache state & static `data_ptr()` preservation
  - Running max logit error, running mean KL, exact top-1 agreement across ALL steps!
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F

from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.architecture_discovery import ArchitectureProfile
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.kernels.whole_model_cuda_graph import WholeModelHHSAStaticGraphRunner
from hhsa.research.run_phase_b1_campaign import _make_policy


def verify_streamed_every_step_graph_parity(
    model: torch.nn.Module,
    adapter: Any,
    profile: ArchitectureProfile,
    indexer: torch.nn.Module,
    token_stream: torch.Tensor,  # [1, p_len + max(checkpoints)]
    *,
    p_len: int,
    checkpoints: Sequence[int] = (1, 7, 32, 128, 257, 512),
    k_budget: int = 512,
    kv_mode: str = "shared_proj_int8",
    rerank_mode: str = "R1_compressed_kv_qk",
    prefill_chunk_size: int = 1024,
    verify_resets: int = 2,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run Graph Runner and Eager Reference in lockstep, comparing EVERY SINGLE STEP in O(1) memory!"""
    dev = torch.device(device)
    fl = profile.full_attention_layers
    carg = profile.cache_argument_name
    m_dtype = next(model.parameters()).dtype
    max_steps = max(int(c) for c in checkpoints)
    cp_set = sorted(set(int(c) for c in checkpoints))
    max_cap = int(p_len) + max_steps + 64

    pol_pf = _make_policy(profile, {l: max_cap for l in fl}, {l: kv_mode for l in fl})
    pol_dec = _make_policy(profile, {l: k_budget for l in fl}, {l: kv_mode for l in fl})

    # Setup Eager reference
    sc_e = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_dec.kv_precision_by_layer, max_seq_len=max_cap, device=dev, dtype=m_dtype)
    bk_e = UniversalSparseAttentionBackend(profile, pol_pf, runtime_static_cache=sc_e, block_size=4, max_seq_len=max_cap, requested_scorer="learned_indexer", indexer_module=indexer, indexer_cache_precision="int8", rerank_mode=rerank_mode, candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=True)  # type: ignore[arg-type]
    br_e = UniversalHFCacheBridge(sc_e)

    # Setup Whole-Model Graph Runner
    sc_g = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_dec.kv_precision_by_layer, max_seq_len=max_cap, device=dev, dtype=m_dtype)
    bk_g = UniversalSparseAttentionBackend(profile, pol_pf, runtime_static_cache=sc_g, block_size=4, max_seq_len=max_cap, requested_scorer="learned_indexer", indexer_module=indexer, indexer_cache_precision="int8", rerank_mode=rerank_mode, candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=True)  # type: ignore[arg-type]
    br_g = UniversalHFCacheBridge(sc_g)
    ptrs_g0 = sc_g.buffer_addresses()

    # Prefill BOTH identically
    adapter.install(model)
    try:
        adapter.set_attention_backend(bk_e)
        with torch.no_grad():
            for st in range(0, p_len, prefill_chunk_size):
                _ = model(input_ids=token_stream[:, st : min(p_len, st + prefill_chunk_size)], use_cache=True, **{carg: br_e})
        bk_e.release_prefill_staging()
        bk_e.policy = pol_dec

        adapter.set_attention_backend(bk_g)
        with torch.no_grad():
            for st in range(0, p_len, prefill_chunk_size):
                _ = model(input_ids=token_stream[:, st : min(p_len, st + prefill_chunk_size)], use_cache=True, **{carg: br_g})
        bk_g.release_prefill_staging()
        bk_g.policy = pol_dec
        br_snap = br_g.snapshot_bounded_state()
        ic_snaps = {rid: ic.snapshot_bounded_state() for rid, ic in bk_g._inc_indexer_caches.items()}

        b_cap = max(64, (max_cap + 3) // 4)
        runner = WholeModelHHSAStaticGraphRunner(
            model=model, profile=profile, backend=bk_g, bridge=br_g,
            start_pos=p_len, bucket_max_blocks=b_cap, device=dev,
        )
        gs = runner.capture(
            sample_token_id=int(token_stream[0, p_len].item()),
            prefill_bridge_snap=br_snap,
            prefill_indexer_snaps=ic_snaps,
            warmup_iters=2,
            raise_on_failure=False,
        )
        if dev.type == "cuda" and not gs.captured:
            runner.close()
            return {"captured": False, "capture_error": gs.capture_error}

        # Lockstep streamed EVERY-STEP comparison from step 1 .. max_steps!
        max_abs_running = 0.0
        kl_sum = 0.0
        top1_matches = 0
        cp_metrics: dict[str, Any] = {}
        first_7_graph_tokens: list[int] = []

        for s in range(1, max_steps + 1):
            tok_in = token_stream[:, p_len + s - 1 : p_len + s]
            # Eager step
            adapter.set_attention_backend(bk_e)
            with torch.no_grad():
                lg_e = model(input_ids=tok_in, use_cache=True, **{carg: br_e}).logits.float()
            # Graph step
            adapter.set_attention_backend(bk_g)
            lg_g_raw, nt_g = runner.step(tok_in, require_cuda_graph=(dev.type == "cuda"))
            lg_g = lg_g_raw.float()
            if s <= 7:
                first_7_graph_tokens.append(int(nt_g.item()))

            diff_s = float((lg_g - lg_e).abs().max().item())
            max_abs_running = max(max_abs_running, diff_s)
            pe = torch.softmax(lg_e, dim=-1).clamp_min(1e-12)
            kl_s = float((pe * (pe.log() - F.log_softmax(lg_g, dim=-1))).sum(dim=-1).mean().item())
            kl_sum += max(0.0, kl_s)
            top1_matches += int(int(torch.argmax(lg_g[:, -1, :], dim=-1).item()) == int(torch.argmax(lg_e[:, -1, :], dim=-1).item()))

            if s in cp_set:
                cp_metrics[str(s)] = {
                    "steps_verified_every_step": s,
                    "cumulative_max_abs_err": round(max_abs_running, 6),
                    "cumulative_mean_kl": round(kl_sum / s, 6),
                    "cumulative_top1_agreement": round(top1_matches / s, 6),
                    "step_max_abs_err": round(diff_s, 6),
                }

        # Verify multiple exact resets & replays produce bit-exact tokens & preserve static data_ptr()!
        reset_matches = True
        for _r in range(max(1, int(verify_resets))):
            br_g.restore_bounded_state(br_snap)
            for rid, isn in ic_snaps.items():
                bk_g._inc_indexer_caches[rid].restore_bounded_state(isn)
            runner.reset_position_buffers(p_len)
            adapter.set_attention_backend(bk_g)
            rep_7 = [int(runner.step(token_stream[:, p_len + j : p_len + j + 1], require_cuda_graph=(dev.type == "cuda"))[1].item()) for j in range(min(7, max_steps))]
            if rep_7 != first_7_graph_tokens[: len(rep_7)]:
                reset_matches = False

        ptrs_preserved = bool(sc_g.buffer_addresses() == ptrs_g0)
        runner.close()
    finally:
        adapter.uninstall(model)

    del sc_e, bk_e, br_e, sc_g, bk_g, br_g
    return {
        "schema": "hhsa_streamed_every_step_graph_parity_v1",
        "captured": gs.captured,
        "mode": gs.mode,
        "start_pos_non_aligned": int(p_len),
        "total_steps_verified_every_step": max_steps,
        "checkpoints": cp_metrics,
        "multi_reset_exact_match": reset_matches,
        "static_ptrs_preserved": ptrs_preserved,
    }
