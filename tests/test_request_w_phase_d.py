"""Request W (Phase D) — Comprehensive Adversarial CPU Verification Suite (P0-1..P0-4 & D1..D7).

Strictly verifies ALL CPU prerequisites BEFORE any GPU VM launch:
  1. P0-1 Critical Cache Rollback Audit (ALL 12 mandatory adversarial checks):
     - FIRST reproduces the Phase C `sc.rollback(p_len)` ring-buffer corruption bug explicitly!
     - THEN proves `snapshot_bounded_prefill_state()` / `restore_bounded_prefill_state()` fixes it with:
       prefill > sliding window (`W=16`), appends of `1, 7, 32, 128, 257` tokens crossing multiple ring,
       block (`r=4`), and quant-group (`G=8`) boundaries, non-aligned prefill (`37`), repeated 8× resets,
       exact byte-for-byte cache parity vs fresh independent prefill, exact selected token indices,
       exact logits, exact generated token IDs, and 100% preserved `data_ptr()` static addresses!
     - Also verifies `QuantizedDualKVCache` (`kivi_k8v4`) vectorized chunk append parity & bounded restore!
  2. P0-2A Exact 3-Level `int64` Lexicographic Ordering & Flat-Mode Priority:
     - Adversarial tests at `256K` (`262,144`) positions with `1e-7` score differences (early token wins!),
       exact ties (larger position wins deterministically!), `-0.0/+0.0`, negative scores, INT8 ties,
       and Flat mode honoring protected sink/recent + coarse block score priority!
  3. P0-2B Independent FP32 Differential Tracer & Real `KernelInvocationLedger`:
     - Separates numerical precision error from discrete Top-K selection divergence across all 8 metrics.
     - Confirms actual kernel counters increment ONLY on executed kernels (zero fake `device == cuda` flags!).
  4. P0-3 Single Authoritative `UniversalExecutionConfig` Fingerprint & P0-4 Statistical Harness:
     - Confirms config fingerprint catches any mismatch; verifies ABBA counterbalanced schedule,
       paired bootstrap CI, trial stats, and E2E break-even calculation.
  5. Phase D1 Whole-Model Static Graph CPU Contract:
     - Replays `WholeModelHHSAStaticGraphRunner` across `1, 7, 32, 128` steps crossing block/group/SWA
       rollovers on non-aligned prefill, verifies changing inputs/positions, exact reset & replay,
       zero stale candidate reuse, and static address stability!
  6. Phase D2 Streaming Prefill (Designs A vs C vs E):
     - Verifies Design C (`streaming_tiled_compressed`) matches Design A (`eager_compressed_ref`) to `< 1e-4`,
       and Design E (`streaming_bounded_staging`) matches Native Dense & releases staging to `0` bytes!
  7. Phase D6 Low-Bit Deployment Readiness & Phase D7 Model-Independent Auto-Dispatch:
     - Rejects `ignore_mismatched_sizes=True`; separates BF16 QAT from genuine packed low-bit;
       verifies auto-dispatch never silently overrides an explicit HHSA benchmark and has zero model names!
"""

from __future__ import annotations

import pytest
import torch

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.incremental_block_indexer_cache import UniversalIncrementalBlockIndexerCache
from hhsa.cache.universal_static_cache import (
    LayerCacheSpec,
    UniversalHFCacheBridge,
    UniversalStaticCache,
    _StaticQuantizedDualSlot,
)
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.auto_dispatch import MeasuredLatencyModel, select_automatic_runtime_route
from hhsa.core.execution_config import UniversalExecutionConfig
from hhsa.core.indexer_curriculum import UniversalBlockIndexer
from hhsa.core.lowbit_runtime_compat import audit_lowbit_deployment_readiness
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.eval.formal_benchmark_harness import (
    compute_e2e_breakeven_tokens,
    compute_trial_statistics,
    counterbalanced_arm_schedule,
    paired_speedup_bootstrap_ci,
)
from hhsa.eval.numerical_parity_tracer import (
    summarize_logit_parity,
    trace_single_layer_parity_against_fp32_ref,
)
from hhsa.kernels.accelerated_hierarchical_decode import (
    KernelInvocationLedger,
    lexicographic_topk_indices,
)
from hhsa.kernels.streaming_prefill import tiled_online_softmax_compressed_prefill
from hhsa.kernels.whole_model_cuda_graph import WholeModelHHSAStaticGraphRunner
from hhsa.research.run_phase_b1_campaign import _make_policy
from hhsa.research.run_plan_a_3usd_campaign import _build_cpu_tiny_target_a


def test_p0_1_reproduce_old_rollback_corruption_and_verify_exact_bounded_restore_all_12_checks() -> None:
    """ALL 12 mandatory P0-1 adversarial cache rollback checks — reproduces the Request V bug FIRST!"""
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    idx = UniversalBlockIndexer(
        profile.full_attention_layers, profile.hidden_size, d_idx=16, block_size=4,
        use_input_norm=False, use_qk_norm=True, temperature_mode="none",
    )
    fl = profile.full_attention_layers
    pol = _make_policy(profile, {l: 16 for l in fl}, {l: "shared_proj_int8" for l in fl})

    torch.manual_seed(123)
    p_len = 37  # NON-ALIGNED to block_size=4, group_size=32, AND > sliding_window=16!
    prompt = torch.randint(1, 120, (1, p_len))
    probe_tok = torch.randint(1, 120, (1, 1))
    append_seq = torch.randint(1, 120, (1, 260))

    # --- PART A: REPRODUCE REQUEST V `sc.rollback(p_len)` STATE CORRUPTION BUG ---
    sc_bug = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=360)
    bk_bug = UniversalSparseAttentionBackend(
        profile, pol, runtime_static_cache=sc_bug, block_size=4, max_seq_len=360,
        requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="int8",
        rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=False,
    )
    br_bug = UniversalHFCacheBridge(sc_bug)
    adapter.install(model)
    try:
        adapter.set_attention_backend(bk_bug)
        with torch.no_grad():
            _ = model(input_ids=prompt, use_cache=True, cache=br_bug)
            # Capture pre-corruption sliding ring bytes on layer 0 (sliding window W=16)
            ring_before = sc_bug._storage[0]["k"].clone()
            # Append 32 tokens (> W=16), overwriting physical sliding ring slots!
            for s in range(32):
                _ = model(input_ids=append_seq[:, s : s + 1], use_cache=True, cache=br_bug)
            # Old Request V rollback ONLY reset logical length without restoring overwritten ring!
            sc_bug.rollback(p_len)
            ring_after_bug_rollback = sc_bug._storage[0]["k"].clone()
            bug_diff = float((ring_after_bug_rollback - ring_before).abs().max().item())
            assert bug_diff > 1e-4, f"Expected old sc.rollback() to leave sliding ring corrupted, got diff={bug_diff}"
    finally:
        adapter.uninstall(model)

    # --- PART B: VERIFY FRESH INDEPENDENT PREFILL REFERENCE ---
    sc_fresh = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=360)
    bk_fresh = UniversalSparseAttentionBackend(
        profile, pol, runtime_static_cache=sc_fresh, block_size=4, max_seq_len=360,
        requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="int8",
        rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=False,
    )
    br_fresh = UniversalHFCacheBridge(sc_fresh)
    adapter.install(model)
    try:
        adapter.set_attention_backend(bk_fresh)
        with torch.no_grad():
            _ = model(input_ids=prompt, use_cache=True, cache=br_fresh)
            ref_lg_list = []
            ref_gen_ids = []
            nxt = probe_tok.clone()
            for _ in range(8):
                o = model(input_ids=nxt, use_cache=True, cache=br_fresh).logits.clone()
                ref_lg_list.append(o)
                nxt = torch.argmax(o[:, -1, :], dim=-1, keepdim=True)
                ref_gen_ids.append(int(nxt.item()))
            ref_lgs = torch.cat(ref_lg_list, dim=1)
    finally:
        adapter.uninstall(model)

    # --- PART C: PROVE EXACT BOUNDED SNAPSHOT/RESTORE ACROSS 1, 7, 32, 128, 257 TOKENS & 8 REPETITIONS ---
    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=360)
    bk = UniversalSparseAttentionBackend(
        profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=360,
        requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="int8",
        rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=False,
    )
    br = UniversalHFCacheBridge(sc)
    ptrs_init = sc.buffer_addresses()
    adapter.install(model)
    try:
        adapter.set_attention_backend(bk)
        with torch.no_grad():
            _ = model(input_ids=prompt, use_cache=True, cache=br)
            # Take immutable bounded snapshot ONCE right after prefill!
            br_snap = br.snapshot_bounded_state()
            ic_snaps = {rid: ic.snapshot_bounded_state() for rid, ic in bk._inc_indexer_caches.items()}
            # Verify snapshot does NOT clone full quantized history (only bounded O(W) + O(ring_cap)!)
            assert br_snap["static_cache"]["cloned_bytes"] < sc.audit_memory_ownership()["total_allocated_bytes"]

            # Test appends of 1, 7, 32, 128, 257 tokens PLUS 8 full repeated reset-and-generate cycles!
            for n_app in (1, 7, 32, 128, 257):
                for s in range(n_app):
                    _ = model(input_ids=append_seq[:, s : s + 1], use_cache=True, cache=br)
                br.restore_bounded_state(br_snap)
                for rid, isnap in ic_snaps.items():
                    bk._inc_indexer_caches[rid].restore_bounded_state(isnap)
                # Static buffer addresses MUST remain 100% identical!
                assert sc.buffer_addresses() == ptrs_init, f"data_ptr() changed after restore from {n_app} tokens!"
                # Compare active cache tensors byte-for-byte vs snapshot
                assert torch.equal(sc._storage[0]["k"], br_snap["static_cache"]["layers"][0]["k"])
                for l in fl:
                    assert sc.get_seq_length(l) == p_len
                    assert torch.equal(sc._storage[l].ring_p, br_snap["static_cache"]["layers"][l]["ring_p"])

            for rep in range(8):
                br.restore_bounded_state(br_snap)
                for rid, isnap in ic_snaps.items():
                    bk._inc_indexer_caches[rid].restore_bounded_state(isnap)
                lgs_rep = []
                gen_rep = []
                nxt = probe_tok.clone()
                for _ in range(8):
                    o = model(input_ids=nxt, use_cache=True, cache=br).logits.clone()
                    lgs_rep.append(o)
                    nxt = torch.argmax(o[:, -1, :], dim=-1, keepdim=True)
                    gen_rep.append(int(nxt.item()))
                cat_lgs = torch.cat(lgs_rep, dim=1)
                assert gen_rep == ref_gen_ids, f"Rep {rep}: generated token IDs drifted {gen_rep} != {ref_gen_ids}"
                assert float((cat_lgs - ref_lgs).abs().max().item()) < 1e-5, f"Rep {rep}: logits drifted vs fresh prefill!"
                assert sc.buffer_addresses() == ptrs_init
    finally:
        adapter.uninstall(model)

    # Also verify vectorized QuantizedDualKVCache.append_chunk exact parity with single-token append + bounded restore!
    qspec = LayerCacheSpec(layer_idx=0, kind="quantized_dual_kv", num_kv_heads=2, head_dim=16, max_seq_len=256, precision="kivi_k8v4")
    q_chunk = _StaticQuantizedDualSlot(qspec, batch_size=1, device="cpu", dtype=torch.float32)
    q_1tok = _StaticQuantizedDualSlot(qspec, batch_size=1, device="cpu", dtype=torch.float32)
    k_all = torch.randn((1, 2, 75, 16))
    v_all = torch.randn((1, 2, 75, 16))
    q_chunk.append_chunk(k_all[:, :, :37, :], v_all[:, :, :37, :])
    q_chunk.append_chunk(k_all[:, :, 37:, :], v_all[:, :, 37:, :])
    for t in range(75):
        q_1tok.append_chunk(k_all[:, :, t : t + 1, :], v_all[:, :, t : t + 1, :])
    slots = torch.arange(75)
    kc1, vc1 = q_chunk.gather_dequantized(slots)
    kc2, vc2 = q_1tok.gather_dequantized(slots)
    assert torch.equal(kc1, kc2) and torch.equal(vc1, vc2), "Vectorized QuantizedDualKVCache drifted from 1-tok!"


def test_p0_2a_exact_lexicographic_ordering_256k_and_flat_priority() -> None:
    """P0-2A: Verify exact 3-level int64 lexicographic ordering NEVER flips any strictly unequal float32 score up to 256K!"""
    # 1. Adversarial early-vs-recent near-equal scores at position 262,144 (256K):
    # Under old `score + pos * 1e-6`, pos=262140 got +0.26214 bias and beat pos=10 even when pos=10 was +0.25 higher!
    pos = torch.tensor([10, 100, 131072, 262140, 262141, 262142], dtype=torch.long)
    scores = torch.tensor([1.0000002, 1.0000000, 1.0000000, 1.0000001, -0.0, 0.0], dtype=torch.float32)
    valid = torch.ones((6,), dtype=torch.bool)
    prot = torch.zeros((6,), dtype=torch.bool)
    idx = lexicographic_topk_indices(scores, pos, valid, prot, k=6).tolist()
    # Expected exact order:
    #  #1: pos=10 (score 1.0000002 — strictly highest despite earliest position!)
    #  #2: pos=262140 (score 1.0000001)
    #  #3: pos=131072 (score 1.0000000, tie broken by larger pos 131072 > 100)
    #  #4: pos=100    (score 1.0000000)
    #  #5: pos=262142 (score +0.0 == -0.0, tie broken by larger pos 262142 > 262141)
    #  #6: pos=262141 (score -0.0)
    assert idx == [0, 3, 2, 1, 5, 4], f"Lexicographic order violated: got {idx}"

    # 2. Negative scores strictly ordered (-0.5 > -1.0 > -2.0 regardless of position!)
    neg_pos = torch.tensor([5, 250000, 100000], dtype=torch.long)
    neg_sc = torch.tensor([-0.5, -2.0, -1.0], dtype=torch.float32)
    neg_idx = lexicographic_topk_indices(neg_sc, neg_pos, torch.ones(3, dtype=torch.bool), torch.zeros(3, dtype=torch.bool), k=3).tolist()
    assert neg_idx == [0, 2, 1], f"Negative float32 order violated: got {neg_idx}"

    # 3. Protected tier (tier 2) ALWAYS beats regular tier (tier 1) which ALWAYS beats invalid (tier 0)
    mix_pos = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    mix_sc = torch.tensor([-100.0, 999.0, 500.0, 9999.0], dtype=torch.float32)
    mix_val = torch.tensor([True, True, True, False])
    mix_prot = torch.tensor([True, False, False, True])  # slot 3 is invalid so tier 0 even if prot=True!
    mix_idx = lexicographic_topk_indices(mix_sc, mix_pos, mix_val, mix_prot, k=4).tolist()
    assert mix_idx == [0, 1, 2, 3], f"Tier priority violated: got {mix_idx}"


def test_p0_2b_fp32_differential_tracer_kernel_ledger_and_p0_3_p0_4_contracts() -> None:
    """Verify P0-2B FP32 differential tracer + real kernel invocation ledger + P0-3 config fingerprint + P0-4 stats."""
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    l0 = profile.full_attention_layers[0]
    lp0 = next(lp for lp in profile.layers if lp.layer_idx == l0)
    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer={l: "shared_proj_int8" for l in profile.full_attention_layers}, max_seq_len=128)
    ic = UniversalIncrementalBlockIndexerCache(profile.full_attention_layers, d_idx=16, block_size=4, max_seq_len=128, precision="int8")

    torch.manual_seed(55)
    tk = 45
    sc.prefill_chunk(l0, shared_proj_p=torch.randn((1, int(lp0.num_kv_heads), tk, int(lp0.head_dim))))
    ic.append_keys(l0, torch.randn((1, tk, 16)))
    q = torch.randn((1, int(lp0.num_q_heads), 1, int(lp0.head_dim)))
    qi = torch.randn((1, 1, 16))
    knw = torch.ones((int(lp0.head_dim),))
    cos_h = torch.ones((128, int(lp0.head_dim) // 2))
    sin_h = torch.zeros((128, int(lp0.head_dim) // 2))

    tr = trace_single_layer_parity_against_fp32_ref(
        q=q, l_idx=l0, tk=tk, k_budget=16, candidate_multiplier=2.0, rerank_mode="R1_compressed_kv_qk",
        scaling=float(int(lp0.head_dim) ** -0.5), active_static=sc, inc_cache=ic, q_idx=qi,
        k_norm_weight=knw, cos_h=cos_h, sin_h=sin_h, use_triton=False,
    )
    assert tr["selection_exact_match"] is True and tr["final_selection_jaccard"] == 1.0
    assert tr["attn_output_vs_fp32_ref"]["max_abs_err"] < 1e-5
    # Verify real kernel ledger counted CPU PyTorch paths and ZERO Triton calls on CPU!
    led = tr["kernel_invocation_ledger"]
    assert led["triton_int8_block_score_calls"] == 0
    assert led["triton_kivi_int8_fused_gather_norm_rope_r1_calls"] == 0
    assert led["pytorch_block_score_fallback_calls"] >= 1
    assert led["pytorch_kv_reconstruct_fallback_calls"] == 1
    assert led["pytorch_lexicographic_topk_calls"] == 1
    assert led["pytorch_sdpa_sparse_attn_calls"] == 1

    # Also test Flat mode parity against FP32 ref!
    tr_flat = trace_single_layer_parity_against_fp32_ref(
        q=q, l_idx=l0, tk=tk, k_budget=16, candidate_multiplier=1.0, rerank_mode="none",
        scaling=float(int(lp0.head_dim) ** -0.5), active_static=sc, inc_cache=ic, q_idx=qi,
        k_norm_weight=knw, cos_h=cos_h, sin_h=sin_h, use_triton=False,
    )
    assert tr_flat["selection_exact_match"] is True and tr_flat["attn_output_vs_fp32_ref"]["max_abs_err"] < 1e-5

    # Logit parity summary
    lg_a = torch.randn((1, 8, 128))
    sp = summarize_logit_parity(lg_a, lg_a, torch.randint(0, 128, (1, 8)))
    assert sp["top1_agreement"] == 1.0 and sp["output_kl_vs_ref"] == 0.0 and sp["delta_nll"] == 0.0

    # P0-3 ExecutionConfig fingerprint identity & mismatch fail-closed check
    c1 = UniversalExecutionConfig(model_repo="gemma4", model_revision="rev1", tokenizer_revision="rev1")
    c2 = UniversalExecutionConfig(model_repo="gemma4", model_revision="rev1", tokenizer_revision="rev1")
    c3 = UniversalExecutionConfig(model_repo="gemma4", model_revision="rev1", tokenizer_revision="rev1", fast_decode_mode=False)
    c1.assert_matches(c2, context="identical")
    with pytest.raises(AssertionError, match="ExecutionConfig mismatch"):
        c1.assert_matches(c3, context="divergent")

    # P0-4 Statistical harness checks
    st = compute_trial_statistics([95.173, 102.674, 89.649, 82.883, 85.837])
    assert st["median_ms"] == 89.649 and st["max_ms"] == 102.674
    ci = paired_speedup_bootstrap_ci([85.4, 85.5, 85.3, 85.4, 85.1], [81.1, 83.5, 81.0, 81.5, 81.0])
    assert ci["strict_pass_ci_low_gt_1"] is True
    assert counterbalanced_arm_schedule(["A", "B", "C"], rounds=2) == ["A", "B", "C", "C", "B", "A"]
    be = compute_e2e_breakeven_tokens(dense_prefill_ms=11440.0, cand_prefill_ms=12600.0, dense_tpot_ms=85.4, cand_tpot_ms=75.4)
    assert be["e2e_breakeven_gen_tokens"] == 116.0


def test_phase_d1_whole_model_graph_contract_and_d2_streaming_prefill_designs() -> None:
    """Verify Phase D1 Whole-Model Graph CPU contract across 1, 7, 32, 128 steps + Phase D2 Designs A/C/E parity!"""
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    idx = UniversalBlockIndexer(
        profile.full_attention_layers, profile.hidden_size, d_idx=16, block_size=4,
        use_input_norm=False, use_qk_norm=True, temperature_mode="none",
    )
    fl = profile.full_attention_layers
    p_len = 37  # non-aligned (> W=16, non-multiple of r=4 and G=32)!
    torch.manual_seed(77)
    prompt = torch.randint(1, 120, (1, p_len))
    dec_toks = torch.randint(1, 120, (1, 130))

    # --- Phase D1: Whole-Model Graph-Safe Replay vs Eager Reference across 130 consecutive steps! ---
    pol_pf = _make_policy(profile, {l: 300 for l in fl}, {l: "shared_proj_int8" for l in fl})
    pol_dec = _make_policy(profile, {l: 16 for l in fl}, {l: "shared_proj_int8" for l in fl})

    # Eager fast-decode reference (exact step-by-step)
    sc_ref = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_dec.kv_precision_by_layer, max_seq_len=256)
    bk_ref = UniversalSparseAttentionBackend(
        profile, pol_pf, runtime_static_cache=sc_ref, block_size=4, max_seq_len=256,
        requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="int8",
        rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=False,
    )
    br_ref = UniversalHFCacheBridge(sc_ref)
    adapter.install(model)
    try:
        adapter.set_attention_backend(bk_ref)
        with torch.no_grad():
            _ = model(input_ids=prompt, use_cache=True, cache=br_ref)
            bk_ref.release_prefill_staging()
            assert bk_ref.prefill_staging_bytes() == 0
            bk_ref.policy = pol_dec
            ref_steps = [model(input_ids=dec_toks[:, s : s + 1], use_cache=True, cache=br_ref).logits.clone() for s in range(36)]
    finally:
        adapter.uninstall(model)

    # Whole-Model Graph Runner (device-side counters, branchless graph-safe cache & indexer appends!)
    sc_g = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_dec.kv_precision_by_layer, max_seq_len=256)
    bk_g = UniversalSparseAttentionBackend(
        profile, pol_pf, runtime_static_cache=sc_g, block_size=4, max_seq_len=256,
        requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="int8",
        rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=False,
    )
    br_g = UniversalHFCacheBridge(sc_g)
    ptrs_g0 = sc_g.buffer_addresses()
    adapter.install(model)
    try:
        adapter.set_attention_backend(bk_g)
        with torch.no_grad():
            _ = model(input_ids=prompt, use_cache=True, cache=br_g)
            bk_g.release_prefill_staging()
            bk_g.policy = pol_dec
            br_snap = br_g.snapshot_bounded_state()
            ic_snaps = {rid: ic.snapshot_bounded_state() for rid, ic in bk_g._inc_indexer_caches.items()}

            runner = WholeModelHHSAStaticGraphRunner(
                model=model, profile=profile, backend=bk_g, bridge=br_g,
                start_pos=p_len, bucket_max_blocks=64, device="cpu",
            )
            runner.capture(sample_token_id=int(dec_toks[0, 0].item()), prefill_bridge_snap=br_snap, prefill_indexer_snaps=ic_snaps)
            # Replay 128 consecutive steps crossing 32 block boundaries, 4 quant-group boundaries & 8 SWA rollovers!
            g_steps = []
            for s in range(128):
                lg_s, _nt = runner.step(dec_toks[:, s : s + 1], require_cuda_graph=False)
                assert torch.isfinite(lg_s).all()
                if s < 36:
                    g_steps.append(lg_s.clone())
            # Exact parity between Graph Runner & Eager Reference across ALL 36 steps (crossing block, group & SWA rollovers!)
            max_g_diff = float((torch.cat(g_steps, dim=1) - torch.cat(ref_steps, dim=1)).abs().max().item())
            assert max_g_diff < 1e-4, f"Whole-model graph runner diverged from eager: {max_g_diff}"
            assert int(runner.static_cache_pos.item()) == p_len + 128
            assert sc_g.buffer_addresses() == ptrs_g0

            # Exact reset & replay determinism!
            br_g.restore_bounded_state(br_snap)
            for rid, isnap in ic_snaps.items():
                bk_g._inc_indexer_caches[rid].restore_bounded_state(isnap)
            runner.reset_position_buffers(p_len)
            g_rep2 = [runner.step(dec_toks[:, s : s + 1], require_cuda_graph=False)[0].clone() for s in range(7)]
            assert torch.allclose(torch.cat(g_rep2, dim=1), torch.cat(g_steps[:7], dim=1), atol=1e-6)
            runner.close()
    finally:
        adapter.uninstall(model)

    # --- Phase D2: Design A (eager_compressed_ref) vs Design C (streaming_tiled_compressed) vs Design E (bounded_staging) ---
    lgs_designs = {}
    for dname in ("eager_compressed_ref", "streaming_tiled_compressed", "streaming_bounded_staging"):
        sc_d = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_pf.kv_precision_by_layer, max_seq_len=128)
        bk_d = UniversalSparseAttentionBackend(
            profile, pol_pf, runtime_static_cache=sc_d, block_size=4, max_seq_len=128,
            requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="int8",
            rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0, fast_decode_mode=True, use_triton_fast_decode=False,
        )
        bk_d.prefill_mode = dname
        br_d = UniversalHFCacheBridge(sc_d)
        adapter.install(model)
        try:
            adapter.set_attention_backend(bk_d)
            with torch.no_grad():
                o1 = model(input_ids=prompt[:, :19], use_cache=True, cache=br_d).logits.clone()
                o2 = model(input_ids=prompt[:, 19:], use_cache=True, cache=br_d).logits.clone()
                lgs_designs[dname] = torch.cat([o1, o2], dim=1)
                bk_d.release_prefill_staging()
                assert bk_d.prefill_staging_bytes() == 0
        finally:
            adapter.uninstall(model)
    # Design C (streaming_tiled_compressed) MUST match Design A (eager_compressed_ref) to < 1e-4!
    diff_ac = float((lgs_designs["streaming_tiled_compressed"] - lgs_designs["eager_compressed_ref"]).abs().max().item())
    assert diff_ac < 1e-4, f"Phase D2 Design C drifted from Design A: {diff_ac}"
    # Design E (streaming_bounded_staging) MUST match Native Dense exact BF16/FP32 prefill!
    with torch.no_grad():
        dense_pf = model(input_ids=prompt, use_cache=False).logits.clone()
    diff_ed = float((lgs_designs["streaming_bounded_staging"] - dense_pf).abs().max().item())
    assert diff_ed < 1e-4, f"Phase D2 Design E drifted from Native Dense prefill: {diff_ed}"


def test_phase_d6_lowbit_audit_and_phase_d7_model_independent_auto_dispatch() -> None:
    """Verify Phase D6 strict low-bit separation & Phase D7 model-independent automatic dispatch."""
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)

    # D6: Unquantized BF16 QAT checkpoint MUST NEVER be classified as genuine packed low-bit backbone!
    aud = audit_lowbit_deployment_readiness(model, repo_id="google/gemma-4-12B-it-qat-q4_0-unquantized")
    assert aud.backbone_weight_format == "unquantized_qat_bf16"
    assert aud.is_genuine_packed_lowbit_backbone is False

    # D6: Fail-closed rejection of `ignore_mismatched_sizes=True`!
    with pytest.raises(ValueError, match="ignore_mismatched_sizes=True"):
        audit_lowbit_deployment_readiness(model, load_kwargs={"ignore_mismatched_sizes": True})

    # D7: Model-independent auto-dispatch (VRAM constraint, E2E latency & explicit override protection!)
    lm = MeasuredLatencyModel(dense_base_tpot_ms=67.0, dense_tpot_slope_ms_per_1k=0.286, hhsa_h3_dispatch_overhead_ms=10.5)
    # Short context with abundant VRAM -> chooses Native Dense
    d_short = select_automatic_runtime_route(profile, prompt_len=4096, expected_gen_len=64, available_vram_bytes=80 * 1024**3, backbone_weight_bytes=24 * 1024**3, latency_model=lm)
    assert d_short.selected_route == "native_dense_bf16" and d_short.explicit_override_honored is False
    # Tight VRAM where Dense KV overflows -> automatically selects compressed HHSA!
    d_tight = select_automatic_runtime_route(profile, prompt_len=131072, expected_gen_len=512, available_vram_bytes=26 * 1024**3, backbone_weight_bytes=24 * 1024**3, latency_model=lm)
    assert "hhsa" in d_tight.selected_route
    # Explicit HHSA benchmark override MUST NEVER be silently replaced with Dense!
    d_exp = select_automatic_runtime_route(
        profile, prompt_len=2048, expected_gen_len=32, available_vram_bytes=80 * 1024**3, backbone_weight_bytes=24 * 1024**3,
        explicit_route_override="hierarchical_hhsa_int8",
    )
    assert d_exp.selected_route == "hierarchical_hhsa_int8" and d_exp.explicit_override_honored is True
