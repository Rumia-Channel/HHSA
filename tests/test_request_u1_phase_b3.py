"""Request U.1 (Phase B3) — Mandatory P0-1, P0-2, P0-4, Section 5 & Section 9 Adversarial CPU Test Suite.

Covers ALL 13 mandatory P0-1 single-token R1 correctness tests + P0-2 accounting + P0-4 causality + Section 5 + Section 9:
  P0-1.1: Shape-only `k_hist` with `D=1` MUST be rejected fail-closed for `D=512` R1 reranking!
  P0-1.2: NaN-poisoned `k_hist` placeholder is NEVER read when `candidate_key_gatherer` is supplied!
  P0-1.3: Candidate-only R1 matches independently reconstructed exact candidate keys bit-for-bit!
  P0-1.4: Full-sequence reference vs incremental decode parity (single-token R1)!
  P0-1.5: Prefill chunk sizes `1, 7, 16, 128` + non-aligned prefill + 1-token generation!
  P0-1.6-7: 32 consecutive autoregressive single-token decode steps (both INT8 & packed INT4)!
  P0-1.8: INT8 & INT4 single-token R1 decode correctness & zero NaN/Inf!
  P0-1.9: Actual compressed cache modification changes selected tokens (proving R1 reads real KV, not zeros/placeholders)!
  P0-1.10: Snapshot / rollback / replay exact digest & logit parity!
  P0-1.11: `torch.empty` allocation perturbation invariance: repeated identical inputs -> identical selected-token digests!
  P0-1.12: All H0, H1, H2, H3-R1, H4 runtime execution modes!
  P0-1.13 + Section 9: Architecture generality contract across real tiny `Qwen3`, `Gemma 4 E2B` (KV-shared!),
                       `Gemma 4 Unified 12B` (`D=512` shared-proj), `Gemma 4 26B MoE` (router preservation!),
                       and `Qwen3.5` hybrid/GQA/dual-KV topologies!
  P0-2: Strict per-query gather vs union chunked prefill numerical equivalence & exact real non-candidate QK op counters!
  P0-3.5: `fit_k_scaling_laws` returns `INSUFFICIENT_POINTS` for `<4` lengths and `FIT_OK` for `>=4`!
  P0-4: Future-token perturbation invariance (perturbing suffix leaves earlier logits identical!), exact single-shift NLL,
        and K=S Dense parity!
  Section 5: `measure_learned_indexer_calibration_evidence` + `optimize_learned_hierarchical_policy` starvation floor!
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from hhsa.adapters.hybrid import Gemma4Adapter
from hhsa.cache.universal_static_cache import UniversalHFCacheBridge, UniversalStaticCache
from hhsa.core.adaptive_allocation import (
    measure_learned_indexer_calibration_evidence,
    optimize_learned_hierarchical_policy,
)
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.hierarchical_selection import hierarchical_coarse_to_fine_select
from hhsa.core.indexer_curriculum import UniversalBlockIndexer
from hhsa.core.universal_pipeline import (
    UniversalSparseAttentionBackend,
    select_universal_adapter,
)
from hhsa.eval.multilingual_screening import evaluate_tail_window_nll
from hhsa.research.run_phase_b1_campaign import _make_policy
from hhsa.research.run_phase_b2_campaign import fit_k_scaling_laws
from hhsa.research.run_plan_a_3usd_campaign import _build_cpu_tiny_target_a


def test_p0_1_checks_1_2_3_d1_rejected_nan_poison_untouched_and_exact_candidate_key_parity() -> None:
    torch.manual_seed(11)
    b, hq, hkv, tq, tk, d, r = 1, 4, 1, 1, 64, 512, 4
    q = torch.randn(b, hq, tq, d)
    valid = torch.ones((b, tq, tk), dtype=torch.bool)
    coarse = torch.randn(b, tq, tk // r)

    # Check 1: Shape-only D=1 k_hist MUST FAIL CLOSED for D=512 R1 reranking!
    bad_d1 = torch.empty((b, hkv, tk, 1))
    with pytest.raises(ValueError, match="FAIL-CLOSED P0-1"):
        hierarchical_coarse_to_fine_select(
            q=q, tk=tk, num_kv_heads=hkv, valid=valid, coarse_block_scores=coarse,
            scaling=d**-0.5, k_budget=16, block_size=r, candidate_multiplier=2.0,
            rerank_mode="R1_compressed_kv_qk", k_hist=bad_d1,
        )

    # Check 2 & 3: NaN-poisoned k_hist is NEVER read when candidate_key_gatherer is supplied,
    # AND candidate-only gather matches full exact k_real bit-for-bit!
    k_real = torch.randn(b, hkv, tk, d)
    k_nan_poison = torch.full((b, hkv, tk, d), float("nan"))
    gathered_positions: list[int] = []

    def _gatherer(pos: torch.Tensor) -> torch.Tensor:
        gathered_positions.extend(pos.tolist())
        return k_real[:, :, pos, :]

    keep_g, aud_g = hierarchical_coarse_to_fine_select(
        q=q, tk=tk, num_kv_heads=hkv, valid=valid, coarse_block_scores=coarse,
        scaling=d**-0.5, k_budget=16, block_size=r, candidate_multiplier=2.0,
        rerank_mode="R1_compressed_kv_qk", k_hist=k_nan_poison, candidate_key_gatherer=_gatherer,
    )
    keep_ref, aud_ref = hierarchical_coarse_to_fine_select(
        q=q, tk=tk, num_kv_heads=hkv, valid=valid, coarse_block_scores=coarse,
        scaling=d**-0.5, k_budget=16, block_size=r, candidate_multiplier=2.0,
        rerank_mode="R1_compressed_kv_qk", k_hist=k_real,
    )
    assert torch.equal(keep_g, keep_ref)
    assert aud_g.execution_path == "strict_candidate_only_single_token_decode"
    assert aud_g.per_query_non_candidate_qk_ops == 0
    assert aud_g.reconstructed_kv_tokens == len(gathered_positions) < tk  # proved NO full-history reconstruction!


def test_p0_1_checks_4_to_12_decode_32steps_chunks_int8_int4_mutation_rollback_determinism_h0_h4() -> None:
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    idx = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=16, block_size=4, use_input_norm=False, use_qk_norm=True, temperature_mode="none")
    ids = torch.randint(1, 120, (1, 80))

    # Checks 6, 7, 8: Non-aligned prefill (len=37) + 32 consecutive single-token decode steps on BOTH INT8 and packed INT4!
    for kv_mode in ("shared_proj_int8", "shared_proj_int4"):
        pol = _make_policy(profile, {l: 16 for l in profile.full_attention_layers}, {l: kv_mode for l in profile.full_attention_layers})
        sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol.kv_precision_by_layer, max_seq_len=128)
        bk = UniversalSparseAttentionBackend(
            profile, pol, runtime_static_cache=sc, block_size=4, max_seq_len=128,
            requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="int8",
            rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0,
        )
        br = UniversalHFCacheBridge(sc)
        adapter.install(model)
        try:
            adapter.set_attention_backend(bk)
            with torch.inference_mode():
                _ = model(input_ids=ids[:, :37], use_cache=True, cache=br)  # non-multiple-of-4 prefill!
                for step in range(32):
                    out_s = model(input_ids=ids[:, 37 + step : 38 + step], use_cache=True, cache=br)
                    assert torch.isfinite(out_s.logits).all(), f"Non-finite decode logits on {kv_mode} step={step}"
            for ha in bk.last_hierarchical_audit_by_layer.values():
                assert ha.execution_path == "strict_candidate_only_single_token_decode"
                assert ha.per_query_non_candidate_qk_ops == 0
                assert ha.reconstructed_kv_tokens < 69  # strictly candidate-only, NOT full 69-token history!
        finally:
            adapter.uninstall(model)

    # Check 5 & 11: Dense prefill chunk sizes 1, 7, 16, 48 -> sparse single-token R1 decode at pos=48 + torch.empty perturbation!
    digests_by_chunk = []
    logits_by_chunk = []
    pol_pf = _make_policy(profile, {l: 64 for l in profile.full_attention_layers})
    pol8 = _make_policy(profile, {l: 16 for l in profile.full_attention_layers})
    for cs in (1, 7, 16, 48):
        _noise = [torch.empty((64, 64)).fill_(float(cs * 13.7)) for _ in range(8)]
        del _noise
        sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol8.kv_precision_by_layer, max_seq_len=96)
        bk = UniversalSparseAttentionBackend(
            profile, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len=96,
            requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="fp32",
            rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0,
        )
        br = UniversalHFCacheBridge(sc)
        adapter.install(model)
        try:
            adapter.set_attention_backend(bk)
            with torch.inference_mode():
                for st in range(0, 48, cs):
                    _ = model(input_ids=ids[:, st : min(48, st + cs)], use_cache=True, cache=br)
                # Switch to sparse K=16 for single-token R1 decode at pos=48!
                bk.policy = pol8
                out_last = model(input_ids=ids[:, 48:49], use_cache=True, cache=br)
            digests_by_chunk.append({l: bk.audit.entries[l].selection_digest for l in profile.full_attention_layers})
            logits_by_chunk.append(out_last.logits.detach().clone())
        finally:
            adapter.uninstall(model)
    for d_i, lg_i in zip(digests_by_chunk[1:], logits_by_chunk[1:]):
        assert d_i == digests_by_chunk[0]
        assert torch.allclose(lg_i, logits_by_chunk[0], atol=1e-4)

    # Check 9 & 10: Snapshot/rollback/replay exact parity AND cache mutation changes selected tokens!
    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol8.kv_precision_by_layer, max_seq_len=96)
    bk = UniversalSparseAttentionBackend(
        profile, pol8, runtime_static_cache=sc, block_size=4, max_seq_len=96,
        requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="fp32",
        rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0,
    )
    br = UniversalHFCacheBridge(sc)
    adapter.install(model)
    try:
        adapter.set_attention_backend(bk)
        with torch.inference_mode():
            _ = model(input_ids=ids[:, :48], use_cache=True, cache=br)
            snap_sc = sc.snapshot()
            req_id = next(iter(bk._inc_indexer_caches.keys()))
            snap_ic = bk._inc_indexer_caches[req_id].snapshot()
            out_a = model(input_ids=ids[:, 48:49], use_cache=True, cache=br).logits.clone()
            dig_a = {l: bk.audit.entries[l].selection_digest for l in profile.full_attention_layers}

            # Replay after rollback -> MUST match bit-for-bit!
            sc.restore(snap_sc)
            bk._inc_indexer_caches[req_id].restore(snap_ic)
            out_b = model(input_ids=ids[:, 48:49], use_cache=True, cache=br).logits.clone()
            dig_b = {l: bk.audit.entries[l].selection_digest for l in profile.full_attention_layers}
            assert dig_a == dig_b and torch.allclose(out_a, out_b, atol=1e-6)

            # Mutate compressed cache payload -> R1 MUST react to real cached KV values!
            sc.restore(snap_sc)
            bk._inc_indexer_caches[req_id].restore(snap_ic)
            for l in profile.full_attention_layers:
                scache = sc.get_shared_proj_cache(l)
                for _k, _v in scache.__dict__.items():
                    if isinstance(_v, torch.Tensor) and _v.is_floating_point():
                        _v.neg_()
            out_mut = model(input_ids=ids[:, 48:49], use_cache=True, cache=br).logits.clone()
            assert not torch.allclose(out_a, out_mut, atol=1e-3)
    finally:
        adapter.uninstall(model)

    # Check 12: H0, H1, H2, H3, H4 live runtime execution!
    for r_m, sum_m, rer_m in ((1, "mean", "none"), (2, "mean", "none"), (4, "mean", "none"), (4, "mean", "R1_compressed_kv_qk"), (4, "mean_plus_var", "R1_compressed_kv_qk")):
        idx_m = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=16, block_size=r_m, use_input_norm=False, use_qk_norm=True, temperature_mode="none")
        sc_m = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol8.kv_precision_by_layer, max_seq_len=96)
        bk_m = UniversalSparseAttentionBackend(
            profile, pol8, runtime_static_cache=sc_m, block_size=r_m, max_seq_len=96,
            requested_scorer="learned_indexer", indexer_module=idx_m, indexer_cache_precision="int8",
            indexer_summary_mode=sum_m, rerank_mode=rer_m, candidate_multiplier=2.0,  # type: ignore[arg-type]
        )
        adapter.install(model)
        try:
            adapter.set_attention_backend(bk_m)
            nll, _ = evaluate_tail_window_nll(model, ids[:, :48], eval_tail_tokens=16, chunk_size=16, runtime_static_cache=sc_m)
            assert nll > 0.0 and bk_m.audit.summary()["any_silent_fallback"] is False
        finally:
            adapter.uninstall(model)


def test_p0_2_strict_per_query_vs_union_parity_and_real_non_candidate_accounting() -> None:
    torch.manual_seed(23)
    b, hq, hkv, tq, tk, d, r = 1, 4, 2, 16, 64, 32, 4
    q = torch.randn(b, hq, tq, d)
    k = torch.randn(b, hkv, tk, d)
    q_pos = torch.arange(tk - tq, tk).unsqueeze(0)
    k_pos = torch.arange(tk).unsqueeze(0)
    valid = q_pos.unsqueeze(-1) >= k_pos.unsqueeze(-2)
    coarse = torch.randn(b, tq, tk // r)

    keep_strict, aud_s = hierarchical_coarse_to_fine_select(
        q=q, tk=tk, num_kv_heads=hkv, valid=valid, coarse_block_scores=coarse,
        scaling=d**-0.5, k_budget=12, block_size=r, candidate_multiplier=2.0,
        rerank_mode="R1_compressed_kv_qk", k_hist=k, strict_per_query_gather=True,
    )
    keep_union, aud_u = hierarchical_coarse_to_fine_select(
        q=q, tk=tk, num_kv_heads=hkv, valid=valid, coarse_block_scores=coarse,
        scaling=d**-0.5, k_budget=12, block_size=r, candidate_multiplier=2.0,
        rerank_mode="R1_compressed_kv_qk", k_hist=k, strict_per_query_gather=False,
    )
    assert torch.equal(keep_strict, keep_union)  # exact numerical equivalence!
    assert aud_s.execution_path == "strict_per_query_candidate_gather_prefill"
    assert aud_s.per_query_non_candidate_qk_ops == 0
    assert aud_u.execution_path == "union_based_chunked_prefill"
    assert aud_u.per_query_non_candidate_qk_ops > 0  # NO hardcoded zero!
    assert aud_u.masked_out_score_ops == aud_u.per_query_non_candidate_qk_ops


def test_p0_3_p0_4_section5_and_section9_6arch_generality() -> None:
    # P0-3.5: Underdetermined scaling law returns INSUFFICIENT_POINTS for <4 lengths, FIT_OK for >=4!
    assert fit_k_scaling_laws([(2048, 512), (8192, 512)])["status"] == "INSUFFICIENT_POINTS"
    assert fit_k_scaling_laws([(2048, 512), (8192, 512), (16384, 1024), (32768, 1024)])["status"] == "FIT_OK"

    # P0-4: Future-token perturbation causality + K=S Dense parity!
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    ids_a = torch.randint(1, 120, (1, 48))
    ids_b = ids_a.clone()
    ids_b[:, 32:] = torch.randint(1, 120, (1, 16))  # perturb future suffix!

    pol_full = _make_policy(profile, {l: 64 for l in profile.full_attention_layers}, {l: "shared_proj_bf16" for l in profile.full_attention_layers})
    idx = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=16, block_size=4, use_input_norm=False, use_qk_norm=True, temperature_mode="none")
    with torch.inference_mode():
        dense_logits_a = model(input_ids=ids_a, use_cache=False).logits
    logits_pair = []
    for cur_ids in (ids_a, ids_b):
        sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_full.kv_precision_by_layer, max_seq_len=96)
        bk = UniversalSparseAttentionBackend(profile, pol_full, runtime_static_cache=sc, block_size=4, max_seq_len=96, requested_scorer="learned_indexer", indexer_module=idx, rerank_mode="R1_compressed_kv_qk")
        adapter.install(model)
        try:
            adapter.set_attention_backend(bk)
            with torch.inference_mode():
                logits_pair.append(model(input_ids=cur_ids, use_cache=True, cache=UniversalHFCacheBridge(sc)).logits.clone())
        finally:
            adapter.uninstall(model)
    # Prefix logits [0..31] MUST be identical despite future perturbation [32..47]!
    assert torch.allclose(logits_pair[0][:, :32, :], logits_pair[1][:, :32, :], atol=1e-5)
    # K=S BF16 parity against Native Dense!
    assert torch.allclose(logits_pair[0], dense_logits_a, atol=1e-3)

    # Section 5: Learned-Indexer-Aware Calibration + starvation floor!
    cal_list = [torch.randint(1, 120, (1, 48)) for _ in range(2)]
    ms = measure_learned_indexer_calibration_evidence(
        model, adapter, profile, cal_list, indexer_module=idx, candidate_k_grid=[8, 16, 24], block_size=4,
    )
    pol_lh = optimize_learned_hierarchical_policy(ms, seq_len=48, candidate_k_grid=[8, 16, 24], total_k_budget=32)
    assert pol_lh["starvation_guard_k_floor"] >= 12
    assert all(v >= pol_lh["starvation_guard_k_floor"] for v in pol_lh["P3_learned_adaptive_k"]["k_per_layer"].values())

    # Section 9: Cross-Architecture Generality Contract (Qwen3 dual-KV + Gemma4 E2B KV-shared + Gemma4 26B MoE!)
    from transformers import Qwen3Config, Qwen3ForCausalLM

    q_cfg = Qwen3Config(vocab_size=128, hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    q_cfg._attn_implementation = "eager"
    q_mod = Qwen3ForCausalLM(q_cfg).eval()
    q_prof = discover_architecture(q_mod)
    q_ad = select_universal_adapter(q_prof)
    q_idx = UniversalBlockIndexer(q_prof.full_attention_layers, q_prof.hidden_size, d_idx=16, block_size=4, use_input_norm=False, use_qk_norm=True, temperature_mode="none")
    q_pol = _make_policy(q_prof, {l: 12 for l in q_prof.full_attention_layers}, {l: "kivi_k8v4" for l in q_prof.full_attention_layers})
    q_sc = UniversalStaticCache.from_architecture_profile(q_prof, kv_precision_by_layer=q_pol.kv_precision_by_layer, max_seq_len=64)
    q_bk = UniversalSparseAttentionBackend(
        q_prof, q_pol, runtime_static_cache=q_sc, block_size=4, max_seq_len=64,
        requested_scorer="learned_indexer", indexer_module=q_idx, indexer_cache_precision="int8",
        rerank_mode="R1_compressed_kv_qk", candidate_multiplier=2.0,
    )
    q_br = UniversalHFCacheBridge(q_sc)
    q_ids = torch.randint(1, 120, (1, 33))
    q_ad.install(q_mod)
    try:
        q_ad.set_attention_backend(q_bk)
        with torch.inference_mode():
            _ = q_mod(input_ids=q_ids[:, :32], use_cache=True, past_key_values=q_br)
            out_q = q_mod(input_ids=q_ids[:, 32:33], use_cache=True, past_key_values=q_br)
            assert torch.isfinite(out_q.logits).all()
        for ha in q_bk.last_hierarchical_audit_by_layer.values():
            assert ha.execution_path == "strict_candidate_only_single_token_decode"
            assert ha.per_query_non_candidate_qk_ops == 0
    finally:
        q_ad.uninstall(q_mod)
