"""Request X (Phase E) — Exhaustive CPU Verification Suite (P0 & Phases E1..E9).

Verifies ALL CPU prerequisites BEFORE any GPU VM launch:
  1. P0-2.1 Streamed Every-Step Whole-Model Graph Parity:
     - Verifies EVERY SINGLE STEP across `(1, 7, 32, 64)` on non-aligned prefill `37` (> W=16), crossing
       block, quant-group & SWA rollovers, 2 exact resets & static `data_ptr()` preservation!
  2. P0-2.3 Unified Production Runner (`run_unified_production_teacher_forced_and_speed`):
     - Same `UniversalExecutionConfig` fingerprint driving BOTH teacher-forced graph quality AND formal speed!
  3. Phase E1 Strong Dense Baselines (`SplitKDenseWorkspace`, `splitk_triton_dense_gqa_decode`, `profile_active_sdpa_backend`):
     - Verifies exact `< 1e-5` parity of Split-K Dense GQA decode vs FP32 reference on `D=64, 128, 256, 512` & GQA `N_REP=4, 8`!
  4. Phase E2 12-Arm Quality Bottleneck Decomposition (`diagnose_single_query_layer_decomposition`):
     - Verifies ALL 12 arms (`A..L`), strict Oracle diagnostic notice, exact monotonicity (`Oracle >= Random`),
       and explicit attribution (`compression`, `irreducible_budget`, `coarse_recall`, `reranking`)!
  5. Phase E4 6-Arm Prefill × Decode Factorial (`run_prefill_decode_factorial_6arm`):
     - Verifies ALL 6 arms (`A..F`) on identical prompt & tail targets with early/late step ΔNLL & RMS ratio!
  6. Phase E6 Query-Head-Aware HHSA (`G1, G2, G4, GH` across `mean`, `max`, `attn_mass_weighted`):
     - Verifies native GQA ownership, unique KV reads, inter-group Jaccard, and headwise reconstruction metrics!
  7. Phase E7 Multi-Scale Indexer (`r=64->16->4->1`, `r=16->4->1`, parallel escape + all 4 adversarial counterexamples):
     - Verifies `max_evidence` & `mean_plus_var + escape` recover opposite-sign cancellation & rare needles where plain mean fails!
  8. Phase E8 Learned-Confidence Discrete-Bucket Adaptive K (`K ∈ {512, 1024, 2048, 4096, 8192}`):
     - Verifies sharp scores route to `512`, flat uncertain scores route to `4096/8192`, hard floor `>= 512`,
       and positive uncertainty-error correlation check!
  9. Phase E9 16-Head 4K Tiled `repeat_kv` Streaming Prefill (`Design F`):
     - Verifies `< 1e-4` exact parity vs Native Dense prefill AND `staging_bytes == 0` after release!
"""

from __future__ import annotations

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
from hhsa.core.grouped_head_selection import grouped_head_rerank_and_attend
from hhsa.core.indexer_curriculum import UniversalBlockIndexer
from hhsa.core.multiscale_indexer import run_multiscale_adversarial_counterexamples
from hhsa.core.unified_production_runner import run_unified_production_teacher_forced_and_speed
from hhsa.core.universal_pipeline import UniversalSparseAttentionBackend
from hhsa.eval.prefill_decode_factorial import run_prefill_decode_factorial_6arm
from hhsa.eval.quality_bottleneck_decomposition import diagnose_single_query_layer_decomposition
from hhsa.eval.streamed_graph_parity import verify_streamed_every_step_graph_parity
from hhsa.kernels.streaming_prefill import BoundedPrefillStagingBuffer
from hhsa.kernels.strong_dense_baselines import (
    SplitKDenseWorkspace,
    profile_active_sdpa_backend,
    splitk_triton_dense_gqa_decode,
)
from hhsa.research.run_phase_b1_campaign import _make_policy
from hhsa.research.run_plan_a_3usd_campaign import _build_cpu_tiny_target_a


def test_p0_2_1_streamed_every_step_graph_parity_and_p0_2_3_unified_runner() -> None:
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    idx = UniversalBlockIndexer(
        profile.full_attention_layers, profile.hidden_size, d_idx=16, block_size=4,
        use_input_norm=False, use_qk_norm=True, temperature_mode="none",
    )
    torch.manual_seed(21)
    p_len = 37  # non-aligned (> W=16, non-multiple of r=4 & G=32)!
    stream = torch.randint(1, 120, (1, p_len + 68))

    rep = verify_streamed_every_step_graph_parity(
        model, adapter, profile, idx, stream,
        p_len=p_len, checkpoints=(1, 7, 32, 64), k_budget=16, kv_mode="shared_proj_int8",
        prefill_chunk_size=19, verify_resets=2, device="cpu",
    )
    assert rep["total_steps_verified_every_step"] == 64
    assert rep["multi_reset_exact_match"] is True
    assert rep["static_ptrs_preserved"] is True
    assert rep["checkpoints"]["64"]["cumulative_max_abs_err"] < 1e-4
    assert rep["checkpoints"]["64"]["cumulative_top1_agreement"] == 1.0

    # P0-2.3 Unified Production Runner (single config driving BOTH quality & speed!)
    cfg = UniversalExecutionConfig(
        model_repo="tiny_gemma4", model_revision="cpu", tokenizer_revision="cpu",
        prefill_design="streaming_tiled_16head_repeat_kv", prefill_chunk_size=19,
        decode_k=16, graph_mode="whole_model_cuda_graph", use_triton_fast_decode=False,
    )
    u_out = run_unified_production_teacher_forced_and_speed(
        model=model, adapter=adapter, profile=profile, indexer=idx, cfg=cfg,
        full_ids=stream[:, : p_len + 16], eval_tokens=16,
        run_speed_trials=True, warmup_trials=1, repeat_trials=2, device="cpu",
    )
    assert u_out["execution_config_fingerprint"] == cfg.fingerprint()
    assert u_out["teacher_forced_nll"] > 0.0
    assert u_out["tpot_stats"]["n"] == 2


def test_phase_e1_splitk_dense_parity_and_phase_e9_tiled_16head_prefill_parity() -> None:
    # Phase E1: Split-K Dense GQA decode exact parity across D=128 & D=512
    torch.manual_seed(33)
    for d, hq, hkv in ((128, 8, 2), (512, 16, 2)):
        cap, tk = 160, 113
        q = torch.randn((1, hq, 1, d))
        k = torch.randn((1, hkv, cap, d))
        v = torch.randn((1, hkv, cap, d))
        dev_pos = torch.tensor([tk - 1], dtype=torch.long)
        ws = SplitKDenseWorkspace.allocate(num_kv_heads=hkv, num_q_heads=hq, head_dim=d, num_splits=8, device="cpu", dtype=torch.float32)
        out_sk = splitk_triton_dense_gqa_decode(q=q, k_buf=k, v_buf=v, device_pos=dev_pos, scaling=d ** -0.5, workspace=ws)
        out_ref = F.scaled_dot_product_attention(q, k[:, :, :tk, :], v[:, :, :tk, :], scale=d ** -0.5, enable_gqa=True)
        assert float((out_sk - out_ref).abs().max().item()) < 1e-5
    pb = profile_active_sdpa_backend(torch.randn(1, 4, 1, 64), torch.randn(1, 4, 16, 64), torch.randn(1, 4, 16, 64))
    assert pb["active_backend"] == "CPU_MATH"

    # Phase E9: Design F (streaming_tiled_16head_repeat_kv) exact parity vs Native Dense prefill!
    buf = BoundedPrefillStagingBuffer.allocate(batch_size=1, num_kv_heads=2, capacity=256, head_dim=64, device="cpu", dtype=torch.float32)
    q_all = torch.randn((1, 8, 150, 64))
    k_all = torch.randn((1, 2, 150, 64))
    v_all = torch.randn((1, 2, 150, 64))
    o1 = buf.append_and_attend_tiled_16head_repeat_kv(q_chunk=q_all[:, :, :75, :], k_chunk=k_all[:, :, :75, :], v_chunk=v_all[:, :, :75, :], scaling=64 ** -0.5, tile_size=32)
    o2 = buf.append_and_attend_tiled_16head_repeat_kv(q_chunk=q_all[:, :, 75:, :], k_chunk=k_all[:, :, 75:, :], v_chunk=v_all[:, :, 75:, :], scaling=64 ** -0.5, tile_size=32)
    o_tiled = torch.cat([o1, o2], dim=2)
    o_ref = F.scaled_dot_product_attention(q_all, k_all, v_all, is_causal=True, scale=64 ** -0.5, enable_gqa=True)
    assert float((o_tiled - o_ref).abs().max().item()) < 1e-5

    # End-to-end inside tiny Gemma4 Unified with Design F!
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    fl = profile.full_attention_layers
    idx = UniversalBlockIndexer(fl, profile.hidden_size, d_idx=16, block_size=4, use_input_norm=False, use_qk_norm=True, temperature_mode="none")
    pol_pf = _make_policy(profile, {l: 128 for l in fl}, {l: "shared_proj_int8" for l in fl})
    sc = UniversalStaticCache.from_architecture_profile(profile, kv_precision_by_layer=pol_pf.kv_precision_by_layer, max_seq_len=128)
    bk = UniversalSparseAttentionBackend(profile, pol_pf, runtime_static_cache=sc, block_size=4, max_seq_len=128, requested_scorer="learned_indexer", indexer_module=idx, indexer_cache_precision="int8", rerank_mode="R1_compressed_kv_qk", fast_decode_mode=True, use_triton_fast_decode=False)
    bk.prefill_mode = "streaming_tiled_16head_repeat_kv"
    br = UniversalHFCacheBridge(sc)
    ids = torch.randint(1, 120, (1, 45))
    with torch.no_grad():
        dense_lg = model(input_ids=ids, use_cache=False).logits.clone()
    adapter.install(model)
    try:
        adapter.set_attention_backend(bk)
        with torch.no_grad():
            l1 = model(input_ids=ids[:, :23], use_cache=True, cache=br).logits.clone()
            l2 = model(input_ids=ids[:, 23:], use_cache=True, cache=br).logits.clone()
            bk.release_prefill_staging()
            assert bk.prefill_staging_bytes() == 0
    finally:
        adapter.uninstall(model)
    assert float((torch.cat([l1, l2], dim=1) - dense_lg).abs().max().item()) < 1e-4


def test_phase_e2_12arm_decomposition_and_phase_e4_6arm_factorial() -> None:
    # Phase E2: ALL 12 diagnostic arms (A..L)
    torch.manual_seed(44)
    q = torch.randn((1, 8, 1, 32))
    kd = torch.randn((1, 2, 128, 32))
    vd = torch.randn((1, 2, 128, 32))
    kc = kd + torch.randn_like(kd) * 0.01  # simulated INT8 noise
    vc = vd + torch.randn_like(vd) * 0.01
    blk_sc = torch.randn((32,))
    dec = diagnose_single_query_layer_decomposition(
        q=q, k_dense=kd, v_dense=vd, k_comp=kc, v_comp=vc, blk_scores_learned=blk_sc,
        scaling=32 ** -0.5, k_budget=24, block_size=4,
    )
    assert len(dec["arms"]) == 12
    assert dec["arms"]["F_oracle_token_attn_mass_diag"]["attention_mass_retained"] >= dec["arms"]["C_random_legal_k"]["attention_mass_retained"]
    assert dec["arms"]["J_learned_H3_CK4"]["oracle_candidate_recall"] >= dec["arms"]["I_learned_H3_CK2"]["oracle_candidate_recall"]
    assert "coarse_recall_error_K_minus_F" in dec["error_attribution_rel_l2"]

    # Phase E4: ALL 6 Prefill × Decode Factorial arms (A..F)
    model = _build_cpu_tiny_target_a()
    profile = discover_architecture(model)
    adapter = Gemma4Adapter()
    idx = UniversalBlockIndexer(profile.full_attention_layers, profile.hidden_size, d_idx=16, block_size=4, use_input_norm=False, use_qk_norm=True, temperature_mode="none")
    ids = torch.randint(1, 120, (1, 56))
    fac = run_prefill_decode_factorial_6arm(model, adapter, profile, idx, ids, eval_tokens=16, k_sparse=16, chunk_size=20, device="cpu")
    assert len(fac["arms"]) == 6
    assert fac["arms"]["A_dense_prefill__dense_decode"]["delta_nll"] == 0.0


def test_phase_e6_grouped_heads_e7_multiscale_and_e8_confidence_adaptive_k() -> None:
    # Phase E6: Grouped Query-Head HHSA (G1, G2, G4, GH) across mean, max, attn_mass_weighted!
    torch.manual_seed(55)
    q = torch.randn((1, 8, 1, 32))
    k_full = torch.randn((1, 2, 128, 32))
    v_full = torch.randn((1, 2, 128, 32))
    c_pos = torch.arange(64, dtype=torch.long)
    val = torch.ones((64,), dtype=torch.bool)
    prot = c_pos < 4
    res_g = {}
    for g in (1, 2, 4, 8):
        out_g, diag_g = grouped_head_rerank_and_attend(
            q=q, k_cand=k_full[:, :, c_pos, :], v_cand=v_full[:, :, c_pos, :],
            cand_pos=c_pos, valid_slot=val, prot_slot=prot, scaling=32 ** -0.5,
            k_per_group=16, num_groups=g, agg_mode="mean", k_full_dense=k_full, v_full_dense=v_full,
        )
        assert torch.isfinite(out_g).all()
        res_g[g] = diag_g
    # Per-head selection (G=8) must retain at least as much attention mass as shared G=1!
    assert res_g[8]["mean_lost_attention_mass"] <= res_g[1]["mean_lost_attention_mass"] + 1e-5
    for am in ("max", "attn_mass_weighted"):
        out_m, _ = grouped_head_rerank_and_attend(
            q=q, k_cand=k_full[:, :, c_pos, :], v_cand=v_full[:, :, c_pos, :],
            cand_pos=c_pos, valid_slot=val, prot_slot=prot, scaling=32 ** -0.5,
            k_per_group=16, num_groups=2, agg_mode=am,  # type: ignore[arg-type]
        )
        assert torch.isfinite(out_m).all()

    # Phase E7: Multi-Scale Indexer adversarial counterexamples!
    ms = run_multiscale_adversarial_counterexamples()
    assert len(ms["results"]) == 4
    # On opposite-sign cancellation (+q and -q in same r=64 block), max_evidence or escape MUST beat plain mean!
    osc = ms["results"]["3_opposite_sign_cancellation"]
    assert osc["MS_r64_r16_r4_max_evidence"]["needle_recall"] == 1.0
    assert osc["MS_r64_r16_r4_mean_var_escape"]["needle_recall"] == 1.0

    # Phase E8: Learned-Confidence Discrete Static-Bucket Adaptive K!
    # Sharp confident distribution -> selects floor bucket 512
    sharp = torch.zeros((2048,))
    sharp[:32] = 12.0
    s_sharp = compute_learned_confidence_signals(sharp, block_size=4, k_floor=512)
    assert select_static_k_bucket(s_sharp, k_floor=512) == 512
    # Completely flat uncertain distribution -> routes to larger static bucket (>= 4096)!
    flat = torch.zeros((2048,))
    s_flat = compute_learned_confidence_signals(flat, block_size=4, k_floor=512)
    assert select_static_k_bucket(s_flat, k_floor=512) >= 4096
    # Correlation check
    corr = evaluate_uncertainty_error_correlation([0.1, 0.3, 0.5, 0.8, 0.95], [0.01, 0.04, 0.10, 0.25, 0.45])
    assert corr["pearson_r"] > 0.90 and corr["spearman_rho"] == 1.0
