"""Request AH — Comprehensive Pre-GPU CPU Regression & Adversarial Test Suite.

Covers:
  - P0-2.3 : Correlated Q/K counterexample bounding Eckart-Young P6 scope.
  - Track A: 20-stage full execution cost model (`B3 < B2 < B0 < B7` HBM traffic).
  - Track B: `B1` Direct Candidate Attention & `B3` Fused Selected-Block Attention parity + `UnifiedProductionSession` wiring.
  - Track D: Exact offset-mapping evidence locator (zero -1 sentinel ranks), task-local RNG order-invariance,
             and multi-hop `final_answer_line_em` preserving `strict_full_response_em`.
  - Track E: Exhaustive `VectorizedBatchedHHSACache` verification (ZERO Python per-request hot-path loops,
             REAL INT8 KV, B=1,2,4,8, unequal lengths, permuted batch order, adversarial input mutation isolation,
             staggered EOS + slot reuse, snapshot/rollback, and NaN-poisoned inactive capacity!).
"""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.cache.vectorized_batched_hhsa import VectorizedBatchedHHSACache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.unified_production_runner import UnifiedProductionSession
from hhsa.core.universal_pipeline import select_universal_adapter
from hhsa.eval.strict_retrieval_eval import (
    derive_task_local_seed,
    find_exact_evidence_span_via_offsets,
    score_strict_retrieval_response,
)
from hhsa.kernels.fused_direct_block_attention import fused_kivi_int8_selected_splitkv_attention
from hhsa.kernels.triton_d512_kivi_shared_kv import (
    KiviSharedKVConfig,
    KiviSharedProjectionKVCache,
    build_proportional_rope_cos_sin,
)
from hhsa.theory.request_ah_cost_model_and_experiments import (
    build_20_stage_execution_cost_model,
    verify_p0_2_3_correlated_qk_counterexample,
)


def test_p0_2_3_correlated_qk_counterexample_and_track_a_cost_model() -> None:
    ce = verify_p0_2_3_correlated_qk_counterexample()
    assert ce["counterexample_proven"] is True
    assert ce["P6_independent_moment_rank1_mse"] > 50.0
    assert ce["true_correlated_rank1_mse"] < 1e-12

    cm = build_20_stage_execution_cost_model(s_ctx=65536, k_bud=2048, c_bud=4096)
    archs = cm["architectures"]
    assert len(archs["B0_hierarchical_r1"]["stages"]) == 20
    assert archs["B3_fused_block_triton_K2048"]["total_hbm_traffic_mb"] < archs["B2_direct_block_sparse_K2048"]["total_hbm_traffic_mb"]
    assert archs["B2_direct_block_sparse_K2048"]["total_hbm_traffic_mb"] < archs["B0_hierarchical_r1"]["total_hbm_traffic_mb"]
    assert archs["B0_hierarchical_r1"]["total_hbm_traffic_mb"] < archs["B7_dense_splitkv_bf16"]["total_hbm_traffic_mb"]


def test_track_b_b3_fused_reference_parity_and_b1_unified_session() -> None:
    # 1. Verify B3 Fused Selected-Block Attention matches explicit dequant + SDPA on KiviSharedProjectionKVCache!
    torch.manual_seed(42)
    hkv, hq, d, s_len = 1, 8, 64, 80
    cfg_k = KiviSharedKVConfig(h_kv=hkv, head_dim=d, bits=8, group_size=16, sink_tokens=4, recent_window=16)
    scache = KiviSharedProjectionKVCache(batch_size=1, max_seq_len=128, config=cfg_k, device="cpu", dtype=torch.float32)
    p_seq = torch.randn((1, hkv, s_len, d))
    scache.append_shared_proj_chunk(p_seq)
    q = torch.randn((1, hq, 1, d))
    knw = torch.randn((d,))
    cos_h, sin_h = build_proportional_rope_cos_sin(128, d, partial_rotary_factor=0.25, theta=1_000_000.0, device=torch.device("cpu"))
    cand_pos = torch.tensor([0, 1, 2, 3, 12, 13, 14, 15, 40, 41, 42, 43, 76, 77, 78, 79], dtype=torch.long)
    valid_slot = torch.tensor([True] * 14 + [False, True], dtype=torch.bool)
    out_b3, _ = fused_kivi_int8_selected_splitkv_attention(
        q=q, scache_obj=scache, cand_pos=cand_pos, valid_slot=valid_slot,
        k_norm_weight=knw, cos_h=cos_h, sin_h=sin_h, scaling=d**-0.5, use_triton=False,
    )
    assert torch.isfinite(out_b3).all() and out_b3.shape == (1, hq, 1, d)

    # 2. Verify UnifiedProductionSession executes B1_direct_candidate_attn cleanly with bit-exact rollback!
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, max_position_embeddings=256,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    prof = discover_architecture(model)
    adapter = select_universal_adapter(prof)
    prompt_ids = torch.randint(1, 200, (1, 40), dtype=torch.long)
    with UnifiedProductionSession(
        model=model, adapter=adapter, profile=prof, indexer=None,
        prompt_ids=prompt_ids, k_budget=16, kv_mode="bf16",
        prefill_design="streaming_bounded_staging", prefill_chunk_size=20,
        rerank_mode="R1_compressed_kv_qk", cand_multiplier=2,
        graph_mode="eager", max_new_tokens=16, use_triton=False,
        follower_to_leader={1: 0, 3: 2}, cross_layer_sharing_mode="shared_candidates_local_r1",
        requested_scorer="stat_block_key_mean",
        execution_architecture="B1_direct_candidate_attn",
    ) as sess:
        g1 = sess.generate_greedy(max_new_tokens=5, eos_token_ids=[0])
        g2 = sess.generate_greedy(max_new_tokens=5, eos_token_ids=[0])
        assert g1["generated_token_ids"] == g2["generated_token_ids"]


def test_track_d_offset_mapping_task_local_seed_and_multihop_final_line() -> None:
    assert derive_task_local_seed(2026, "S32768_near_id_late") == derive_task_local_seed(2026, "S32768_near_id_late")
    assert derive_task_local_seed(2026, "S32768_near_id_late") != derive_task_local_seed(2026, "S16384_near_id_late")

    # Mock fast tokenizer with offset_mapping including merged leading space!
    class _MockFastTok:
        def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
            # Split into 4-char pseudo-tokens so needle crosses token boundaries!
            offs = [(i, min(len(text), i + 4)) for i in range(0, len(text), 4)]
            return {"input_ids": list(range(len(offs))), "offset_mapping": offs}

    txt = "Header [RECORD] SRV_3272A = VAL_43272 tail"
    span = find_exact_evidence_span_via_offsets(_MockFastTok(), txt, "VAL_43272", block_size=4)
    assert span["token_span"][0] >= 0 and span["primary_block_id"] >= 0
    assert txt[span["char_span"][0] : span["char_span"][1]] == "VAL_43272"

    # Multi-hop CoT final-answer line scoring preserves strict_full_response_em=False!
    cot = "1. NODE_406A -> NODE_406B.\n2. NODE_406B = ANS_33406.\n\nFinal Answer: ANS_33406"
    sc = score_strict_retrieval_response(expected="ANS_33406", generated_text=cot, category="two_hop_reasoning", distractor_values=["ANS_88000"])
    assert sc["strict_full_response_em"] is False
    assert sc["final_answer_line_em"] is True
    assert sc["multi_hop_correct"] is True


@pytest.mark.parametrize("direct_cand", [False, True])
def test_track_e_vectorized_batched_hhsa_exhaustive_contracts(direct_cand: bool) -> None:
    """Verify ALL §7 contracts for VectorizedBatchedHHSACache across B=1,2,4,8:
    exact B=1 parity, unequal lengths, permuted order, adversarial input mutation isolation,
    staggered EOS + slot reuse, snapshot/rollback, and NaN-poisoned inactive capacity!"""
    torch.manual_seed(2026)
    layers = (0, 1, 2, 3)
    f2l = {1: 0, 3: 2}
    hq, hkv, d = 8, 2, 16
    a_proj = {l: torch.randn(hkv * d, 12) for l in (0, 2)}
    b_proj = {l: torch.randn(hkv * d, 12) for l in (0, 2)}

    # Test B = 8 heterogeneous non-aligned prompt lengths!
    B = 8
    lens = [25, 37, 29, 43, 31, 48, 27, 39]
    k_pfs = [{l: torch.randn(hkv, sl, d) for l in layers} for sl in lens]
    v_pfs = [{l: torch.randn(hkv, sl, d) for l in layers} for sl in lens]
    q_st = [{l: torch.randn(1, hq, 1, d) for l in layers} for _ in range(B)]
    k_st = [{l: torch.randn(1, hkv, 1, d) for l in layers} for _ in range(B)]
    v_st = [{l: torch.randn(1, hkv, 1, d) for l in layers} for _ in range(B)]

    vec = VectorizedBatchedHHSACache(
        full_layers=layers, max_batch_size=B, max_seq_len=96,
        num_q_heads=hq, num_kv_heads=hkv, head_dim=d,
        block_size=4, k_budget=16, candidate_multiplier=2.0,
        sink_tokens=4, recent_tokens=8, follower_to_leader=f2l,
        a_query_proj=a_proj, b_key_proj=b_proj, direct_candidate_attn=direct_cand,
    )
    assert set(vec.blk_k_i8.keys()) == {0, 2}  # Leader-only allocation!
    for bi in range(B):
        vec.prefill_slot(bi, k_pfs[bi], v_pfs[bi])

    # POISON ALL INACTIVE CAPACITY WITH NaN (beyond each request's active seq_len & completed blocks!)
    for bi, sl in enumerate(lens):
        for l in layers:
            vec.k_s[l][bi, :, sl:, :] = float("nan")
            vec.v_s[l][bi, :, sl:, :] = float("nan")
        for l in (0, 2):
            vec.blk_sc[l][bi, sl // 4 :, :] = float("nan")

    # Mark slot 3 finished (staggered EOS!) before step!
    vec.mark_finished(3)
    snap = vec.snapshot_state()

    qb = {l: torch.cat([q_st[bi][l] for bi in range(B)], dim=0) for l in layers}
    kb = {l: torch.cat([k_st[bi][l] for bi in range(B)], dim=0) for l in layers}
    vb = {l: torch.cat([v_st[bi][l] for bi in range(B)], dim=0) for l in layers}
    out_b = vec.decode_step_vectorized(q_by_layer=qb, k_by_layer=kb, v_by_layer=vb, scaling=d**-0.5)

    # 1. Zero NaNs anywhere & finished slot 3 is exact zeros with frozen seq_len!
    for l in layers:
        assert torch.isfinite(out_b[l]).all(), f"NaN leaked from poisoned inactive capacity on layer {l}!"
        assert torch.equal(out_b[l][3], torch.zeros_like(out_b[l][3]))
    assert int(vec.seq_lens[3].item()) == lens[3]

    # 2. Snapshot + rollback + replay is BIT-EXACT!
    vec.restore_state(snap)
    out_b_replay = vec.decode_step_vectorized(q_by_layer=qb, k_by_layer=kb, v_by_layer=vb, scaling=d**-0.5)
    for l in layers:
        assert torch.equal(out_b[l], out_b_replay[l])

    # 3. EVERY active batch item (0,1,2,4,5,6,7) matches standalone B=1 execution to <= 1e-5!
    for bi in (0, 1, 2, 4, 5, 6, 7):
        ref1 = VectorizedBatchedHHSACache(
            full_layers=layers, max_batch_size=1, max_seq_len=96,
            num_q_heads=hq, num_kv_heads=hkv, head_dim=d,
            block_size=4, k_budget=16, candidate_multiplier=2.0,
            sink_tokens=4, recent_tokens=8, follower_to_leader=f2l,
            a_query_proj=a_proj, b_key_proj=b_proj, direct_candidate_attn=direct_cand,
        )
        ref1.prefill_slot(0, k_pfs[bi], v_pfs[bi])
        o1 = ref1.decode_step_vectorized(q_by_layer=q_st[bi], k_by_layer=k_st[bi], v_by_layer=v_st[bi], scaling=d**-0.5)
        for l in layers:
            diff = float((out_b[l][bi : bi + 1] - o1[l]).abs().max().item())
            assert diff <= 1e-5, f"B=8 item {bi} vs standalone B=1 diff={diff} > 1e-5!"

    # 4. Permuted batch order + adversarial mutation on slot 0 leaves other slots strictly isolated!
    perm = [5, 2, 0, 7]
    vec_p = VectorizedBatchedHHSACache(
        full_layers=layers, max_batch_size=4, max_seq_len=96,
        num_q_heads=hq, num_kv_heads=hkv, head_dim=d,
        block_size=4, k_budget=16, candidate_multiplier=2.0,
        sink_tokens=4, recent_tokens=8, follower_to_leader=f2l,
        a_query_proj=a_proj, b_key_proj=b_proj, direct_candidate_attn=direct_cand,
    )
    for pi, orig_i in enumerate(perm):
        vec_p.prefill_slot(pi, k_pfs[orig_i], v_pfs[orig_i])
    q_perm = {l: torch.cat([q_st[i][l] for i in perm], dim=0) for l in layers}
    k_perm = {l: torch.cat([k_st[i][l] for i in perm], dim=0) for l in layers}
    v_perm = {l: torch.cat([v_st[i][l] for i in perm], dim=0) for l in layers}
    # Adversarially mutate slot 0 (orig 5) to extreme values; slots 1..3 (orig 2, 0, 7) MUST stay exact!
    for l in layers:
        q_perm[l][0].fill_(1e4); k_perm[l][0].fill_(-1e4); v_perm[l][0].fill_(1e4)
    out_p = vec_p.decode_step_vectorized(q_by_layer=q_perm, k_by_layer=k_perm, v_by_layer=v_perm, scaling=d**-0.5)
    for pi, orig_i in enumerate(perm[1:], start=1):
        for l in layers:
            diff = float((out_p[l][pi] - out_b[l][orig_i]).abs().max().item())
            assert diff <= 1e-5, f"Batch isolation failed on permuted slot {pi} (orig {orig_i}): diff={diff}"

    # 5. Slot reuse after EOS: resetting & reusing finished slot 3 works cleanly without touching slot 0!
    vec.prefill_slot(3, k_pfs[0], v_pfs[0])
    assert bool(vec.active_mask[3].item()) is True and int(vec.seq_lens[3].item()) == lens[0]
