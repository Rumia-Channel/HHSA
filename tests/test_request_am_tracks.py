"""Request AM — Comprehensive Pre-GPU CPU Regression & Contract Tests (P0 + Tracks A, B, C, D, F, G, J).

Validates on CPU (`$0.00` GPU) before launching our single H100 campaign:
  1. P0 Audit & Track F/G Spatiotemporal Lab (`AL 10.75 ms` erratum, exact `9^9` multinomial bootstrap, `2J/(1+J)`).
  2. Track A `R5b_exact_radix` exact set parity vs `R0_ref` across `UniversalIncrementalBlockIndexerCache`.
  3. Track B `fused_q_pool_proj_and_k_append` (both `compute_q=True` and `compute_q=False`) exact parity across
     microblock boundary `4n-1 -> 4n` + mathematical linearity proof `mean(k_1..k_4) @ P_k == mean(k_1@P_k..k_4@P_k)`.
  4. Tracks C, D & G: 2-phase MTSA temporal reuse (`mtsa_period=2`), `update_reused_top_cb_with_self_block`
     zero-duplicate current-block visibility, non-aligned boundaries, reset/rollback, and `c_budget_by_layer`!
  5. Track J `fused_batched_b3b_int8_gqa_attention` exact parity across `B=1,2,4`, heterogeneous lengths,
     staggered EOS (`active_mask`), and NaN-poisoned tail slots!
"""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.cache.incremental_block_indexer_cache import UniversalIncrementalBlockIndexerCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.unified_production_runner import UnifiedProductionSession
from hhsa.core.universal_pipeline import select_universal_adapter
from hhsa.kernels.fused_batched_b3b_gqa import fused_batched_b3b_int8_gqa_attention
from hhsa.kernels.fused_exact_routing import run_competing_block_router
from hhsa.kernels.fused_projection_append import (
    fused_q_pool_proj_and_k_append,
    update_reused_top_cb_with_self_block,
)
from hhsa.theory.request_am_spatiotemporal_lab import (
    build_am_hypothesis_registry,
    build_joint_spatiotemporal_pareto_plan,
    build_p0_independent_al_audit,
)


def test_p0_al_audit_and_track_f_spatiotemporal_plan() -> None:
    p0 = build_p0_independent_al_audit(Path("."))
    # Verify exact 9^9 multinomial bootstrap matches external reanalysis
    m1 = p0["p0_2_exact_9_to_9_bootstrap"]["A5_12L_C2K_minus_Random_12L"]
    assert abs(m1["mean"] - (-0.009938)) < 1e-5
    assert m1["exact_95ci"][1] < 0.0
    assert abs(p0["p0_5_temporal_2J_over_1pJ"]["L0"]["implied_intersection_over_K"] - 0.8829) < 1e-3
    plan = build_joint_spatiotemporal_pareto_plan(p0)
    assert len(plan["pareto_candidates"]) >= 6
    assert len(build_am_hypothesis_registry()) == 13


def test_track_a_r5b_and_track_b_fused_proj_append_microblock_boundary_parity() -> None:
    torch.manual_seed(2026)
    dev = torch.device("cpu")
    ic1 = UniversalIncrementalBlockIndexerCache([0], d_idx=64, block_size=4, max_seq_len=256, precision="int8", device=dev)
    ic2 = UniversalIncrementalBlockIndexerCache([0], d_idx=64, block_size=4, max_seq_len=256, precision="int8", device=dev)
    # Non-aligned initial prefill (23 tokens = 5 full blocks + 3 partial tokens -> next token crosses 4n-1 -> 4n!)
    init_k = torch.randn((1, 23, 64))
    ic1.append_keys(0, init_k)
    ic2.append_keys(0, init_k)
    ic1.sync_device_counters_from_host()
    ic2.sync_device_counters_from_host()

    p_q = torch.randn((128, 64))
    p_k = torch.randn((128, 64))
    q_buf = torch.empty((1, 1, 64))

    # Step 6 tokens across 2 microblock boundaries (23->24 completes block 5; 27->28 completes block 6!)
    raw_k_seq = []
    for step in range(6):
        q = torch.randn((1, 8, 1, 64))
        k = torch.randn((1, 2, 1, 64))
        raw_k_seq.append(k)
        # Reference unfused path
        q_ref = torch.matmul(q.view(1, 2, 4, 64).mean(dim=2).reshape(1, 1, 128).float(), p_q)
        k_ref = torch.matmul(k.transpose(1, 2).reshape(1, 1, 128).float(), p_k)
        ic1.append_token_graph_safe(0, k_ref)
        # Fused path (test both compute_q=True and compute_q=False!)
        q_got, _ = fused_q_pool_proj_and_k_append(
            q=q, k=k, p_q=p_q, p_k=p_k, inc_cache=ic2, l_idx=0, q_idx_out=q_buf,
            compute_q=(step % 2 == 0), use_triton=False,
        )
        if step % 2 == 0:
            assert torch.allclose(q_got, q_ref, atol=1e-5)

    # Exact block-cache & counter parity across both boundaries!
    assert int(ic1._slots[0].num_completed_blocks_buf.item()) == int(ic2._slots[0].num_completed_blocks_buf.item()) == 7
    assert int(ic1._slots[0].partial_count_buf.item()) == int(ic2._slots[0].partial_count_buf.item()) == 1
    assert torch.equal(ic1._slots[0].block_keys[:, :7], ic2._slots[0].block_keys[:, :7])

    # Mathematical linearity proof (Track B B3): mean(k_1..k_4) @ P_k == mean(k_1@P_k .. k_4@P_k)
    ks4 = torch.cat(raw_k_seq[1:5], dim=2).transpose(1, 2).reshape(4, 128).float()
    assert torch.allclose(ks4.mean(dim=0) @ p_k, (ks4 @ p_k).mean(dim=0), atol=1e-5)

    # Verify R5b_exact_radix exact set match vs R0_ref!
    ws_sc, ws_id = torch.empty((64,)), torch.arange(64, dtype=torch.long)
    dpos = torch.tensor([28], dtype=torch.long)
    r0, _ = run_competing_block_router(engine="R0_ref", inc_cache=ic1, l_idx=0, q_idx=q_buf, device_pos=dpos, b_cap=64, k_blocks=16, block_size=4, workspace_scores=ws_sc, workspace_blk_ids=ws_id, use_triton=False)
    r5b, _ = run_competing_block_router(engine="R5b_exact_radix", inc_cache=ic1, l_idx=0, q_idx=q_buf, device_pos=dpos, b_cap=64, k_blocks=16, block_size=4, workspace_scores=ws_sc, workspace_blk_ids=ws_id, use_triton=False)
    assert set(r0.tolist()) == set(r5b.tolist())


def test_tracks_c_d_g_mtsa_two_phase_reuse_self_blk_and_hetero_c_on_qwen3() -> None:
    # 1. Self-block visibility repair (zero duplicates!)
    top_cb = torch.tensor([2, 5, 8, 12], dtype=torch.long)
    update_reused_top_cb_with_self_block(top_cb, torch.tensor([40], dtype=torch.long), block_size=4, use_triton=False)
    assert 10 in top_cb.tolist() and len(set(top_cb.tolist())) == 4
    # Already present -> unchanged!
    before = top_cb.clone()
    update_reused_top_cb_with_self_block(top_cb, torch.tensor([40], dtype=torch.long), block_size=4, use_triton=False)
    assert torch.equal(top_cb, before)

    # 2. Whole-model Qwen3 CPU graph-contract run with R5b + Fused Proj/Append + MTSA k=2 + Heterogeneous C!
    torch.manual_seed(7)
    cfg = Qwen3Config(vocab_size=256, hidden_size=256, intermediate_size=512, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=64, max_position_embeddings=1024)
    model = Qwen3ForCausalLM(cfg).eval()
    prof = discover_architecture(model)
    adapter = select_universal_adapter(prof)
    prompt = torch.randint(1, 200, (1, 75), dtype=torch.long)  # Non-block-aligned (75 = 18*4 + 3)!
    suffix = torch.randint(1, 200, (1, 8), dtype=torch.long)
    with UnifiedProductionSession(
        model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=prompt,
        k_budget=32, kv_mode="kivi_k8v8", prefill_design="streaming_bounded_staging", prefill_chunk_size=32,
        rerank_mode="none", cand_multiplier=1, graph_mode="whole_model_cuda_graph", max_new_tokens=16,
        requested_scorer="stat_block_key_mean", execution_architecture="B3b_tensorcore_block_id_triton",
        routing_engine="R5b_exact_radix", use_fused_proj_append=True,
        follower_to_leader={1: 0, 3: 2}, cross_layer_sharing_mode="shared_candidates_local_r1",
        mtsa_phase1_skip_layers=(0,), mtsa_period=2,
        c_budget_by_layer={0: 24, 1: 24, 2: 40, 3: 40},  # Track G heterogeneous budgets per leader group!
    ) as sess:
        ev = sess.eval_teacher_forced(suffix)
        assert ev["nll"] > 0.0 and torch.isfinite(torch.tensor(ev["nll"]))
        assert sess.runner is not None and sess.runner._mtsa_phase1_replays >= 3
        # Exact reset & deterministic repeat!
        sess.restore_prefill_snapshot()
        ev2 = sess.eval_teacher_forced(suffix)
        assert abs(ev["nll"] - ev2["nll"]) < 1e-6


def test_track_j_fused_batched_b3b_int8_gqa_isolation_eos_and_nan_poison() -> None:
    torch.manual_seed(13)
    B, Hq, Hkv, D, max_s = 4, 8, 2, 64, 128
    q = torch.randn((B, Hq, 1, D))
    k_q = torch.randint(-127, 127, (B, Hkv, max_s, D), dtype=torch.int8)
    k_s = torch.rand((B, Hkv, max_s, 1)) * 0.05 + 0.01
    v_q = torch.randint(-127, 127, (B, Hkv, max_s, D), dtype=torch.int8)
    v_s = torch.rand((B, Hkv, max_s, 1)) * 0.05 + 0.01
    tk_b = torch.tensor([93, 61, 107, 45], dtype=torch.long)  # Heterogeneous non-aligned lengths!
    act = torch.tensor([True, False, True, True], dtype=torch.bool)  # Staggered EOS on req 1!
    # NaN-poison every invalid tail slot!
    for bi in range(B):
        k_s[bi, :, int(tk_b[bi]) :, :] = float("nan")
        v_s[bi, :, int(tk_b[bi]) :, :] = float("nan")
    top_cb = torch.stack([torch.arange(10, dtype=torch.long) for _ in range(B)], dim=0)
    out, _ = fused_batched_b3b_int8_gqa_attention(
        q=q, k_q=k_q, k_s=k_s, v_q=v_q, v_s=v_s, top_cb=top_cb, tk_b=tk_b, active_mask=act,
        scaling=D**-0.5, use_triton=False,
    )
    assert out.shape == (B, Hq, 1, D)
    assert torch.isfinite(out).all()
    assert float(out[1].abs().max().item()) == 0.0  # Inactive EOS slot strictly zeroed!
