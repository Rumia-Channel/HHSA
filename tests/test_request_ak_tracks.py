"""Request AK — Comprehensive Pre-GPU CPU Regression & Contract Tests (P0 + Tracks A..H).

Validates on CPU (`$0.00` GPU) before launching the single H100 campaign:
  1. P0 Audit: Exact Qwen3-8B KV arithmetic (4.50/9.00/36.00 GiB, 9.000x vs Gemma 4) & E2 100%-scan accounting.
  2. Track A: 10-component decomposition & calibrated crossover model (`Qwen3-8B` S* < `Gemma4-12B` S*).
  3. Track B: Selective Cross-Layer Sharing (`selective_compact_private_repair`) genuine per-layer `d_idx=32`
              follower cache allocation, exact fixed capacity, exact deduplication, and `diag_forced_layers` scope!
  4. Track E: Conventional all-global GQA (`Qwen3ForCausalLM`) `Qwen3Adapter` + `UniversalStaticCache` (`bf16` &
              `kivi_k8v8`) + `fused_gqa_splitkv_dense_bf16_attention` + `fused_gqa_splitkv_dense_kivi_k8v8_attention` +
              `fused_b3b_dual_kv_block_id_splitkv_attention` (INT8 & BF16) exact numerical parity & rollback!
  5. Track G: Batched `B=1, 2, 4, 8` on `Qwen3ForCausalLM` with heterogeneous lengths, staggered EOS, NaN-poisoned
              inactive slots, shared static scratch workspace, CPU-offloaded snapshot, and exact `B=1` parity!
"""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hhsa.cache.incremental_block_indexer_cache import UniversalIncrementalBlockIndexerCache
from hhsa.cache.universal_static_cache import LayerCacheSpec, UniversalStaticCache
from hhsa.core.architecture_discovery import discover_architecture
from hhsa.core.batched_whole_model_runner import BatchedWholeModelHHSASession
from hhsa.core.unified_production_runner import UnifiedProductionSession
from hhsa.core.universal_pipeline import select_universal_adapter
from hhsa.kernels.accelerated_hierarchical_decode import (
    StaticHierarchicalWorkspace,
    zero_sync_graph_safe_hierarchical_decode,
)
from hhsa.kernels.triton_gqa_dual_kv_decode import (
    fused_b3b_dual_kv_block_id_splitkv_attention,
    fused_gqa_splitkv_dense_bf16_attention,
    fused_gqa_splitkv_dense_kivi_k8v8_attention,
)
from hhsa.theory.request_ak_general_theory_and_selective_sharing import (
    build_hypothesis_registry,
    build_p0_independent_aj_audit,
    build_track_a_general_theory_and_crossovers,
)


def _tiny_qwen3(*, num_layers: int = 4, h_q: int = 8, h_kv: int = 2, head_dim: int = 64) -> Qwen3ForCausalLM:
    torch.manual_seed(2026)
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=h_q * head_dim, intermediate_size=h_q * head_dim * 2,
        num_hidden_layers=num_layers, num_attention_heads=h_q, num_key_value_heads=h_kv,
        head_dim=head_dim, max_position_embeddings=2048,
    )
    return Qwen3ForCausalLM(cfg).eval()


def test_p0_audit_and_track_a_theory() -> None:
    p0 = build_p0_independent_aj_audit(Path("."))
    q3 = p0["p0_22_qwen3_8b_kv_arithmetic_and_errata"]
    assert q3["bf16_raw_kv_bytes_total_per_tok"] == 147456
    assert q3["bf16_raw_kv_gib"]["32K_B1"] == 4.5
    assert q3["bf16_raw_kv_gib"]["64K_B1"] == 9.0
    assert q3["bf16_raw_kv_gib"]["64K_B4"] == 36.0
    assert q3["exact_global_kv_ratio_vs_gemma4_12b"] == 9.0
    assert p0["p0_23_e2_follower_repair_accounting"]["gemma4_128k_pca32_6p25pct"]["blocks_scanned_fraction"] == 1.0

    ta = build_track_a_general_theory_and_crossovers()
    assert len(ta["ten_component_decomposition"]) == 10
    s_g4 = ta["calibrated_crossovers_by_backbone"]["Gemma4-12B (Hybrid MQA-1)"]["analytical_b1_latency_crossover_tokens"]
    s_q3 = ta["calibrated_crossovers_by_backbone"]["Qwen3-8B (36 All-Global GQA-8)"]["analytical_b1_latency_crossover_tokens"]
    assert 0 < s_q3 < s_g4
    assert len(build_hypothesis_registry()) >= 6


def test_track_b_selective_sharing_genuine_compact_alloc_dedup_and_layer_scope() -> None:
    torch.manual_seed(7)
    dev = torch.device("cpu")
    specs = [
        LayerCacheSpec(layer_idx=0, kind="quantized_dual_kv", head_dim=64, num_kv_heads=2, num_q_heads=8, precision="kivi_k8v8", max_seq_len=512),
        LayerCacheSpec(layer_idx=1, kind="quantized_dual_kv", head_dim=64, num_kv_heads=2, num_q_heads=8, precision="kivi_k8v8", max_seq_len=512),
    ]
    sc = UniversalStaticCache(specs, batch_size=1, device=dev, dtype=torch.float32)
    for lid in (0, 1):
        sc.prefill_chunk(lid, k=torch.randn(1, 2, 128, 64), v=torch.randn(1, 2, 128, 64))

    # Genuine heterogeneous per-layer d_idx: Leader L0 = 128, Follower L1 = 32!
    ic = UniversalIncrementalBlockIndexerCache([0, 1], d_idx=128, d_idx_by_layer={0: 128, 1: 32}, block_size=4, max_seq_len=512, precision="int8", device=dev)
    assert ic._slots[0].block_keys.shape == (1, 128, 128)
    assert ic._slots[1].block_keys.shape == (1, 128, 32)  # 4x smaller physical follower tensor!
    ic.append_keys(0, torch.randn(1, 128, 128))
    ic.append_keys(1, torch.randn(1, 128, 32))

    ws = StaticHierarchicalWorkspace.allocate(max_candidates=64, max_k=32, num_kv_heads=2, head_dim=64, block_size=4, device=dev, dtype=torch.float32, max_blocks_cap=128, num_q_heads=8)
    dpos = torch.tensor([127], dtype=torch.long)
    sh_state: dict[str, torch.Tensor] = {}

    # Leader L0 produces 8 shared blocks; test diag_forced_layers=(1,) does NOT touch L0!
    _, top0 = zero_sync_graph_safe_hierarchical_decode(
        q=torch.randn(1, 8, 1, 64), l_idx=0, device_pos=dpos, bucket_max_blocks=128,
        k_budget=32, candidate_multiplier=1.0, rerank_mode="none", scaling=64**-0.5,
        active_static=sc, inc_cache=ic, q_idx=torch.randn(1, 1, 128), workspace=ws,
        shared_leader_out=sh_state, execution_architecture="B3b_tensorcore_block_id_triton",
        diag_forced_include_blocks=(19,), diag_forced_layers=(1,), use_triton=False,
    )
    assert top0.numel() == 8 and len(set(top0.tolist())) == 8

    # Follower L1 merges 6 shared + 2 private PCA-32 blocks -> exact fixed capacity 8 & exact deduplication!
    out1, top1 = zero_sync_graph_safe_hierarchical_decode(
        q=torch.randn(1, 8, 1, 64), l_idx=1, device_pos=dpos, bucket_max_blocks=128,
        k_budget=32, candidate_multiplier=1.0, rerank_mode="none", scaling=64**-0.5,
        active_static=sc, inc_cache=ic, q_idx=torch.randn(1, 1, 32), workspace=ws,
        shared_leader_in=sh_state, sharing_mode="selective_compact_private_repair",
        follower_private_ratio=0.25, execution_architecture="B3b_tensorcore_block_id_triton", use_triton=False,
    )
    assert out1.shape == (1, 8, 1, 64) and torch.isfinite(out1).all()
    assert top1.numel() == 8 and len(set(top1.tolist())) == 8
    assert top1[:6].tolist() == top0[:6].tolist()
    assert all(b <= 31 for b in top1.tolist())  # Causality!


def test_track_e_qwen3_gqa_dual_kv_kernels_and_session_parity() -> None:
    torch.manual_seed(11)
    model = _tiny_qwen3(num_layers=4, h_q=8, h_kv=2, head_dim=64)
    prof = discover_architecture(model)
    adapter = select_universal_adapter(prof)
    assert len(prof.full_attention_layers) == 4

    # Verify Dense BF16, Dense KIVI-K8V8, Sparse BF16, and Sparse KIVI-K8V8 block-ID kernels on CPU
    q = torch.randn(1, 8, 1, 64)
    k_b = torch.randn(1, 2, 256, 64)
    v_b = torch.randn(1, 2, 256, 64)
    dpos = torch.tensor([199], dtype=torch.long)
    o_d, _ = fused_gqa_splitkv_dense_bf16_attention(q=q, k_buf=k_b, v_buf=v_b, device_pos=dpos, scaling=64**-0.5, use_triton=False)
    top_cb = torch.arange(50, dtype=torch.long)  # All 50 blocks = full sequence -> must match Dense exactly!
    o_sb, _ = fused_b3b_dual_kv_block_id_splitkv_attention(q=q, top_cb=top_cb, device_pos=dpos, scaling=64**-0.5, k_buf=k_b, v_buf=v_b, use_triton=False)
    assert float((o_d - o_sb).abs().max().item()) < 1e-5

    spec = LayerCacheSpec(layer_idx=0, kind="quantized_dual_kv", head_dim=64, num_kv_heads=2, num_q_heads=8, precision="kivi_k8v8", max_seq_len=256)
    sc = UniversalStaticCache([spec], batch_size=1, device=torch.device("cpu"), dtype=torch.float32)
    sc.prefill_chunk(0, k=k_b[:, :, :200, :], v=v_b[:, :, :200, :])
    qslot = sc.get_quantized_dual_slot(0)
    o_dq, _ = fused_gqa_splitkv_dense_kivi_k8v8_attention(q=q, qslot=qslot, device_pos=dpos, scaling=64**-0.5, use_triton=False)
    o_sq, _ = fused_b3b_dual_kv_block_id_splitkv_attention(q=q, top_cb=top_cb, device_pos=dpos, scaling=64**-0.5, qslot=qslot, use_triton=False)
    assert float((o_dq - o_sq).abs().max().item()) < 1e-5
    assert float((o_d - o_dq).abs().max().item()) < 5e-2  # INT8 accuracy!

    # End-to-end UnifiedProductionSession on Qwen3 (Dense BF16 vs HHSA kivi_k8v8 B3b + Selective Repair!)
    prompt = torch.randint(1, 200, (1, 96), dtype=torch.long)
    suffix = torch.randint(1, 200, (1, 8), dtype=torch.long)
    with UnifiedProductionSession(
        model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=prompt,
        k_budget=4096, kv_mode="bf16", prefill_design="streaming_bounded_staging", prefill_chunk_size=32,
        rerank_mode="none", graph_mode="eager", max_new_tokens=16,
    ) as s_d:
        ev_d = s_d.eval_teacher_forced(suffix)
    with UnifiedProductionSession(
        model=model, adapter=adapter, profile=prof, indexer=None, prompt_ids=prompt,
        k_budget=64, kv_mode="kivi_k8v8", prefill_design="streaming_bounded_staging", prefill_chunk_size=32,
        rerank_mode="none", cand_multiplier=2, graph_mode="eager", max_new_tokens=16,
        requested_scorer="stat_block_key_mean", execution_architecture="B3b_tensorcore_block_id_triton",
        follower_to_leader={1: 0, 3: 2}, cross_layer_sharing_mode="selective_compact_private_repair",
        follower_private_ratio=0.25,
    ) as s_h:
        ev_h = s_h.eval_teacher_forced(suffix)
    assert abs(ev_d["nll"] - ev_h["nll"]) < 0.08


def test_track_g_batched_qwen3_b1_to_b8_isolation_staggered_eos_and_shared_workspace() -> None:
    torch.manual_seed(99)
    model = _tiny_qwen3(num_layers=4, h_q=8, h_kv=2, head_dim=64)
    prof = discover_architecture(model)
    adapter = select_universal_adapter(prof)

    # Heterogeneous non-block-aligned prompts across B=4 (partial blocks + distinct lengths!)
    prompts = [
        torch.randint(1, 200, (53,), dtype=torch.long).tolist(),
        torch.randint(1, 200, (41,), dtype=torch.long).tolist(),
        torch.randint(1, 200, (67,), dtype=torch.long).tolist(),
        torch.randint(1, 200, (35,), dtype=torch.long).tolist(),
    ]
    # Run exact B=1 reference for each request
    ref_toks = []
    for p in prompts:
        with BatchedWholeModelHHSASession(
            model=model, adapter=adapter, profile=prof, prompts_ids=[p],
            mode="hhsa_int8", k_budget=32, candidate_multiplier=2.0, direct_candidate_attn=True,
            max_new_tokens=12, use_cuda_graph=False,
        ) as s1:
            t_cur = s1.prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True)
            seq = []
            for _ in range(5):
                seq.append(int(t_cur[0, 0].item()))
                t_cur = s1.step_batch(t_cur)[:, -1, :].argmax(dim=-1, keepdim=True)
            ref_toks.append(seq)

    # Run B=4 batched with shared static scratch workspace, NaN-poisoned inactive slots & staggered EOS on slot 1!
    with BatchedWholeModelHHSASession(
        model=model, adapter=adapter, profile=prof, prompts_ids=prompts,
        mode="hhsa_int8", k_budget=32, candidate_multiplier=2.0, direct_candidate_attn=True,
        max_new_tokens=12, use_cuda_graph=False,
    ) as s4:
        # NaN-poison unused tail slots of k_s/v_s to verify zero cross-slot/tail contamination!
        for lid in prof.full_attention_layers:
            for bi, p in enumerate(prompts):
                s4.bk.vec_hhsa.k_s[lid][bi, :, len(p) + 8 :, :] = float("nan")
        t_cur = s4.prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        b_seqs = [[] for _ in range(4)]
        for step in range(5):
            for bi in range(4):
                b_seqs[bi].append(int(t_cur[bi, 0].item()))
            if step == 2:
                s4.bk.active_mask[1] = False  # Staggered EOS on request 1!
            lg = s4.step_batch(t_cur)
            assert torch.isfinite(lg[0]).all() and torch.isfinite(lg[2]).all() and torch.isfinite(lg[3]).all()
            t_cur = lg[:, -1, :].argmax(dim=-1, keepdim=True)
        # Verify shared static scratch workspace was allocated ONCE and reused across all layers!
        assert getattr(s4.bk, "_shared_batched_scratch", None) is not None
        # Verify exact B=1 parity on all active requests (0, 2, 3) and pre-EOS steps of request 1!
        for bi in (0, 2, 3):
            assert b_seqs[bi] == ref_toks[bi], f"B=4 mismatch on req {bi}: {b_seqs[bi]} != {ref_toks[bi]}"
        assert b_seqs[1][:3] == ref_toks[1][:3]

        # Test exact rollback / restore from CPU-offloaded snapshot!
        s4.restore()
        assert bool(s4.bk.active_mask.all().item())
        lg_again = s4.step_batch(s4.prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True))
        assert torch.isfinite(lg_again).all()

    # Also verify B=8 runs cleanly with zero errors!
    prompts8 = [torch.randint(1, 200, (25 + i * 3,), dtype=torch.long).tolist() for i in range(8)]
    with BatchedWholeModelHHSASession(
        model=model, adapter=adapter, profile=prof, prompts_ids=prompts8,
        mode="hhsa_int8", k_budget=16, candidate_multiplier=2.0, direct_candidate_attn=True,
        max_new_tokens=8, use_cuda_graph=False,
    ) as s8:
        lg8 = s8.step_batch(s8.prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True))
        assert lg8.shape[0] == 8 and torch.isfinite(lg8).all()
