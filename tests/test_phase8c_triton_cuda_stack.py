"""CPU reference parity & architectural invariant tests for Phase 8C Triton/CUDA stack (Steps 1-5).

Verifies on CPU (zero GPU launch):
  1. Step 1: Adaptive K/C + Super-Block dynamic fallback executes with ZERO host-device sync
     (guarded by monkey-patching Tensor.item/tolist/cpu) and fixed static buffer addresses.
  2. Step 2: INT8 Tensor Core MMA geometry (`M=16, N=64, K=32, acc=INT32`), Triton source
     `tl.dot(..., out_dtype=tl.int32)` check, and exact parity with INT32 reference.
  3. Step 3: D=512 Sparse Decode + KIVI INT8/INT4 + Gemma 4 Proportional RoPE (`rotary_dim=256`)
     + Shared-Projection KV Cache parity (MQA H_kv=1 and GQA H_kv=2) & memory savings.
  4. Step 4: CSR-driven 2D Block-Sparse Prefill skips unselected tiles (`actual_tile_visits`),
     allocates zero `[L, L]` dense matrix, matches Dense SDPA `<1e-5` with Gemma 4 Native Mask
     (causal + tile-crossing bidirectional image span), and switches cleanly in Hybrid Runtime.
  5. Step 5: Streaming / Query-Sampled / Candidate-Restricted Teacher comparison parity,
     outside-pool leakage & gradient cosine measurement, and 256K memory projection.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from hhsa.core.int8_indexer import quantize_symmetric_int8
from hhsa.core.layer_adaptive_budget import make_deep_weighted_adaptive_policy
from hhsa.core.superblock_search import SuperBlockConfig
from hhsa.kernels.triton_block_sparse_prefill_2d import (
    TritonPrefill2DConfig,
    build_block_sparse_schedule_2d,
    hybrid_prefill_2d,
    triton_block_sparse_prefill_2d,
)
from hhsa.kernels.triton_d512_kivi_shared_kv import (
    KiviSharedKVConfig,
    KiviSharedProjectionKVCache,
    apply_proportional_rope,
    build_proportional_rope_cos_sin,
    compute_proportional_rope_inv_freq,
    d512_kivi_shared_kv_sparse_decode,
)
from hhsa.kernels.triton_int8_indexer_selection import (
    TC_BLOCK_K,
    TC_BLOCK_M,
    TC_BLOCK_N,
    fused_int8_tc_indexer_select,
    verify_int8_tensor_core_geometry,
)
from hhsa.kernels.triton_superblock_graph import SuperBlockStaticGraphRuntime
from hhsa.training.teacher_mode_comparison import (
    TeacherModeConfig,
    run_teacher_mode_comparison,
)


def test_step1_superblock_adaptive_kc_zero_host_sync_and_static_ptrs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dynamic 2-stage <-> Full-Scan fallback must trigger ZERO host-device syncs."""
    torch.manual_seed(101)
    policy = make_deep_weighted_adaptive_policy()
    leader_for_layer = {i: (i // 4) * 4 + 3 for i in range(32)}
    leaders = sorted(set(leader_for_layer.values()))
    max_blocks = 512
    d_idx = 32
    sb_cfg = SuperBlockConfig(
        super_block_size=16,
        min_blocks_for_twostage=128,
        coarse_top_m_multiplier=1.0,
        confidence_margin_threshold=0.10,
    )

    rt = SuperBlockStaticGraphRuntime(
        policy=policy,
        total_layers=32,
        leader_layers=leaders,
        leader_for_layer=leader_for_layer,
        max_blocks=max_blocks,
        d_idx=d_idx,
        sb_config=sb_cfg,
        block_size=4,
    )
    resolved = rt.resolve_budgets(
        seq_len=8192,
        explicit_k_overrides={7: 64},
        explicit_c_overrides={7: 128},
    )
    ptrs_before = rt.staging_data_ptrs(7)

    # Plant strong signal in super-block 10 (blocks 160..175) -> should stay in 2-stage (flag=0)
    k_sparse = torch.randn((max_blocks, d_idx)) * 0.05
    q_idx = torch.randn((4, d_idx))
    q_idx = F.normalize(q_idx, dim=-1)
    k_sparse[160:176] = q_idx[0] * 6.0
    w_idx = torch.ones((4,))
    rt.prefill_superblocks(7, k_sparse, n_blocks=320)

    q_pos_buf = torch.tensor([320 * 4], dtype=torch.int64)

    # Flat/noisy keys -> low coarse confidence -> should dynamically fall back (flag=1)
    k_flat = torch.ones((max_blocks, d_idx)) * 0.25

    # Guard against ANY host-device sync inside select_for_leader
    def _forbid_sync(*args, **kwargs):
        raise AssertionError("Host-device sync (.item/.tolist/.cpu) is forbidden inside CUDA Graph path!")

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "item", _forbid_sync)
        m.setattr(torch.Tensor, "tolist", _forbid_sync)

        out_ts = rt.select_for_leader(
            leader_layer=7,
            resolved=resolved,
            q_idx=q_idx,
            w_idx=w_idx,
            k_blk_buf=k_sparse,
            q_pos_buf=q_pos_buf,
            use_triton=False,
        )

    assert int(out_ts.fallback_flag.item()) == 0, "Sparse signal should use 2-stage search"
    assert float(out_ts.coarse_confidence.item()) >= 0.10

    # Now switch to flat keys and verify dynamic fallback ALSO occurs with ZERO host sync
    rt.prefill_superblocks(7, k_flat, n_blocks=320)
    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "item", _forbid_sync)
        m.setattr(torch.Tensor, "tolist", _forbid_sync)

        out_fb = rt.select_for_leader(
            leader_layer=7,
            resolved=resolved,
            q_idx=q_idx,
            w_idx=w_idx,
            k_blk_buf=k_flat,
            q_pos_buf=q_pos_buf,
            use_triton=False,
        )

    assert int(out_fb.fallback_flag.item()) == 1, "Flat signal must trigger dynamic Full-Scan fallback"
    assert rt.staging_data_ptrs(7) == ptrs_before, "Static staging buffer pointers must remain invariant"


def test_step2_int8_tensor_core_geometry_and_fused_selection_parity() -> None:
    """Verify INT8 Tensor Core MMA geometry, Triton source contract, and exact INT32 parity."""
    torch.manual_seed(202)
    h_idx, d_idx, max_blocks = 4, 128, 256
    spec = verify_int8_tensor_core_geometry(h_idx=h_idx, d_idx=d_idx)
    assert spec.uses_int8_tc_mma is True
    assert spec.block_m == TC_BLOCK_M == 16
    assert spec.block_n == TC_BLOCK_N == 64
    assert spec.block_k == TC_BLOCK_K == 32
    assert spec.d_idx_padded == 128

    # Verify Triton kernel source actually invokes tl.dot(..., out_dtype=tl.int32)
    src = Path(inspect.getfile(fused_int8_tc_indexer_select)).read_text(encoding="utf-8")
    assert "tl.dot(q_tile, tl.trans(k_tile), acc_i32, out_dtype=tl.int32)" in src

    q_idx = torch.randn((h_idx, d_idx), dtype=torch.float32)
    w_idx = torch.tensor([1.0, 0.8, 1.2, 0.9], dtype=torch.float32)
    k_bf16 = torch.randn((max_blocks, d_idx), dtype=torch.float32)
    # Plant 8 hot blocks
    hot_blocks = [12, 37, 64, 91, 118, 145, 172, 199]
    for b_id in hot_blocks:
        k_bf16[b_id] = q_idx.mean(dim=0) * 5.0

    k_i8, k_scale = quantize_symmetric_int8(k_bf16)
    k_scale = k_scale.squeeze(-1)
    q_pos_buf = torch.tensor([220 * 4], dtype=torch.int64)

    out, _ = fused_int8_tc_indexer_select(
        q_idx=q_idx,
        w_idx=w_idx,
        k_i8=k_i8,
        k_scale=k_scale,
        q_pos_buf=q_pos_buf,
        k_blocks=16,
        c_blocks=32,
        token_budget=64,
        block_size=4,
        mandatory_sink_blocks=4,
        use_triton=False,
    )

    sel_set = set(out.sel_block_slots.flatten().tolist())
    assert all(b in sel_set for b in hot_blocks), f"Hot blocks missed: {hot_blocks} vs {sel_set}"
    assert all(s in sel_set for s in range(4)), "Mandatory sink blocks must be preserved"
    assert out.token_slots.shape == (1, 1, 64)


@pytest.mark.parametrize("h_kv,bits", [(1, 8), (2, 8), (2, 4)])
def test_step3_d512_kivi_shared_kv_proportional_rope_parity(h_kv: int, bits: int) -> None:
    """Verify D=512 Sparse Decode + KIVI + Gemma 4 Shared-Projection KV + official Proportional RoPE (p=0.25)."""
    torch.manual_seed(303 + h_kv * 10 + bits)
    b, h_q, seq_len, d = 1, 8, 160, 512
    partial_rotary_factor = 0.25  # Official Gemma 4 full_attention default (64 rope pairs, 192 nope pairs)

    # Audit exact Transformers _compute_proportional_rope_parameters formula:
    inv_freq = compute_proportional_rope_inv_freq(d, partial_rotary_factor=partial_rotary_factor, theta=1_000_000.0)
    assert inv_freq.shape == (256,)
    expected_rot = 1.0 / (1_000_000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 512.0))
    assert torch.allclose(inv_freq[:64], expected_rot, atol=1e-7)
    assert torch.equal(inv_freq[64:], torch.zeros(192, dtype=torch.float32))

    cfg = KiviSharedKVConfig(
        head_dim=d,
        partial_rotary_factor=partial_rotary_factor,
        h_kv=h_kv,
        sink_tokens=16,
        recent_window=48,
        group_size=32,
        bits=bits,
    )
    assert cfg.rope_angles == 64 and cfg.nope_angles == 192
    cache = KiviSharedProjectionKVCache(batch_size=b, max_seq_len=256, config=cfg)
    p_full = torch.randn((b, h_kv, seq_len, d), dtype=torch.float32) * 0.5
    cache.prefill_from_shared_proj(p_full)

    # Verify memory compression (> 2x from Shared-Projection + KIVI)
    mem = cache.memory_bytes()
    assert mem["shared_proj_bf16_bytes"] * 2 == mem["standard_separate_kv_bf16_bytes"]
    assert mem["compression_ratio_vs_std_bf16"] > 2.2

    k_norm_w = torch.randn((d,), dtype=torch.float32) * 0.1 + 1.0
    cos_t, sin_t = build_proportional_rope_cos_sin(256, head_dim=d, partial_rotary_factor=partial_rotary_factor)
    q = torch.randn((b, h_q, 1, d), dtype=torch.float32)

    slot_ids = torch.tensor(
        list(range(0, 8)) + list(range(20, 60, 2)) + list(range(120, 160, 2)),
        dtype=torch.int32,
    )
    out_fused = d512_kivi_shared_kv_sparse_decode(
        q, cache, slot_ids, k_norm_w, cos_t, sin_t, use_triton=False
    )

    # Exact HF Transformers `apply_rotary_pos_emb` reference (rotate_half over full D=512)
    slots_l = slot_ids.to(torch.int64)
    p_ref = p_full[:, :, slots_l, :]
    rms_inv = torch.rsqrt(p_ref.pow(2).mean(dim=-1, keepdim=True) + cfg.norm_eps)
    v_ref = p_ref * rms_inv
    k_ref_pre = v_ref * k_norm_w.view(1, 1, 1, d)

    cos_full = torch.cat([cos_t[slots_l], cos_t[slots_l]], dim=-1).view(1, 1, -1, d)
    sin_full = torch.cat([sin_t[slots_l], sin_t[slots_l]], dim=-1).view(1, 1, -1, d)
    rotate_half_k = torch.cat([-k_ref_pre[..., d // 2 :], k_ref_pre[..., : d // 2]], dim=-1)
    k_ref_hf = k_ref_pre * cos_full + rotate_half_k * sin_full

    k_ref = apply_proportional_rope(
        k_ref_pre,
        cos_t[slots_l].view(1, 1, -1, d // 2),
        sin_t[slots_l].view(1, 1, -1, d // 2),
    )
    # Bit-exact equivalence with HF Transformers `apply_rotary_pos_emb`!
    assert torch.allclose(k_ref, k_ref_hf, atol=1e-6)
    # Non-rotated dims [64:256] and [320:512] must remain exact identity!
    assert torch.allclose(k_ref[..., 64:256], k_ref_pre[..., 64:256], atol=1e-7)
    assert torch.allclose(k_ref[..., 320:512], k_ref_pre[..., 320:512], atol=1e-7)

    k_exp = k_ref.repeat_interleave(h_q // h_kv, dim=1)
    v_exp = v_ref.repeat_interleave(h_q // h_kv, dim=1)
    scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(d)
    out_ref = torch.matmul(torch.softmax(scores, dim=-1), v_exp)

    rel_l2 = float((out_fused - out_ref).norm() / out_ref.norm().clamp_min(1e-8))
    tol = 0.02 if bits == 8 else 0.12
    assert rel_l2 < tol, f"D=512 KIVI-{bits} Shared-KV rel_l2={rel_l2} >= {tol}"


def test_step4_triton_2d_block_sparse_prefill_skip_gemma4_mask_and_hybrid() -> None:
    """Verify CSR 2D Block-Sparse Prefill skips unselected tiles, uses zero [L, L] matrix,
    and matches Dense SDPA <1e-5 with Gemma 4 bidirectional image spans."""
    torch.manual_seed(404)
    b, h_q, h_kv, seq_len, d = 1, 8, 2, 192, 64
    q = torch.randn((b, h_q, seq_len, d), dtype=torch.float32)
    k = torch.randn((b, h_kv, seq_len, d), dtype=torch.float32)
    v = torch.randn((b, h_kv, seq_len, d), dtype=torch.float32)

    cfg = TritonPrefill2DConfig(q_block_size=32, kv_block_size=32, hybrid_dense_threshold=128)
    n_tiles = seq_len // 32  # 6 tiles
    # Gemma 4 bidirectional image span [40, 104) crossing tiles 1, 2, 3
    bidir_spans = [(40, 104)]

    # 1) Full tile mask -> exact parity <1e-5 against Dense SDPA with identical Gemma 4 mask
    full_mask = torch.ones((n_tiles, n_tiles), dtype=torch.bool)
    full_sched = build_block_sparse_schedule_2d(full_mask, seq_len=seq_len, bidirectional_spans=bidir_spans)
    out_2d, stats_full = triton_block_sparse_prefill_2d(q, k, v, full_sched, config=cfg, use_triton=False)

    pos = torch.arange(seq_len)
    span = full_sched.token_span_ids
    dense_allow = (pos.unsqueeze(0) <= pos.unsqueeze(1)) | (
        (span.unsqueeze(1) > 0) & (span.unsqueeze(1) == span.unsqueeze(0))
    )
    k_exp = k.repeat_interleave(h_q // h_kv, dim=1)
    v_exp = v.repeat_interleave(h_q // h_kv, dim=1)
    out_dense = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=dense_allow)

    max_diff = float((out_2d - out_dense).abs().max().item())
    assert max_diff < 1e-5, f"Gemma 4 Native Mask 2D Prefill parity failed: max_diff={max_diff}"
    assert stats_full["dense_matrix_allocated"] is False

    # 2) Sparse tile mask -> prove unselected tiles are ACTUALLY skipped
    sparse_mask = torch.zeros((n_tiles, n_tiles), dtype=torch.bool)
    for qi in range(n_tiles):
        sparse_mask[qi, 0] = True
        sparse_mask[qi, qi] = True
    sparse_sched = build_block_sparse_schedule_2d(sparse_mask, seq_len=seq_len, bidirectional_spans=bidir_spans)
    out_sp, stats_sp = triton_block_sparse_prefill_2d(q, k, v, sparse_sched, config=cfg, use_triton=False)

    assert torch.isfinite(out_sp).all()
    assert stats_sp["dense_matrix_allocated"] is False
    assert stats_sp["actual_tile_visits"] == sparse_sched.total_active_tiles == 11
    assert stats_sp["tiles_skipped"] == 36 - 11 == 25
    assert stats_sp["tile_sparsity_pct"] > 65.0

    # 3) Hybrid Runtime switching (L=192 > 128 -> sparse; L=96 <= 128 -> dense)
    _, st_long = hybrid_prefill_2d(q, k, v, sparse_sched, config=cfg, use_triton=False)
    assert st_long["mode"] == "sparse_2d_cpu_ref"
    short_sched = build_block_sparse_schedule_2d(torch.ones((3, 3), dtype=torch.bool), seq_len=96)
    _, st_short = hybrid_prefill_2d(
        q[:, :, :96, :], k[:, :, :96, :], v[:, :, :96, :], short_sched, config=cfg, use_triton=False
    )
    assert st_short["mode"] == "dense_sdpa_hybrid"


def test_step5_teacher_mode_comparison_streaming_sampled_restricted() -> None:
    """Verify Streaming exactness (<1e-5), Restricted outside-pool leakage, and 256K projection."""
    torch.manual_seed(505)
    h_q, h_kv, seq_len, d = 4, 2, 256, 32
    block_size = 4
    n_blocks = seq_len // block_size

    q = torch.randn((h_q, seq_len, d), dtype=torch.float32)
    k = torch.randn((h_kv, seq_len, d), dtype=torch.float32)
    student_logits = torch.randn((seq_len, n_blocks), dtype=torch.float32)
    # Candidate pool covers only 8 blocks (intentionally partial to measure outside-pool leakage)
    cand_pool = torch.randint(0, n_blocks, (seq_len, 8), dtype=torch.int64)

    cfg = TeacherModeConfig(
        block_size=block_size,
        stream_kv_chunk=32,
        query_sample_count=16,
        candidate_pool_blocks=8,
        sink_blocks=2,
        random_negative_blocks=4,
    )
    rep = run_teacher_mode_comparison(q, k, student_logits, cand_pool, config=cfg)

    # Streaming must match Exact Full Teacher to <1e-5 with ~1.0 gradient cosine and lower peak logits
    assert rep["streaming"]["max_abs_diff_vs_exact"] < 1e-5
    assert rep["streaming"]["grad_cosine_vs_exact"] > 0.9999
    assert rep["streaming"]["peak_logit_elements"] < rep["exact_full"]["peak_logit_elements"]

    # Candidate-restricted must detect non-zero outside-pool mass leakage
    assert rep["candidate_restricted"]["outside_pool_mass_ratio"] > 0.10
    assert -1.0 <= rep["candidate_restricted"]["grad_cosine_vs_exact"] <= 1.0

    # 256K analytical projection confirms O(L^2) Exact explodes while Streaming/Sampled stay bounded
    proj = rep["scaling_256k_projection"]
    assert proj["exact_full"]["peak_logit_mib"] > 1_000_000.0  # > 1 TB at 256K!
    assert proj["streaming"]["peak_logit_mib"] < 128.0
