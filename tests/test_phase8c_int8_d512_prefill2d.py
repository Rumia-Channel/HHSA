"""CPU unit tests for Phase 8C Steps 3-5:
  - Step 3: INT8 Indexer (PTQ recall, INT32 accumulation, STE QAT gradient flow, ~48% cache savings)
  - Step 4: D=512 Sparse Attention Decode (MQA H_kv=1 & GQA H_kv=2) & Gemma 4 Shared-Projection KV parity
  - Step 5: 2D Block-Sparse Prefill (Online Softmax parity with Dense SDPA, bidirectional image spans, Hybrid switch).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from hhsa.core.indexer import IndexerRMSNorm, apply_rope_from_positions, rms_normalize_no_weight
from hhsa.core.int8_indexer import (
    StaticInt8IndexerKVCache,
    evaluate_int8_ptq_vs_bf16,
    fake_quantize_int8_ste,
)
from hhsa.kernels.block_sparse_prefill_2d import (
    BlockSparsePrefill2DConfig,
    block_sparse_prefill_2d,
    build_causal_and_bidirectional_mask,
)
from hhsa.kernels.d512_sparse_and_shared_kv import (
    SharedProjectionKVCache,
    d512_sparse_decode_attention,
)


def test_step3_int8_indexer_ptq_recall_memory_and_qat_ste_grad() -> None:
    """Verify INT8 PTQ maintains high Top-K/Top-C recall, cuts cache ~48%, and STE passes gradients."""
    torch.manual_seed(7)
    n_blks = 2048
    d = 128
    hq = 4
    q_idx = torch.randn((1, hq, 1, d), dtype=torch.bfloat16)
    k_blks = torch.randn((1, 1, n_blks, d), dtype=torch.bfloat16)
    # Inject strong signal blocks so Top-K is well-separated
    k_blks[:, :, :32, :] += 2.5 * q_idx.mean(dim=1, keepdim=True)
    w_idx = torch.ones((1, hq, 1), dtype=torch.bfloat16)

    diag = evaluate_int8_ptq_vs_bf16(q_idx, k_blks, w_idx, k_sel=64, c_sel=256)
    assert diag["topk_recall_vs_bf16"] >= 0.90
    assert diag["topc_recall_vs_bf16"] >= 0.90
    assert diag["memory_reduction_pct"] > 45.0  # int8 + fp32 scale vs bf16 => ~48.4%

    # In-place decode update address invariance
    cache = StaticInt8IndexerKVCache(
        active_layers=(0,), max_blocks=64, num_k_heads=1, head_dim=d, device=torch.device("cpu")
    )
    ptr_q = cache.q_keys(0).data_ptr()
    ptr_s = cache.scales(0).data_ptr()
    cache.decode_update_inplace(0, k_blks[:, :, :1, :], torch.tensor([5], dtype=torch.long))
    assert cache.q_keys(0).data_ptr() == ptr_q
    assert cache.scales(0).data_ptr() == ptr_s

    # STE gradient flow check for Indexer-only QAT
    x = torch.randn((1, 4, 16), dtype=torch.float32, requires_grad=True)
    y = fake_quantize_int8_ste(x)
    loss = (y ** 2).sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and (x.grad.abs().sum().item() > 0)


def test_step4_d512_sparse_decode_and_shared_projection_kv_parity() -> None:
    """Verify D=512 MQA/GQA sparse decode and Gemma 4 Shared-Projection KV exact parity vs Dual-Buffer."""
    torch.manual_seed(11)
    d = 512
    seq_len = 64
    k_sel = 16
    rope_theta = 1_000_000.0
    partial_factor = 0.25
    rotary_dim = int(d * partial_factor)  # 128

    for hq, hkv in ((16, 1), (16, 2)):  # Gemma 4 12B (MQA) & 26B A4B (GQA)
        q = torch.randn((1, hq, 1, d), dtype=torch.float32)
        p_shared = torch.randn((1, hkv, seq_len, d), dtype=torch.float32)
        k_norm = IndexerRMSNorm(d, eps=1e-6).to(dtype=torch.float32)
        with torch.no_grad():
            k_norm.weight.uniform_(0.8, 1.2)

        # Standard Dual-Buffer Gemma 4 reference (K = RoPE(k_norm(p)), V = v_norm_no_scale(p))
        pos = torch.arange(seq_len, dtype=torch.long).view(1, seq_len)
        k_dual = apply_rope_from_positions(k_norm(p_shared), pos, rope_theta, rotary_dim=rotary_dim)
        v_dual = rms_normalize_no_weight(p_shared, eps=1e-6)

        sel_slots = torch.tensor([[[0, 3, 7, 12, 15, 22, 31, 40, 44, 51, 55, 60, 61, 62, 63, -1]]], dtype=torch.int32)
        out_dual = d512_sparse_decode_attention(q, k_dual, v_dual, sel_slots)

        # Shared-Projection BF16/FP32 single-buffer cache
        sp_cache = SharedProjectionKVCache(
            max_cache_len=seq_len,
            num_kv_heads=hkv,
            head_dim=d,
            rope_theta=rope_theta,
            partial_rotary_factor=partial_factor,
            quantize_int8=False,
            dtype=torch.float32,
        )
        sp_cache.write_positions(p_shared, torch.arange(seq_len, dtype=torch.long))
        out_sp = sp_cache.sparse_decode(q, sel_slots, k_norm=k_norm)
        max_diff = float((out_dual - out_sp).abs().max().item())
        assert max_diff < 1e-5, f"D=512 Shared-Projection parity failed: max_diff={max_diff}"

        # Shared-Projection INT8 cache: ~74.6% reduction vs Dual BF16 & close numerical output
        sp_i8 = SharedProjectionKVCache(
            max_cache_len=seq_len,
            num_kv_heads=hkv,
            head_dim=d,
            rope_theta=rope_theta,
            partial_rotary_factor=partial_factor,
            quantize_int8=True,
            dtype=torch.float32,
        )
        sp_i8.write_positions(p_shared, torch.arange(seq_len, dtype=torch.long))
        out_i8 = sp_i8.sparse_decode(q, sel_slots, k_norm=k_norm)
        assert float((out_dual - out_i8).abs().mean().item()) < 0.02
        mem_cmp = sp_i8.memory_comparison_vs_dual_bf16()
        assert mem_cmp["memory_reduction_pct"] > 74.0


def test_step5_block_sparse_prefill_2d_parity_bidirectional_and_hybrid() -> None:
    """Verify 2D Block-Sparse Prefill exact parity with Dense SDPA (causal + bidirectional image span)
    and Hybrid Runtime dense/sparse switching."""
    torch.manual_seed(19)
    b, hq, hkv, seq_len, d = 1, 8, 2, 160, 64
    q = torch.randn((b, hq, seq_len, d), dtype=torch.float32)
    k = torch.randn((b, hkv, seq_len, d), dtype=torch.float32)
    v = torch.randn((b, hkv, seq_len, d), dtype=torch.float32)

    cfg = BlockSparsePrefill2DConfig(q_block_size=32, kv_block_size=32, hybrid_dense_threshold=16384)
    assert cfg.should_use_dense_prefill(8192) is True
    assert cfg.should_use_dense_prefill(65536) is False

    # Include a Gemma 4-style bidirectional image span [40, 88) crossing tile boundaries!
    bidir_spans = [(40, 88)]
    n_tiles = (seq_len + 31) // 32
    full_block_mask = torch.ones((n_tiles, n_tiles), dtype=torch.bool)

    out_2d, stats_full = block_sparse_prefill_2d(
        q, k, v, full_block_mask, config=cfg, bidirectional_spans=bidir_spans
    )

    # Dense exact reference with the identical causal + bidirectional mask
    pos = torch.arange(seq_len, dtype=torch.long)
    full_elem_mask = build_causal_and_bidirectional_mask(pos, pos, bidir_spans)
    k_exp = k.repeat_interleave(hq // hkv, dim=1)
    v_exp = v.repeat_interleave(hq // hkv, dim=1)
    scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(d)
    scores = scores.masked_fill(~full_elem_mask.view(1, 1, seq_len, seq_len), float("-inf"))
    out_ref = torch.matmul(F.softmax(scores, dim=-1), v_exp)

    max_diff = float((out_2d - out_ref).abs().max().item())
    assert max_diff < 1e-5, f"2D Block-Sparse Prefill parity failed: max_diff={max_diff}"
    assert stats_full["tile_density"] == 1.0

    # Sparse block mask (only sink tile 0 + diagonal + previous tile) => high tile sparsity
    sparse_mask = torch.zeros((n_tiles, n_tiles), dtype=torch.bool)
    for qi in range(n_tiles):
        sparse_mask[qi, 0] = True
        sparse_mask[qi, qi] = True
        if qi > 0:
            sparse_mask[qi, qi - 1] = True
    out_sp, stats_sp = block_sparse_prefill_2d(q, k, v, sparse_mask, config=cfg)
    assert torch.isfinite(out_sp).all()
    assert stats_sp["tile_sparsity_pct"] >= 20.0
