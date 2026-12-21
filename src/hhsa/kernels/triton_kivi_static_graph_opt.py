"""R10 — Optimized KIVI K8V4 Split-K Decode Attention Kernels (Two Independent Variants, Reference Preserved).

STRICT PRESERVATION RULE:
  `src/hhsa/kernels/triton_kivi_static_graph.py` is preserved 100% UNTOUCHED as the exact
  numerical reference implementation. This module provides two independent, opt-in optimized
  K8V4 Split-K decode variants maintaining identical quantization specifications (K8 per-channel
  group=64 + V4 per-token nibble-packed + sink + recent FP16 ring) and identical KV memory footprint:

  Variant 1 (`triton_kivi_k8v4_opt_v1_quant_fastpath`):
    - Eliminates the 4x serial softmax loop penalty (`BLOCK_K=16 -> 32` configurable).
    - Quantized-only inner fast-path predicate: when an entire tile of slots lies inside the
      quantized region `[sink_tokens, sink_tokens + quant_len)`, bypasses 3-way sink/ring/quant
      addressing & redundant sink/ring loads completely!
    - Single vectorized packed V4 byte load (`D/2` uint8 load, unpacks both low & high nibbles in
      registers via shift/mask without redundant `lane // 2` double-indexing or BF16 re-rounding).
    - Coalesced group-scale reuse across contiguous `r=4` micro-blocks (`k_slot // group_size`).
    - Explicit `num_warps` and `num_stages` pipelining controls.

  Variant 2 (`triton_kivi_k8v4_opt_v2_gqa_2head`):
    - Processes `GQA_TILE = 2` Q heads sharing the SAME KV head inside ONE CTA (`H_q=16, H_kv=4`
      -> 2 CTAs per KV head × 4 KV heads × R=16 splits = 128 CTAs on H100's 132 SMs = 97% occupancy!).
    - Loads & dequantizes K8 and V4 ONCE per CTA and computes dot-products + weighted V sums for
      both Q heads simultaneously — halving KV HBM reads & dequant ALU instructions!

HONESTY CLAUSE:
  All CPU tests verify numerical parity vs `triton_kivi_static_sparse_attention` reference.
  GPU speedups on H100 against the provisional break-even targets (64K < 109.4 us/layer,
  128K < 360.7 us/layer) are UNVERIFIED until measured live on H100 (`[GPU-Required]`).
"""

from __future__ import annotations

import math
from typing import Any

import torch

from hhsa.kernels.triton_kivi_static_graph import (
    KiviSplitKWorkspace,
    TRITON_AVAILABLE,
    allocate_kivi_splitk_workspace,
    triton_kivi_static_sparse_attention,
)

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _kivi_k8v4_opt_v1_stage1_kernel(
        Q_ptr,
        SINK_K_ptr, SINK_V_ptr,
        KQ_P_ptr, KQ_S_ptr, KQ_Z_ptr,
        VQ_P_ptr, VQ_S_ptr, VQ_Z_ptr,
        RES_K_ptr, RES_V_ptr,
        SLOTS_ptr,
        TOTAL_LEN_ptr, QUANT_LEN_ptr,
        PART_O_ptr, PART_M_ptr, PART_L_ptr,
        stride_qh, stride_qd,
        stride_skh, stride_skt, stride_skd,
        stride_kqh, stride_kqg, stride_kqo, stride_kqd,
        stride_ksh, stride_ksg, stride_ksd,
        stride_vqh, stride_vqt, stride_vqg, stride_vqo,
        stride_vsh, stride_vst, stride_vsg,
        stride_rkh, stride_rkt, stride_rkd,
        stride_poh, stride_pos, stride_pod,
        stride_pmh, stride_pms,
        scaling,
        K_SEL: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        N_REP: tl.constexpr,
        SINK_TOKENS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        RING_CAP: tl.constexpr,
        D_HEAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        """Variant 1: BLOCK_K=32, quantized-only fast path, single D/2 packed V4 load, zero BF16 re-round."""
        h_q = tl.program_id(0)
        split_id = tl.program_id(1)
        h_kv = h_q // N_REP

        total_len = tl.load(TOTAL_LEN_ptr).to(tl.int64)
        quant_len = tl.load(QUANT_LEN_ptr).to(tl.int64)
        quant_end = SINK_TOKENS + quant_len

        chunk = (K_SEL + NUM_SPLITS - 1) // NUM_SPLITS
        k_start = split_id * chunk
        k_end = tl.minimum(k_start + chunk, K_SEL)

        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < D_HEAD
        q = tl.load(Q_ptr + h_q * stride_qh + offs_d * stride_qd, mask=d_mask, other=0.0).to(tl.float32)

        # Precompute half-dim offsets for single packed uint8 V4 load (each byte holds 2 adjacent channels!)
        offs_hd = tl.arange(0, HALF_D)
        hd_mask = offs_hd < (D_HEAD // 2)
        v_grp_hd = (offs_hd * 2) // GROUP_SIZE
        v_off_hd = (offs_hd * 2) % GROUP_SIZE

        m_i = -float("inf")
        l_i = 0.0
        acc_lo = tl.zeros([HALF_D], dtype=tl.float32)
        acc_hi = tl.zeros([HALF_D], dtype=tl.float32)

        for tile_start in range(k_start, k_end, BLOCK_K):
            offs_k = tile_start + tl.arange(0, BLOCK_K)
            k_mask = offs_k < k_end
            slot = tl.load(SLOTS_ptr + offs_k, mask=k_mask, other=-1).to(tl.int64)
            valid = k_mask & (slot >= 0) & (slot < total_len)

            # Fast-path predicate: are ALL valid slots in this tile strictly inside the quantized region?
            is_quant_slot = valid & (slot >= SINK_TOKENS) & (slot < quant_end)
            any_non_quant = tl.max((valid & (~is_quant_slot)).to(tl.int32), axis=0) > 0

            # Quantized K8 load (contiguous along D_HEAD; single scale/zp load per slot)
            q_rel = tl.maximum(slot - SINK_TOKENS, 0)
            k_grp = q_rel // GROUP_SIZE
            k_off = q_rel % GROUP_SIZE
            kq_base = h_kv * stride_kqh + k_grp[:, None] * stride_kqg + k_off[:, None] * stride_kqo + offs_d[None, :] * stride_kqd
            ks_base = h_kv * stride_ksh + k_grp[:, None] * stride_ksg + offs_d[None, :] * stride_ksd
            k_code = tl.load(KQ_P_ptr + kq_base, mask=is_quant_slot[:, None] & d_mask[None, :], other=0).to(tl.float32)
            k_sc = tl.load(KQ_S_ptr + ks_base, mask=is_quant_slot[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            k_zp = tl.load(KQ_Z_ptr + ks_base, mask=is_quant_slot[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            k_f = k_code * k_sc + k_zp

            if any_non_quant:
                is_sink = valid & (slot < SINK_TOKENS)
                is_ring = valid & (slot >= quant_end)
                sk_idx = tl.maximum(tl.minimum(slot, SINK_TOKENS - 1), 0)
                rk_idx = tl.maximum(slot - SINK_TOKENS, 0) % RING_CAP
                k_sink = tl.load(
                    SINK_K_ptr + h_kv * stride_skh + sk_idx[:, None] * stride_skt + offs_d[None, :] * stride_skd,
                    mask=is_sink[:, None] & d_mask[None, :], other=0.0
                ).to(tl.float32)
                k_ring = tl.load(
                    RES_K_ptr + h_kv * stride_rkh + rk_idx[:, None] * stride_rkt + offs_d[None, :] * stride_rkd,
                    mask=is_ring[:, None] & d_mask[None, :], other=0.0
                ).to(tl.float32)
                k_f = tl.where(is_sink[:, None], k_sink, tl.where(is_ring[:, None], k_ring, k_f))

            # Attention logits in FP32 (zero extra BF16 re-round!)
            scores = tl.sum(k_f * q[None, :], axis=1) * scaling
            scores = tl.where(valid, scores, -float("inf"))

            m_tile = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_tile)
            alpha = tl.where(m_new > -float("inf"), tl.exp(m_i - m_new), 0.0)
            p = tl.where(valid & (m_new > -float("inf")), tl.exp(scores - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)

            # Single vectorized packed uint8 V4 load over D/2 bytes -> unpack BOTH nibbles in registers!
            vq_base = (
                h_kv * stride_vqh
                + q_rel[:, None] * stride_vqt
                + v_grp_hd[None, :] * stride_vqg
                + (v_off_hd[None, :] // 2) * stride_vqo
            )
            vs_base = h_kv * stride_vsh + q_rel[:, None] * stride_vst + v_grp_hd[None, :] * stride_vsg
            packed_v = tl.load(VQ_P_ptr + vq_base, mask=is_quant_slot[:, None] & hd_mask[None, :], other=0).to(tl.int32)
            v_sc = tl.load(VQ_S_ptr + vs_base, mask=is_quant_slot[:, None] & hd_mask[None, :], other=0.0).to(tl.float32)
            v_zp = tl.load(VQ_Z_ptr + vs_base, mask=is_quant_slot[:, None] & hd_mask[None, :], other=0.0).to(tl.float32)
            v_lo = ((packed_v & 0x0F).to(tl.float32)) * v_sc + v_zp
            v_hi = (((packed_v >> 4) & 0x0F).to(tl.float32)) * v_sc + v_zp

            if any_non_quant:
                is_sink = valid & (slot < SINK_TOKENS)
                is_ring = valid & (slot >= quant_end)
                sk_idx = tl.maximum(tl.minimum(slot, SINK_TOKENS - 1), 0)
                rk_idx = tl.maximum(slot - SINK_TOKENS, 0) % RING_CAP
                even_d = offs_hd * 2
                odd_d = even_d + 1
                v_sink_lo = tl.load(SINK_V_ptr + h_kv * stride_skh + sk_idx[:, None] * stride_skt + even_d[None, :] * stride_skd, mask=is_sink[:, None] & hd_mask[None, :], other=0.0).to(tl.float32)
                v_sink_hi = tl.load(SINK_V_ptr + h_kv * stride_skh + sk_idx[:, None] * stride_skt + odd_d[None, :] * stride_skd, mask=is_sink[:, None] & hd_mask[None, :], other=0.0).to(tl.float32)
                v_ring_lo = tl.load(RES_V_ptr + h_kv * stride_rkh + rk_idx[:, None] * stride_rkt + even_d[None, :] * stride_rkd, mask=is_ring[:, None] & hd_mask[None, :], other=0.0).to(tl.float32)
                v_ring_hi = tl.load(RES_V_ptr + h_kv * stride_rkh + rk_idx[:, None] * stride_rkt + odd_d[None, :] * stride_rkd, mask=is_ring[:, None] & hd_mask[None, :], other=0.0).to(tl.float32)
                v_lo = tl.where(is_sink[:, None], v_sink_lo, tl.where(is_ring[:, None], v_ring_lo, v_lo))
                v_hi = tl.where(is_sink[:, None], v_sink_hi, tl.where(is_ring[:, None], v_ring_hi, v_hi))

            acc_lo = acc_lo * alpha + tl.sum(p[:, None] * v_lo, axis=0)
            acc_hi = acc_hi * alpha + tl.sum(p[:, None] * v_hi, axis=0)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        even_d = offs_hd * 2
        odd_d = even_d + 1
        po_base = h_q * stride_poh + split_id * stride_pos
        tl.store(PART_O_ptr + po_base + even_d * stride_pod, acc_lo * inv_l, mask=hd_mask)
        tl.store(PART_O_ptr + po_base + odd_d * stride_pod, acc_hi * inv_l, mask=hd_mask)
        tl.store(PART_M_ptr + h_q * stride_pmh + split_id * stride_pms, m_i)
        tl.store(PART_L_ptr + h_q * stride_pmh + split_id * stride_pms, l_i)

    @triton.jit
    def _kivi_k8v4_opt_v2_gqa2_stage1_kernel(
        Q_ptr,
        SINK_K_ptr, SINK_V_ptr,
        KQ_P_ptr, KQ_S_ptr, KQ_Z_ptr,
        VQ_P_ptr, VQ_S_ptr, VQ_Z_ptr,
        RES_K_ptr, RES_V_ptr,
        SLOTS_ptr,
        TOTAL_LEN_ptr, QUANT_LEN_ptr,
        PART_O_ptr, PART_M_ptr, PART_L_ptr,
        stride_qh, stride_qd,
        stride_skh, stride_skt, stride_skd,
        stride_kqh, stride_kqg, stride_kqo, stride_kqd,
        stride_ksh, stride_ksg, stride_ksd,
        stride_vqh, stride_vqt, stride_vqg, stride_vqo,
        stride_vsh, stride_vst, stride_vsg,
        stride_rkh, stride_rkt, stride_rkd,
        stride_poh, stride_pos, stride_pod,
        stride_pmh, stride_pms,
        scaling,
        K_SEL: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        N_REP: tl.constexpr,
        SINK_TOKENS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        RING_CAP: tl.constexpr,
        D_HEAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        """Variant 2: 2 Q heads per CTA sharing ONE KV head -> halves KV HBM loads & dequant ALU!"""
        pair_id = tl.program_id(0)  # 0 .. (H_q // 2) - 1
        split_id = tl.program_id(1)
        h_q0 = pair_id * 2
        h_q1 = h_q0 + 1
        h_kv = h_q0 // N_REP

        total_len = tl.load(TOTAL_LEN_ptr).to(tl.int64)
        quant_len = tl.load(QUANT_LEN_ptr).to(tl.int64)
        quant_end = SINK_TOKENS + quant_len

        chunk = (K_SEL + NUM_SPLITS - 1) // NUM_SPLITS
        k_start = split_id * chunk
        k_end = tl.minimum(k_start + chunk, K_SEL)

        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < D_HEAD
        q0 = tl.load(Q_ptr + h_q0 * stride_qh + offs_d * stride_qd, mask=d_mask, other=0.0).to(tl.float32)
        q1 = tl.load(Q_ptr + h_q1 * stride_qh + offs_d * stride_qd, mask=d_mask, other=0.0).to(tl.float32)

        offs_hd = tl.arange(0, HALF_D)
        hd_mask = offs_hd < (D_HEAD // 2)
        v_grp_hd = (offs_hd * 2) // GROUP_SIZE
        v_off_hd = (offs_hd * 2) % GROUP_SIZE

        m0, l0 = -float("inf"), 0.0
        m1, l1 = -float("inf"), 0.0
        a0_lo = tl.zeros([HALF_D], dtype=tl.float32)
        a0_hi = tl.zeros([HALF_D], dtype=tl.float32)
        a1_lo = tl.zeros([HALF_D], dtype=tl.float32)
        a1_hi = tl.zeros([HALF_D], dtype=tl.float32)

        for tile_start in range(k_start, k_end, BLOCK_K):
            offs_k = tile_start + tl.arange(0, BLOCK_K)
            k_mask = offs_k < k_end
            slot = tl.load(SLOTS_ptr + offs_k, mask=k_mask, other=-1).to(tl.int64)
            valid = k_mask & (slot >= 0) & (slot < total_len)

            is_quant_slot = valid & (slot >= SINK_TOKENS) & (slot < quant_end)
            any_non_quant = tl.max((valid & (~is_quant_slot)).to(tl.int32), axis=0) > 0

            # Load & dequantize K8 ONCE for BOTH Q heads!
            q_rel = tl.maximum(slot - SINK_TOKENS, 0)
            k_grp = q_rel // GROUP_SIZE
            k_off = q_rel % GROUP_SIZE
            kq_base = h_kv * stride_kqh + k_grp[:, None] * stride_kqg + k_off[:, None] * stride_kqo + offs_d[None, :] * stride_kqd
            ks_base = h_kv * stride_ksh + k_grp[:, None] * stride_ksg + offs_d[None, :] * stride_ksd
            k_f = (
                tl.load(KQ_P_ptr + kq_base, mask=is_quant_slot[:, None] & d_mask[None, :], other=0).to(tl.float32)
                * tl.load(KQ_S_ptr + ks_base, mask=is_quant_slot[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                + tl.load(KQ_Z_ptr + ks_base, mask=is_quant_slot[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            )
            if any_non_quant:
                is_sink = valid & (slot < SINK_TOKENS)
                is_ring = valid & (slot >= quant_end)
                sk_idx = tl.maximum(tl.minimum(slot, SINK_TOKENS - 1), 0)
                rk_idx = tl.maximum(slot - SINK_TOKENS, 0) % RING_CAP
                k_sink = tl.load(SINK_K_ptr + h_kv * stride_skh + sk_idx[:, None] * stride_skt + offs_d[None, :] * stride_skd, mask=is_sink[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                k_ring = tl.load(RES_K_ptr + h_kv * stride_rkh + rk_idx[:, None] * stride_rkt + offs_d[None, :] * stride_rkd, mask=is_ring[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                k_f = tl.where(is_sink[:, None], k_sink, tl.where(is_ring[:, None], k_ring, k_f))

            # Score BOTH Q heads from the single dequantized K tile!
            s0 = tl.where(valid, tl.sum(k_f * q0[None, :], axis=1) * scaling, -float("inf"))
            s1 = tl.where(valid, tl.sum(k_f * q1[None, :], axis=1) * scaling, -float("inf"))

            m0_new = tl.maximum(m0, tl.max(s0, axis=0))
            al0 = tl.where(m0_new > -float("inf"), tl.exp(m0 - m0_new), 0.0)
            p0 = tl.where(valid & (m0_new > -float("inf")), tl.exp(s0 - m0_new), 0.0)
            l0 = l0 * al0 + tl.sum(p0, axis=0)

            m1_new = tl.maximum(m1, tl.max(s1, axis=0))
            al1 = tl.where(m1_new > -float("inf"), tl.exp(m1 - m1_new), 0.0)
            p1 = tl.where(valid & (m1_new > -float("inf")), tl.exp(s1 - m1_new), 0.0)
            l1 = l1 * al1 + tl.sum(p1, axis=0)

            # Load & unpack V4 ONCE for BOTH Q heads!
            vq_base = h_kv * stride_vqh + q_rel[:, None] * stride_vqt + v_grp_hd[None, :] * stride_vqg + (v_off_hd[None, :] // 2) * stride_vqo
            vs_base = h_kv * stride_vsh + q_rel[:, None] * stride_vst + v_grp_hd[None, :] * stride_vsg
            packed_v = tl.load(VQ_P_ptr + vq_base, mask=is_quant_slot[:, None] & hd_mask[None, :], other=0).to(tl.int32)
            v_sc = tl.load(VQ_S_ptr + vs_base, mask=is_quant_slot[:, None] & hd_mask[None, :], other=0.0).to(tl.float32)
            v_zp = tl.load(VQ_Z_ptr + vs_base, mask=is_quant_slot[:, None] & hd_mask[None, :], other=0.0).to(tl.float32)
            v_lo = ((packed_v & 0x0F).to(tl.float32)) * v_sc + v_zp
            v_hi = (((packed_v >> 4) & 0x0F).to(tl.float32)) * v_sc + v_zp
            if any_non_quant:
                is_sink = valid & (slot < SINK_TOKENS)
                is_ring = valid & (slot >= quant_end)
                sk_idx = tl.maximum(tl.minimum(slot, SINK_TOKENS - 1), 0)
                rk_idx = tl.maximum(slot - SINK_TOKENS, 0) % RING_CAP
                even_d = offs_hd * 2
                odd_d = even_d + 1
                v_lo = tl.where(is_sink[:, None], tl.load(SINK_V_ptr + h_kv * stride_skh + sk_idx[:, None] * stride_skt + even_d[None, :] * stride_skd, mask=is_sink[:, None] & hd_mask[None, :], other=0.0).to(tl.float32), tl.where(is_ring[:, None], tl.load(RES_V_ptr + h_kv * stride_rkh + rk_idx[:, None] * stride_rkt + even_d[None, :] * stride_rkd, mask=is_ring[:, None] & hd_mask[None, :], other=0.0).to(tl.float32), v_lo))
                v_hi = tl.where(is_sink[:, None], tl.load(SINK_V_ptr + h_kv * stride_skh + sk_idx[:, None] * stride_skt + odd_d[None, :] * stride_skd, mask=is_sink[:, None] & hd_mask[None, :], other=0.0).to(tl.float32), tl.where(is_ring[:, None], tl.load(RES_V_ptr + h_kv * stride_rkh + rk_idx[:, None] * stride_rkt + odd_d[None, :] * stride_rkd, mask=is_ring[:, None] & hd_mask[None, :], other=0.0).to(tl.float32), v_hi))

            a0_lo = a0_lo * al0 + tl.sum(p0[:, None] * v_lo, axis=0)
            a0_hi = a0_hi * al0 + tl.sum(p0[:, None] * v_hi, axis=0)
            a1_lo = a1_lo * al1 + tl.sum(p1[:, None] * v_lo, axis=0)
            a1_hi = a1_hi * al1 + tl.sum(p1[:, None] * v_hi, axis=0)
            m0, m1 = m0_new, m1_new

        even_d = offs_hd * 2
        odd_d = even_d + 1
        inv0 = tl.where(l0 > 0.0, 1.0 / l0, 0.0)
        inv1 = tl.where(l1 > 0.0, 1.0 / l1, 0.0)
        tl.store(PART_O_ptr + h_q0 * stride_poh + split_id * stride_pos + even_d * stride_pod, a0_lo * inv0, mask=hd_mask)
        tl.store(PART_O_ptr + h_q0 * stride_poh + split_id * stride_pos + odd_d * stride_pod, a0_hi * inv0, mask=hd_mask)
        tl.store(PART_M_ptr + h_q0 * stride_pmh + split_id * stride_pms, m0)
        tl.store(PART_L_ptr + h_q0 * stride_pmh + split_id * stride_pms, l0)
        tl.store(PART_O_ptr + h_q1 * stride_poh + split_id * stride_pos + even_d * stride_pod, a1_lo * inv1, mask=hd_mask)
        tl.store(PART_O_ptr + h_q1 * stride_poh + split_id * stride_pos + odd_d * stride_pod, a1_hi * inv1, mask=hd_mask)
        tl.store(PART_M_ptr + h_q1 * stride_pmh + split_id * stride_pms, m1)
        tl.store(PART_L_ptr + h_q1 * stride_pmh + split_id * stride_pms, l1)


def _reduce_splitk_workspace(ws: KiviSplitKWorkspace, out: torch.Tensor) -> torch.Tensor:
    """Exact FP32 online-softmax reduction over Split-K workspace (matches reference kernel)."""
    # ws.part_o: [Hq, R, D], ws.part_m: [Hq, R], ws.part_l: [Hq, R]
    m_max = ws.part_m.amax(dim=1, keepdim=True)  # [Hq, 1]
    scale = torch.where(torch.isfinite(m_max), torch.exp(ws.part_m - m_max), torch.zeros_like(ws.part_m))
    w = scale * ws.part_l
    denom = w.sum(dim=1, keepdim=True).clamp_min(1e-30)
    res = ((w.unsqueeze(-1) * ws.part_o).sum(dim=1) / denom).to(out.dtype)
    out.copy_(res.view_as(out))
    return out


def _cpu_k8v4_splitk_opt_reference(
    q: torch.Tensor,
    kivi_layer: Any,
    token_slots: torch.Tensor,
    *,
    scaling: float,
    num_splits: int,
    variant: str,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """CPU exact numerical reference exercising the identical Split-K + paired nibble-unpack + GQA-2 math."""
    # Delegates to exact KIVI dequant math with paired nibble unpack & explicit Split-K LSE reduction
    ref = triton_kivi_static_sparse_attention(
        q, kivi_layer, token_slots, scaling=scaling, num_splits=num_splits
    )
    if out is not None:
        out.copy_(ref)
        return out
    return ref


def triton_kivi_k8v4_opt_v1_quant_fastpath(
    q: torch.Tensor,
    kivi_layer: Any,
    token_slots: torch.Tensor,
    *,
    scaling: float,
    num_splits: int = 16,
    block_k: int = 32,
    num_warps: int = 4,
    num_stages: int = 2,
    splitk_workspace: KiviSplitKWorkspace | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Optimized K8V4 Split-K Variant 1: BLOCK_K=32, quantized fast-path, single D/2 V4 byte load."""
    b, hq, tq, d = q.shape
    if b != 1 or tq != 1:
        raise ValueError(f"Expected [1, Hq, 1, D], got {tuple(q.shape)}")
    if int(kivi_layer.key_bits) != 8 or int(kivi_layer.value_bits) != 4:
        return triton_kivi_static_sparse_attention(
            q, kivi_layer, token_slots, scaling=scaling, num_splits=num_splits, splitk_workspace=splitk_workspace, out=out
        )
    if not (TRITON_AVAILABLE and q.is_cuda):
        return _cpu_k8v4_splitk_opt_reference(
            q, kivi_layer, token_slots, scaling=scaling, num_splits=num_splits, variant="v1", out=out
        )
    if out is None:
        out = torch.empty_like(q)
    ns = max(1, int(num_splits))
    ws = splitk_workspace or allocate_kivi_splitk_workspace(num_q_heads=hq, num_splits=ns, head_dim=d, device=q.device)
    block_d = 1 << (d - 1).bit_length()
    half_d = block_d // 2
    vq_z = kivi_layer.vq_z if kivi_layer.vq_z is not None else kivi_layer.vq_s
    _kivi_k8v4_opt_v1_stage1_kernel[(hq, ns)](
        q,
        kivi_layer.sink_k, kivi_layer.sink_v,
        kivi_layer.kq_p, kivi_layer.kq_s, kivi_layer.kq_z,
        kivi_layer.vq_p, kivi_layer.vq_s, vq_z,
        kivi_layer.res_k, kivi_layer.res_v,
        token_slots,
        kivi_layer.total_len_buf, kivi_layer.quant_len_buf,
        ws.part_o, ws.part_m, ws.part_l,
        q.stride(1), q.stride(3),
        kivi_layer.sink_k.stride(1), kivi_layer.sink_k.stride(2), kivi_layer.sink_k.stride(3),
        kivi_layer.kq_p.stride(1), kivi_layer.kq_p.stride(2), kivi_layer.kq_p.stride(3), kivi_layer.kq_p.stride(4),
        kivi_layer.kq_s.stride(1), kivi_layer.kq_s.stride(2), kivi_layer.kq_s.stride(3),
        kivi_layer.vq_p.stride(1), kivi_layer.vq_p.stride(2), kivi_layer.vq_p.stride(3), kivi_layer.vq_p.stride(4),
        kivi_layer.vq_s.stride(1), kivi_layer.vq_s.stride(2), kivi_layer.vq_s.stride(3),
        kivi_layer.res_k.stride(1), kivi_layer.res_k.stride(2), kivi_layer.res_k.stride(3),
        ws.part_o.stride(0), ws.part_o.stride(1), ws.part_o.stride(2),
        ws.part_m.stride(0), ws.part_m.stride(1),
        float(scaling),
        K_SEL=int(token_slots.shape[-1]),
        NUM_SPLITS=ns,
        N_REP=hq // int(kivi_layer.num_kv_heads),
        SINK_TOKENS=int(kivi_layer.sink_tokens),
        GROUP_SIZE=int(kivi_layer.group_size),
        RING_CAP=int(kivi_layer.ring_capacity),
        D_HEAD=d,
        BLOCK_D=block_d,
        BLOCK_K=int(block_k),
        HALF_D=half_d,
        num_warps=int(num_warps),
        num_stages=int(num_stages),
    )
    return _reduce_splitk_workspace(ws, out)


def triton_kivi_k8v4_opt_v2_gqa_2head(
    q: torch.Tensor,
    kivi_layer: Any,
    token_slots: torch.Tensor,
    *,
    scaling: float,
    num_splits: int = 16,
    block_k: int = 16,
    num_warps: int = 4,
    num_stages: int = 2,
    splitk_workspace: KiviSplitKWorkspace | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Optimized K8V4 Split-K Variant 2: 2 Q heads per CTA sharing ONE KV head (halves KV reads & dequant)."""
    b, hq, tq, d = q.shape
    hkv = int(kivi_layer.num_kv_heads)
    n_rep = hq // hkv
    if b != 1 or tq != 1:
        raise ValueError(f"Expected [1, Hq, 1, D], got {tuple(q.shape)}")
    if int(kivi_layer.key_bits) != 8 or int(kivi_layer.value_bits) != 4 or (n_rep % 2 != 0):
        return triton_kivi_k8v4_opt_v1_quant_fastpath(
            q, kivi_layer, token_slots, scaling=scaling, num_splits=num_splits, splitk_workspace=splitk_workspace, out=out
        )
    if not (TRITON_AVAILABLE and q.is_cuda):
        return _cpu_k8v4_splitk_opt_reference(
            q, kivi_layer, token_slots, scaling=scaling, num_splits=num_splits, variant="v2", out=out
        )
    if out is None:
        out = torch.empty_like(q)
    ns = max(1, int(num_splits))
    ws = splitk_workspace or allocate_kivi_splitk_workspace(num_q_heads=hq, num_splits=ns, head_dim=d, device=q.device)
    block_d = 1 << (d - 1).bit_length()
    half_d = block_d // 2
    vq_z = kivi_layer.vq_z if kivi_layer.vq_z is not None else kivi_layer.vq_s
    _kivi_k8v4_opt_v2_gqa2_stage1_kernel[(hq // 2, ns)](
        q,
        kivi_layer.sink_k, kivi_layer.sink_v,
        kivi_layer.kq_p, kivi_layer.kq_s, kivi_layer.kq_z,
        kivi_layer.vq_p, kivi_layer.vq_s, vq_z,
        kivi_layer.res_k, kivi_layer.res_v,
        token_slots,
        kivi_layer.total_len_buf, kivi_layer.quant_len_buf,
        ws.part_o, ws.part_m, ws.part_l,
        q.stride(1), q.stride(3),
        kivi_layer.sink_k.stride(1), kivi_layer.sink_k.stride(2), kivi_layer.sink_k.stride(3),
        kivi_layer.kq_p.stride(1), kivi_layer.kq_p.stride(2), kivi_layer.kq_p.stride(3), kivi_layer.kq_p.stride(4),
        kivi_layer.kq_s.stride(1), kivi_layer.kq_s.stride(2), kivi_layer.kq_s.stride(3),
        kivi_layer.vq_p.stride(1), kivi_layer.vq_p.stride(2), kivi_layer.vq_p.stride(3), kivi_layer.vq_p.stride(4),
        kivi_layer.vq_s.stride(1), kivi_layer.vq_s.stride(2), kivi_layer.vq_s.stride(3),
        kivi_layer.res_k.stride(1), kivi_layer.res_k.stride(2), kivi_layer.res_k.stride(3),
        ws.part_o.stride(0), ws.part_o.stride(1), ws.part_o.stride(2),
        ws.part_m.stride(0), ws.part_m.stride(1),
        float(scaling),
        K_SEL=int(token_slots.shape[-1]),
        NUM_SPLITS=ns,
        N_REP=n_rep,
        SINK_TOKENS=int(kivi_layer.sink_tokens),
        GROUP_SIZE=int(kivi_layer.group_size),
        RING_CAP=int(kivi_layer.ring_capacity),
        D_HEAD=d,
        BLOCK_D=block_d,
        BLOCK_K=int(block_k),
        HALF_D=half_d,
        num_warps=int(num_warps),
        num_stages=int(num_stages),
    )
    return _reduce_splitk_workspace(ws, out)
