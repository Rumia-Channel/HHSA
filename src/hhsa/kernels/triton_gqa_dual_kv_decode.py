"""Request AK Tracks E & F — Zero-Replication GQA Split-KV Dense (BF16 & KIVI-INT8) and
Native Dual-KV Block-ID Sparse Triton Decode Kernels (`Qwen/Qwen3-8B` H_kv=8, N_REP=4, D=128 & general GQA).

Strict invariants:
  - ZERO full-history KV head expansion (`repeat_kv` / `repeat_interleave` prohibited!).
  - ZERO hidden BF16 shadow copies when executing over `quantized_dual_kv` (`kivi_k8v8`).
  - ZERO `cand_pos` expansion, ZERO `k_buf/v_buf` intermediate materialization, ZERO `R1` in Block-ID sparse decode.
  - 100% CUDA-Graph safe (live `device_pos` tensor causal bound, zero `.item()` / host sync).
  - Exact PyTorch reference paths for CPU verification and numerical parity testing.
"""

from __future__ import annotations

from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_gqa_splitkv_dense_bf16_kernel(
        q_ptr,          # [Hq, D] bf16
        k_ptr,          # [Hkv, MAX_S, D] bf16
        v_ptr,          # [Hkv, MAX_S, D] bf16
        dev_pos_ptr,    # [1] int64 (current token index; valid keys = [0..cur_pos])
        o_part_ptr,     # [P_SPLITS, Hq, D] fp32
        lse_part_ptr,   # [P_SPLITS, Hq] fp32
        MAX_S: tl.constexpr,
        P_SPLITS: tl.constexpr,
        TILE_N: tl.constexpr,
        Hq: tl.constexpr,
        Hkv: tl.constexpr,
        N_REP: tl.constexpr,
        D: tl.constexpr,
        scaling: tl.constexpr,
    ):
        """Zero-replication GQA Split-KV BF16 Dense attention (`grid = (P_SPLITS, Hkv)`).
        Each CTA loads K/V for ONE `h_kv` ONCE and computes online-softmax for ALL `N_REP` query heads!"""
        pid_p = tl.program_id(0)
        h_kv = tl.program_id(1)
        cur_pos = tl.load(dev_pos_ptr)
        n_valid = cur_pos + 1

        # Partition valid sequence [0, n_valid) evenly across P_SPLITS
        chunk = (n_valid + P_SPLITS - 1) // P_SPLITS
        t_start = pid_p * chunk
        t_end = tl.minimum(t_start + chunk, n_valid)

        offs_d = tl.arange(0, D)
        offs_r = tl.arange(0, N_REP)
        h_q_idx = h_kv * N_REP + offs_r

        if t_start >= t_end:
            tl.store(lse_part_ptr + pid_p * Hq + h_q_idx, tl.full((N_REP,), -1e9, dtype=tl.float32))
            tl.store(o_part_ptr + (pid_p * Hq + h_q_idx[:, None]) * D + offs_d[None, :], tl.zeros((N_REP, D), dtype=tl.float32))
            return

        q_mat = tl.load(q_ptr + h_q_idx[:, None] * D + offs_d[None, :]).to(tl.float32)  # [N_REP, D]
        m_i = tl.full((N_REP,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((N_REP,), dtype=tl.float32)
        acc = tl.zeros((N_REP, D), dtype=tl.float32)

        offs_n = tl.arange(0, TILE_N)
        kv_base = h_kv * MAX_S * D

        t_cur = t_start
        while t_cur < t_end:
            pos = t_cur + offs_n
            m_pos = pos < t_end
            safe_pos = tl.where(m_pos, pos, 0)
            k_tile = tl.load(k_ptr + kv_base + safe_pos[:, None] * D + offs_d[None, :], mask=m_pos[:, None], other=0.0).to(tl.float32)  # [TILE_N, D]
            v_tile = tl.load(v_ptr + kv_base + safe_pos[:, None] * D + offs_d[None, :], mask=m_pos[:, None], other=0.0).to(tl.float32)  # [TILE_N, D]

            # Exact dot product for all N_REP heads without KV replication: [N_REP, TILE_N]
            qk = tl.sum(q_mat[:, None, :] * k_tile[None, :, :], axis=2) * scaling
            qk = tl.where(m_pos[None, :], qk, -1e9)
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p_ij = tl.where(m_pos[None, :], tl.exp(qk - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p_ij, axis=1)
            acc = acc * alpha[:, None] + tl.sum(p_ij[:, :, None] * v_tile[None, :, :], axis=1)
            m_i = m_new
            t_cur += TILE_N

        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        lse_out = tl.where(l_i > 0.0, m_i + tl.log(l_safe), -1e9)
        o_out = acc / l_safe[:, None]
        tl.store(lse_part_ptr + pid_p * Hq + h_q_idx, lse_out)
        tl.store(o_part_ptr + (pid_p * Hq + h_q_idx[:, None]) * D + offs_d[None, :], o_out)

    @triton.jit
    def _triton_gqa_splitkv_dense_kivi_k8v8_kernel(
        q_ptr,          # [Hq, D] bf16
        sink_k_ptr,     # [Hkv, S_sink, D] bf16
        sink_v_ptr,     # [Hkv, S_sink, D] bf16
        qk_q_ptr,       # [Hkv, max_groups, G, D] int8 (contiguous [Hkv, max_groups*G, D]!)
        qk_s_ptr,       # [Hkv, max_groups, D] fp32
        qv_q_ptr,       # [Hkv, MAX_S, D] int8
        qv_s_ptr,       # [Hkv, MAX_S] fp32
        ring_k_ptr,     # [Hkv, R_cap, D] bf16
        ring_v_ptr,     # [Hkv, R_cap, D] bf16
        dev_pos_ptr,    # [1] int64
        qlen_ptr,       # [1] int64
        o_part_ptr,     # [P_SPLITS, Hq, D] fp32
        lse_part_ptr,   # [P_SPLITS, Hq] fp32
        MAX_S: tl.constexpr,
        S_sink: tl.constexpr,
        G: tl.constexpr,
        max_groups: tl.constexpr,
        R_cap: tl.constexpr,
        P_SPLITS: tl.constexpr,
        TILE_N: tl.constexpr,
        Hq: tl.constexpr,
        Hkv: tl.constexpr,
        N_REP: tl.constexpr,
        D: tl.constexpr,
        scaling: tl.constexpr,
    ):
        """Zero-replication GQA Split-KV Dense attention directly over INT8 KIVI K8V8 cache (Track F Arm A1!)."""
        pid_p = tl.program_id(0)
        h_kv = tl.program_id(1)
        cur_pos = tl.load(dev_pos_ptr)
        q_len = tl.load(qlen_ptr)
        n_valid = cur_pos + 1

        chunk = (n_valid + P_SPLITS - 1) // P_SPLITS
        t_start = pid_p * chunk
        t_end = tl.minimum(t_start + chunk, n_valid)

        offs_d = tl.arange(0, D)
        offs_r = tl.arange(0, N_REP)
        h_q_idx = h_kv * N_REP + offs_r

        if t_start >= t_end:
            tl.store(lse_part_ptr + pid_p * Hq + h_q_idx, tl.full((N_REP,), -1e9, dtype=tl.float32))
            tl.store(o_part_ptr + (pid_p * Hq + h_q_idx[:, None]) * D + offs_d[None, :], tl.zeros((N_REP, D), dtype=tl.float32))
            return

        q_mat = tl.load(q_ptr + h_q_idx[:, None] * D + offs_d[None, :]).to(tl.float32)
        m_i = tl.full((N_REP,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((N_REP,), dtype=tl.float32)
        acc = tl.zeros((N_REP, D), dtype=tl.float32)

        offs_n = tl.arange(0, TILE_N)
        sink_base = h_kv * S_sink * D
        qk_q_base = h_kv * max_groups * G * D
        qk_s_base = h_kv * max_groups * D
        qv_q_base = h_kv * MAX_S * D
        qv_s_base = h_kv * MAX_S
        ring_base = h_kv * R_cap * D

        t_cur = t_start
        while t_cur < t_end:
            pos = t_cur + offs_n
            m_pos = pos < t_end
            safe_pos = tl.where(m_pos, pos, 0)
            is_sink = safe_pos < S_sink
            rel = tl.maximum(safe_pos - S_sink, 0)
            is_quant = (~is_sink) & (rel < q_len)

            # Fast path: when entire tile is inside quantized prefix (99% of tiles!), skip sink/ring loads!
            g_idx = tl.minimum(rel // G, max_groups - 1)
            in_g = rel - g_idx * G
            v_rel = tl.minimum(rel, MAX_S - 1)

            k_qi = tl.load(qk_q_ptr + qk_q_base + (g_idx * G + in_g)[:, None] * D + offs_d[None, :], mask=m_pos[:, None] & is_quant[:, None], other=0).to(tl.float32)
            k_sc = tl.load(qk_s_ptr + qk_s_base + g_idx[:, None] * D + offs_d[None, :], mask=m_pos[:, None] & is_quant[:, None], other=0.0)
            k_tile = k_qi * k_sc

            v_qi = tl.load(qv_q_ptr + qv_q_base + v_rel[:, None] * D + offs_d[None, :], mask=m_pos[:, None] & is_quant[:, None], other=0).to(tl.float32)
            v_sc = tl.load(qv_s_ptr + qv_s_base + v_rel, mask=m_pos & is_quant, other=0.0)
            v_tile = v_qi * v_sc[:, None]

            # Boundary tiles (sink or ring)
            if tl.sum(is_sink.to(tl.int32)) > 0:
                s_idx = tl.minimum(safe_pos, S_sink - 1)
                sk = tl.load(sink_k_ptr + sink_base + s_idx[:, None] * D + offs_d[None, :], mask=m_pos[:, None] & is_sink[:, None], other=0.0).to(tl.float32)
                sv = tl.load(sink_v_ptr + sink_base + s_idx[:, None] * D + offs_d[None, :], mask=m_pos[:, None] & is_sink[:, None], other=0.0).to(tl.float32)
                k_tile = tl.where(is_sink[:, None], sk, k_tile)
                v_tile = tl.where(is_sink[:, None], sv, v_tile)
            is_ring = (~is_sink) & (~is_quant) & m_pos
            if tl.sum(is_ring.to(tl.int32)) > 0:
                r_idx = rel % R_cap
                rk = tl.load(ring_k_ptr + ring_base + r_idx[:, None] * D + offs_d[None, :], mask=is_ring[:, None], other=0.0).to(tl.float32)
                rv = tl.load(ring_v_ptr + ring_base + r_idx[:, None] * D + offs_d[None, :], mask=is_ring[:, None], other=0.0).to(tl.float32)
                k_tile = tl.where(is_ring[:, None], rk, k_tile)
                v_tile = tl.where(is_ring[:, None], rv, v_tile)

            qk = tl.sum(q_mat[:, None, :] * k_tile[None, :, :], axis=2) * scaling
            qk = tl.where(m_pos[None, :], qk, -1e9)
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p_ij = tl.where(m_pos[None, :], tl.exp(qk - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p_ij, axis=1)
            acc = acc * alpha[:, None] + tl.sum(p_ij[:, :, None] * v_tile[None, :, :], axis=1)
            m_i = m_new
            t_cur += TILE_N

        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        lse_out = tl.where(l_i > 0.0, m_i + tl.log(l_safe), -1e9)
        o_out = acc / l_safe[:, None]
        tl.store(lse_part_ptr + pid_p * Hq + h_q_idx, lse_out)
        tl.store(o_part_ptr + (pid_p * Hq + h_q_idx[:, None]) * D + offs_d[None, :], o_out)

    @triton.jit
    def _triton_b3b_dual_kv_int8_block_id_splitkv_kernel(
        q_ptr,          # [Hq, D] bf16
        sink_k_ptr,     # [Hkv, S_sink, D] bf16
        sink_v_ptr,     # [Hkv, S_sink, D] bf16
        qk_q_ptr,       # [Hkv, max_groups, G, D] int8
        qk_s_ptr,       # [Hkv, max_groups, D] fp32
        qv_q_ptr,       # [Hkv, MAX_S, D] int8
        qv_s_ptr,       # [Hkv, MAX_S] fp32
        ring_k_ptr,     # [Hkv, R_cap, D] bf16
        ring_v_ptr,     # [Hkv, R_cap, D] bf16
        top_cb_ptr,     # [C_BLOCKS] int64
        dev_pos_ptr,    # [1] int64
        qlen_ptr,       # [1] int64
        o_part_ptr,     # [P_SPLITS, Hq, D] fp32
        lse_part_ptr,   # [P_SPLITS, Hq] fp32
        c_blocks,
        MAX_S: tl.constexpr,
        P_SPLITS: tl.constexpr,
        BLOCK_R: tl.constexpr,
        TILE_N: tl.constexpr,
        PROT_SINK: tl.constexpr,
        PROT_REC: tl.constexpr,
        S_sink: tl.constexpr,
        G: tl.constexpr,
        max_groups: tl.constexpr,
        R_cap: tl.constexpr,
        Hq: tl.constexpr,
        Hkv: tl.constexpr,
        N_REP: tl.constexpr,
        D: tl.constexpr,
        scaling: tl.constexpr,
    ):
        """Native GQA Dual-KV INT8 Block-ID Split-KV Sparse Attention (ZERO cand_pos, ZERO k/v buf, ZERO R1!)."""
        pid_p = tl.program_id(0)
        h_kv = tl.program_id(1)
        cur_pos = tl.load(dev_pos_ptr)
        q_len = tl.load(qlen_ptr)
        rec_start = tl.maximum(cur_pos + 1 - PROT_REC, 0)
        c_toks = c_blocks * BLOCK_R
        total_slots = c_toks + PROT_SINK + PROT_REC

        chunk = (total_slots + P_SPLITS - 1) // P_SPLITS
        s_start = pid_p * chunk
        s_end = tl.minimum(s_start + chunk, total_slots)

        offs_d = tl.arange(0, D)
        offs_r = tl.arange(0, N_REP)
        h_q_idx = h_kv * N_REP + offs_r

        if s_start >= s_end:
            tl.store(lse_part_ptr + pid_p * Hq + h_q_idx, tl.full((N_REP,), -1e9, dtype=tl.float32))
            tl.store(o_part_ptr + (pid_p * Hq + h_q_idx[:, None]) * D + offs_d[None, :], tl.zeros((N_REP, D), dtype=tl.float32))
            return

        q_mat = tl.load(q_ptr + h_q_idx[:, None] * D + offs_d[None, :]).to(tl.float32)
        m_i = tl.full((N_REP,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((N_REP,), dtype=tl.float32)
        acc = tl.zeros((N_REP, D), dtype=tl.float32)

        offs_n = tl.arange(0, TILE_N)
        sink_base = h_kv * S_sink * D
        qk_q_base = h_kv * max_groups * G * D
        qk_s_base = h_kv * max_groups * D
        qv_q_base = h_kv * MAX_S * D
        qv_s_base = h_kv * MAX_S
        ring_base = h_kv * R_cap * D

        s_cur = s_start
        while s_cur < s_end:
            slot = s_cur + offs_n
            in_rng = slot < s_end
            is_coarse = slot < c_toks
            is_prot_sink = (~is_coarse) & (slot < (c_toks + PROT_SINK))

            b_idx = tl.where(is_coarse, slot // BLOCK_R, 0)
            in_b = slot - b_idx * BLOCK_R
            blk_id = tl.load(top_cb_ptr + b_idx, mask=in_rng & is_coarse, other=0)
            raw_pos = tl.where(
                is_coarse,
                blk_id * BLOCK_R + in_b,
                tl.where(is_prot_sink, slot - c_toks, rec_start + (slot - c_toks - PROT_SINK)),
            )
            # Deduplicate: coarse slots exclude protected sink & recent ranges!
            valid = in_rng & (raw_pos <= cur_pos) & (raw_pos >= 0)
            valid = tl.where(is_coarse, valid & (raw_pos >= PROT_SINK) & (raw_pos < rec_start), valid)
            valid = tl.where((~is_coarse) & (~is_prot_sink), valid & (raw_pos >= PROT_SINK), valid)
            safe_pos = tl.where(valid, raw_pos, 0)

            is_sink = safe_pos < S_sink
            rel = tl.maximum(safe_pos - S_sink, 0)
            is_quant = (~is_sink) & (rel < q_len)
            g_idx = tl.minimum(rel // G, max_groups - 1)
            in_g = rel - g_idx * G
            v_rel = tl.minimum(rel, MAX_S - 1)

            k_qi = tl.load(qk_q_ptr + qk_q_base + (g_idx * G + in_g)[:, None] * D + offs_d[None, :], mask=valid[:, None] & is_quant[:, None], other=0).to(tl.float32)
            k_sc = tl.load(qk_s_ptr + qk_s_base + g_idx[:, None] * D + offs_d[None, :], mask=valid[:, None] & is_quant[:, None], other=0.0)
            k_tile = k_qi * k_sc

            v_qi = tl.load(qv_q_ptr + qv_q_base + v_rel[:, None] * D + offs_d[None, :], mask=valid[:, None] & is_quant[:, None], other=0).to(tl.float32)
            v_sc = tl.load(qv_s_ptr + qv_s_base + v_rel, mask=valid & is_quant, other=0.0)
            v_tile = v_qi * v_sc[:, None]

            if tl.sum((valid & is_sink).to(tl.int32)) > 0:
                s_idx = tl.minimum(safe_pos, S_sink - 1)
                sk = tl.load(sink_k_ptr + sink_base + s_idx[:, None] * D + offs_d[None, :], mask=valid[:, None] & is_sink[:, None], other=0.0).to(tl.float32)
                sv = tl.load(sink_v_ptr + sink_base + s_idx[:, None] * D + offs_d[None, :], mask=valid[:, None] & is_sink[:, None], other=0.0).to(tl.float32)
                k_tile = tl.where(is_sink[:, None], sk, k_tile)
                v_tile = tl.where(is_sink[:, None], sv, v_tile)
            is_ring = valid & (~is_sink) & (~is_quant)
            if tl.sum(is_ring.to(tl.int32)) > 0:
                r_idx = rel % R_cap
                rk = tl.load(ring_k_ptr + ring_base + r_idx[:, None] * D + offs_d[None, :], mask=is_ring[:, None], other=0.0).to(tl.float32)
                rv = tl.load(ring_v_ptr + ring_base + r_idx[:, None] * D + offs_d[None, :], mask=is_ring[:, None], other=0.0).to(tl.float32)
                k_tile = tl.where(is_ring[:, None], rk, k_tile)
                v_tile = tl.where(is_ring[:, None], rv, v_tile)

            qk = tl.sum(q_mat[:, None, :] * k_tile[None, :, :], axis=2) * scaling
            qk = tl.where(valid[None, :], qk, -1e9)
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p_ij = tl.where(valid[None, :], tl.exp(qk - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p_ij, axis=1)
            acc = acc * alpha[:, None] + tl.sum(p_ij[:, :, None] * v_tile[None, :, :], axis=1)
            m_i = m_new
            s_cur += TILE_N

        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        lse_out = tl.where(l_i > 0.0, m_i + tl.log(l_safe), -1e9)
        o_out = acc / l_safe[:, None]
        tl.store(lse_part_ptr + pid_p * Hq + h_q_idx, lse_out)
        tl.store(o_part_ptr + (pid_p * Hq + h_q_idx[:, None]) * D + offs_d[None, :], o_out)

    @triton.jit
    def _triton_b3b_dual_kv_bf16_block_id_splitkv_kernel(
        q_ptr,          # [Hq, D] bf16
        k_ptr,          # [Hkv, MAX_S, D] bf16
        v_ptr,          # [Hkv, MAX_S, D] bf16
        top_cb_ptr,     # [C_BLOCKS] int64
        dev_pos_ptr,    # [1] int64
        o_part_ptr,     # [P_SPLITS, Hq, D] fp32
        lse_part_ptr,   # [P_SPLITS, Hq] fp32
        c_blocks,
        MAX_S: tl.constexpr,
        P_SPLITS: tl.constexpr,
        BLOCK_R: tl.constexpr,
        TILE_N: tl.constexpr,
        PROT_SINK: tl.constexpr,
        PROT_REC: tl.constexpr,
        Hq: tl.constexpr,
        Hkv: tl.constexpr,
        N_REP: tl.constexpr,
        D: tl.constexpr,
        scaling: tl.constexpr,
    ):
        """Native GQA Dual-KV BF16 Block-ID Sparse Attention (isolates Sparsity alone without Quantization!)."""
        pid_p = tl.program_id(0)
        h_kv = tl.program_id(1)
        cur_pos = tl.load(dev_pos_ptr)
        rec_start = tl.maximum(cur_pos + 1 - PROT_REC, 0)
        c_toks = c_blocks * BLOCK_R
        total_slots = c_toks + PROT_SINK + PROT_REC

        chunk = (total_slots + P_SPLITS - 1) // P_SPLITS
        s_start = pid_p * chunk
        s_end = tl.minimum(s_start + chunk, total_slots)

        offs_d = tl.arange(0, D)
        offs_r = tl.arange(0, N_REP)
        h_q_idx = h_kv * N_REP + offs_r

        if s_start >= s_end:
            tl.store(lse_part_ptr + pid_p * Hq + h_q_idx, tl.full((N_REP,), -1e9, dtype=tl.float32))
            tl.store(o_part_ptr + (pid_p * Hq + h_q_idx[:, None]) * D + offs_d[None, :], tl.zeros((N_REP, D), dtype=tl.float32))
            return

        q_mat = tl.load(q_ptr + h_q_idx[:, None] * D + offs_d[None, :]).to(tl.float32)
        m_i = tl.full((N_REP,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((N_REP,), dtype=tl.float32)
        acc = tl.zeros((N_REP, D), dtype=tl.float32)

        offs_n = tl.arange(0, TILE_N)
        kv_base = h_kv * MAX_S * D

        s_cur = s_start
        while s_cur < s_end:
            slot = s_cur + offs_n
            in_rng = slot < s_end
            is_coarse = slot < c_toks
            is_prot_sink = (~is_coarse) & (slot < (c_toks + PROT_SINK))
            b_idx = tl.where(is_coarse, slot // BLOCK_R, 0)
            in_b = slot - b_idx * BLOCK_R
            blk_id = tl.load(top_cb_ptr + b_idx, mask=in_rng & is_coarse, other=0)
            raw_pos = tl.where(
                is_coarse,
                blk_id * BLOCK_R + in_b,
                tl.where(is_prot_sink, slot - c_toks, rec_start + (slot - c_toks - PROT_SINK)),
            )
            valid = in_rng & (raw_pos <= cur_pos) & (raw_pos >= 0)
            valid = tl.where(is_coarse, valid & (raw_pos >= PROT_SINK) & (raw_pos < rec_start), valid)
            valid = tl.where((~is_coarse) & (~is_prot_sink), valid & (raw_pos >= PROT_SINK), valid)
            safe_pos = tl.where(valid, raw_pos, 0)

            k_tile = tl.load(k_ptr + kv_base + safe_pos[:, None] * D + offs_d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
            v_tile = tl.load(v_ptr + kv_base + safe_pos[:, None] * D + offs_d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)

            qk = tl.sum(q_mat[:, None, :] * k_tile[None, :, :], axis=2) * scaling
            qk = tl.where(valid[None, :], qk, -1e9)
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p_ij = tl.where(valid[None, :], tl.exp(qk - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p_ij, axis=1)
            acc = acc * alpha[:, None] + tl.sum(p_ij[:, :, None] * v_tile[None, :, :], axis=1)
            m_i = m_new
            s_cur += TILE_N

        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        lse_out = tl.where(l_i > 0.0, m_i + tl.log(l_safe), -1e9)
        o_out = acc / l_safe[:, None]
        tl.store(lse_part_ptr + pid_p * Hq + h_q_idx, lse_out)
        tl.store(o_part_ptr + (pid_p * Hq + h_q_idx[:, None]) * D + offs_d[None, :], o_out)


def _reduce_splitkv_partials(o_part: torch.Tensor, lse_part: torch.Tensor, hq: int, d: int, dtype: torch.dtype) -> torch.Tensor:
    m_max = lse_part.amax(dim=0, keepdim=True)
    w = torch.exp((lse_part - m_max).clamp_min(-80.0)) * (lse_part > -1e8).float()
    out = (w.unsqueeze(-1) * o_part).sum(dim=0) / w.sum(dim=0).clamp_min(1e-12).unsqueeze(-1)
    return out.view(1, hq, 1, d).to(dtype)


def fused_gqa_splitkv_dense_bf16_attention(
    *,
    q: torch.Tensor,           # [1, Hq, 1, D]
    k_buf: torch.Tensor,       # [1, Hkv, MAX_S, D]
    v_buf: torch.Tensor,       # [1, Hkv, MAX_S, D]
    device_pos: torch.Tensor,  # [1] int64
    scaling: float,
    p_splits: int = 32,
    o_part_buf: torch.Tensor | None = None,
    lse_part_buf: torch.Tensor | None = None,
    use_triton: bool = True,
) -> tuple[torch.Tensor, bool]:
    """Zero-replication GQA Split-KV BF16 Dense decode attention (CUDA-Graph safe)."""
    _b, hq, _tq, d = q.shape
    hkv, max_s = int(k_buf.shape[1]), int(k_buf.shape[2])
    n_rep = hq // hkv
    p_use = max(1, int(p_splits))
    if use_triton and _TRITON_AVAILABLE and q.is_cuda and (d & (d - 1)) == 0 and (n_rep & (n_rep - 1)) == 0:
        q_b = q[0, :, 0, :].to(torch.bfloat16).contiguous()
        o_p = o_part_buf[:p_use] if (o_part_buf is not None and o_part_buf.shape[0] >= p_use and o_part_buf.shape[1] == hq and o_part_buf.shape[2] == d) else torch.empty((p_use, hq, d), device=q.device, dtype=torch.float32)
        lse_p = lse_part_buf[:p_use] if (lse_part_buf is not None and lse_part_buf.shape[0] >= p_use and lse_part_buf.shape[1] == hq) else torch.empty((p_use, hq), device=q.device, dtype=torch.float32)
        _triton_gqa_splitkv_dense_bf16_kernel[(p_use, hkv)](
            q_b, k_buf, v_buf, device_pos, o_p, lse_p,
            MAX_S=max_s, P_SPLITS=p_use, TILE_N=32,
            Hq=hq, Hkv=hkv, N_REP=n_rep, D=d, scaling=float(scaling),
            num_stages=2, num_warps=4,
        )
        return _reduce_splitkv_partials(o_p, lse_p, hq, d, q.dtype), True

    # Exact PyTorch reference
    n_val = int(device_pos.item()) + 1
    ke = k_buf[:, :, :n_val, :].float().repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_buf[:, :, :n_val, :].float()
    ve = v_buf[:, :, :n_val, :].float().repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_buf[:, :, :n_val, :].float()
    probs = torch.softmax(torch.matmul(q.float(), ke.transpose(-1, -2)) * float(scaling), dim=-1)
    return torch.matmul(probs, ve).to(q.dtype), False


def fused_gqa_splitkv_dense_kivi_k8v8_attention(
    *,
    q: torch.Tensor,
    qslot: Any,                # _StaticQuantizedDualSlot (k_bits==8, v_bits==8)
    device_pos: torch.Tensor,
    scaling: float,
    p_splits: int = 32,
    o_part_buf: torch.Tensor | None = None,
    lse_part_buf: torch.Tensor | None = None,
    use_triton: bool = True,
) -> tuple[torch.Tensor, bool]:
    """Zero-replication GQA Split-KV Dense attention directly over INT8 KIVI K8V8 cache (Track F Arm A1)."""
    _b, hq, _tq, d = q.shape
    hkv = int(qslot.sink_k.shape[1])
    n_rep = hq // hkv
    p_use = max(1, int(p_splits))
    if use_triton and _TRITON_AVAILABLE and q.is_cuda and qslot.k_bits == 8 and qslot.v_bits == 8 and (d & (d - 1)) == 0 and (n_rep & (n_rep - 1)) == 0:
        q_b = q[0, :, 0, :].to(torch.bfloat16).contiguous()
        o_p = o_part_buf[:p_use] if (o_part_buf is not None and o_part_buf.shape[0] >= p_use and o_part_buf.shape[1] == hq and o_part_buf.shape[2] == d) else torch.empty((p_use, hq, d), device=q.device, dtype=torch.float32)
        lse_p = lse_part_buf[:p_use] if (lse_part_buf is not None and lse_part_buf.shape[0] >= p_use and lse_part_buf.shape[1] == hq) else torch.empty((p_use, hq), device=q.device, dtype=torch.float32)
        _triton_gqa_splitkv_dense_kivi_k8v8_kernel[(p_use, hkv)](
            q_b, qslot.sink_k, qslot.sink_v, qslot.quant_k_q, qslot.quant_k_scale,
            qslot.quant_v_q, qslot.quant_v_scale, qslot.ring_k, qslot.ring_v,
            device_pos, qslot.quant_len_buf, o_p, lse_p,
            MAX_S=int(qslot.spec.max_seq_len), S_sink=int(qslot.sink_tokens),
            G=int(qslot.group_size), max_groups=int(qslot.max_groups), R_cap=int(qslot.ring_cap),
            P_SPLITS=p_use, TILE_N=32, Hq=hq, Hkv=hkv, N_REP=n_rep, D=d, scaling=float(scaling),
            num_stages=1, num_warps=4,
        )
        return _reduce_splitkv_partials(o_p, lse_p, hq, d, q.dtype), True

    n_val = int(device_pos.item()) + 1
    kc, vc = qslot.gather_dequantized(torch.arange(n_val, device=q.device, dtype=torch.long))
    ke = kc.float().repeat_interleave(n_rep, dim=1) if n_rep > 1 else kc.float()
    ve = vc.float().repeat_interleave(n_rep, dim=1) if n_rep > 1 else vc.float()
    probs = torch.softmax(torch.matmul(q.float(), ke.transpose(-1, -2)) * float(scaling), dim=-1)
    return torch.matmul(probs, ve).to(q.dtype), False


def fused_b3b_dual_kv_block_id_splitkv_attention(
    *,
    q: torch.Tensor,           # [1, Hq, 1, D]
    top_cb: torch.Tensor,      # [C_BLOCKS] int64
    device_pos: torch.Tensor,  # [1] int64
    scaling: float,
    block_size: int = 4,
    sink_tokens: int = 4,
    recent_tokens: int = 16,
    p_splits: int = 16,
    qslot: Any | None = None,
    k_buf: torch.Tensor | None = None,
    v_buf: torch.Tensor | None = None,
    o_part_buf: torch.Tensor | None = None,
    lse_part_buf: torch.Tensor | None = None,
    use_triton: bool = True,
) -> tuple[torch.Tensor, bool]:
    """Native GQA Dual-KV Block-ID Sparse Attention (supports BOTH INT8 `qslot` AND BF16 `k_buf/v_buf`!)."""
    _b, hq, _tq, d = q.shape
    is_quant = qslot is not None
    hkv = int(qslot.sink_k.shape[1]) if is_quant else int(k_buf.shape[1])  # type: ignore[union-attr]
    n_rep = hq // hkv
    c_blocks = int(top_cb.numel())
    total_n = c_blocks * int(block_size) + int(sink_tokens) + int(recent_tokens)
    p_use = max(1, min(int(p_splits), max(1, (total_n + 15) // 16)))

    if use_triton and _TRITON_AVAILABLE and q.is_cuda and (d & (d - 1)) == 0 and (n_rep & (n_rep - 1)) == 0:
        q_b = q[0, :, 0, :].to(torch.bfloat16).contiguous()
        o_p = o_part_buf[:p_use] if (o_part_buf is not None and o_part_buf.shape[0] >= p_use and o_part_buf.shape[1] == hq and o_part_buf.shape[2] == d) else torch.empty((p_use, hq, d), device=q.device, dtype=torch.float32)
        lse_p = lse_part_buf[:p_use] if (lse_part_buf is not None and lse_part_buf.shape[0] >= p_use and lse_part_buf.shape[1] == hq) else torch.empty((p_use, hq), device=q.device, dtype=torch.float32)
        if is_quant and qslot.k_bits == 8 and qslot.v_bits == 8:
            _triton_b3b_dual_kv_int8_block_id_splitkv_kernel[(p_use, hkv)](
                q_b, qslot.sink_k, qslot.sink_v, qslot.quant_k_q, qslot.quant_k_scale,
                qslot.quant_v_q, qslot.quant_v_scale, qslot.ring_k, qslot.ring_v,
                top_cb.contiguous(), device_pos, qslot.quant_len_buf, o_p, lse_p, c_blocks,
                MAX_S=int(qslot.spec.max_seq_len), P_SPLITS=p_use, BLOCK_R=int(block_size), TILE_N=16,
                PROT_SINK=int(sink_tokens), PROT_REC=int(recent_tokens),
                S_sink=int(qslot.sink_tokens), G=int(qslot.group_size),
                max_groups=int(qslot.max_groups), R_cap=int(qslot.ring_cap),
                Hq=hq, Hkv=hkv, N_REP=n_rep, D=d, scaling=float(scaling),
                num_stages=1, num_warps=4,
            )
            return _reduce_splitkv_partials(o_p, lse_p, hq, d, q.dtype), True
        if (not is_quant) and k_buf is not None and v_buf is not None:
            _triton_b3b_dual_kv_bf16_block_id_splitkv_kernel[(p_use, hkv)](
                q_b, k_buf, v_buf, top_cb.contiguous(), device_pos, o_p, lse_p, c_blocks,
                MAX_S=int(k_buf.shape[2]), P_SPLITS=p_use, BLOCK_R=int(block_size), TILE_N=16,
                PROT_SINK=int(sink_tokens), PROT_REC=int(recent_tokens),
                Hq=hq, Hkv=hkv, N_REP=n_rep, D=d, scaling=float(scaling),
                num_stages=1, num_warps=4,
            )
            return _reduce_splitkv_partials(o_p, lse_p, hq, d, q.dtype), True

    # Exact PyTorch CPU/CUDA reference matching kernel slot & deduplication semantics bit-for-bit!
    cur = int(device_pos.item())
    rec_start = max(0, cur + 1 - int(recent_tokens))
    offs = torch.arange(int(block_size), device=q.device, dtype=torch.long)
    coarse_pos = (top_cb.view(-1, 1) * int(block_size) + offs.view(1, -1)).reshape(-1)
    coarse_val = (coarse_pos <= cur) & (coarse_pos >= int(sink_tokens)) & (coarse_pos < rec_start)
    sink_pos = torch.arange(int(sink_tokens), device=q.device, dtype=torch.long)
    sink_val = sink_pos <= cur
    rec_pos = rec_start + torch.arange(int(recent_tokens), device=q.device, dtype=torch.long)
    rec_val = (rec_pos <= cur) & (rec_pos >= int(sink_tokens))
    all_pos = torch.cat([coarse_pos, sink_pos, rec_pos], dim=0)
    all_val = torch.cat([coarse_val, sink_val, rec_val], dim=0)
    safe_pos = torch.where(all_val, all_pos, torch.zeros_like(all_pos))
    if is_quant:
        kc, vc = qslot.gather_dequantized(safe_pos)
    else:
        assert k_buf is not None and v_buf is not None
        kc = k_buf.index_select(2, safe_pos)
        vc = v_buf.index_select(2, safe_pos)
    ke = kc.float().repeat_interleave(n_rep, dim=1) if n_rep > 1 else kc.float()
    ve = vc.float().repeat_interleave(n_rep, dim=1) if n_rep > 1 else vc.float()
    logits = torch.matmul(q.float(), ke.transpose(-1, -2)) * float(scaling)
    logits = logits.masked_fill(~all_val.view(1, 1, 1, -1), -1e9)
    probs = torch.softmax(logits, dim=-1)
    return torch.matmul(probs, ve).to(q.dtype), False
