"""Request AH/AI Track B — Competing HHSA Execution Architectures (`B1`, `B1b`, `B2`, `B2b`, `B3`, `B3b`).

Preserves Request AH's `B3` token-position Triton kernel immutably, and adds Request AI's genuine
block-ID-driven kernels (ZERO `coarse_raw / raw_pos / cand_pos / torch.cat` expansion!):
  - `B2b` (`_triton_kivi_int8_block_id_gather_no_r1_kernel`): Accepts ONLY `top_cb [c_blocks]` + live GPU
    `device_pos [1]` + `quant_len_ptr [1]`, writing `(k_out, v_out, valid_out)` directly with ZERO R1 & ZERO pos expansion!
  - `B3b` (`_triton_b3b_tensorcore_block_id_splitkv_kernel`): Accepts ONLY `top_cb [c_blocks]` + live GPU
    `device_pos [1]` + `quant_len_ptr [1]`, using `grid = (P_SPLITS, H_kv)` and **BF16 Tensor-Core `tl.dot`**
    over `[Hq_group=16, 256] @ [256, 16]` tiles (`4` blocks of `r=4` = `16` tokens!) — ZERO `cand_pos` expansion,
    ZERO `k_buf/v_buf` HBM writes, ZERO R1, AND real Hopper BF16 Tensor-Core MMA!
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch

from hhsa.kernels.triton_d512_kivi_shared_kv import apply_proportional_rope

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    _TRITON_AVAILABLE = False

ExecutionArchitecture = Literal[
    "B0_hierarchical_r1",
    "B1_direct_candidate_attn",
    "B1b_true_no_r1_direct_candidate",
    "B2_direct_block_sparse",
    "B2b_genuine_block_id_direct",
    "B3_fused_selected_block_triton",
    "B3b_tensorcore_block_id_triton",
    "diag_A1_global_attn_bypass",
    "diag_A2_precomputed_selection",
    "diag_A3_prereconstructed_kv_attn",
]


def measure_actual_effective_budget(
    *,
    cand_pos: torch.Tensor,      # [C] int64
    valid_slot: torch.Tensor,    # [C] bool
    sink_tokens: int,
    recent_tokens: int,
    tk: int,
    selected_blocks: int,
) -> dict[str, int]:
    """Request AI P0-2.3 — Exact measured per-step attention budget counters (NEVER inferred from config!)."""
    c_cap = int(cand_pos.numel())
    v_pos = cand_pos[valid_slot]
    n_valid = int(v_pos.numel())
    n_unique = int(torch.unique(v_pos).numel()) if n_valid > 0 else 0
    rec_start = max(0, int(tk) - int(recent_tokens))
    prot_mask = (v_pos < int(sink_tokens)) | (v_pos >= rec_start)
    n_prot = int(prot_mask.sum().item()) if n_valid > 0 else 0
    return {
        "selected_blocks": int(selected_blocks),
        "candidate_capacity": c_cap,
        "valid_tokens": n_valid,
        "unique_attended_tokens": n_unique,
        "duplicate_overlaps": max(0, n_valid - n_unique),
        "protected_tokens": n_prot,
        "padding_inactive_tokens": max(0, c_cap - n_valid),
    }


if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_fused_kivi_int8_selected_pos_splitkv_kernel(
        q_ptr,           # [Hq, D] fp32
        sink_p_ptr,      # [Hkv, S_sink, D] bf16/fp32
        quant_q_ptr,     # [Hkv, max_groups, G, D] int8
        quant_s_ptr,     # [Hkv, max_groups, D] fp32
        ring_p_ptr,      # [Hkv, R_cap, D] bf16/fp32
        cand_pos_ptr,    # [C] int64
        valid_ptr,       # [C] bool/uint8
        quant_len_ptr,   # [1] int64 LIVE GPU quant_len (CUDA-Graph-safe!)
        knw_ptr,         # [D] fp32
        cos_ptr,         # [max_seq, HALF_D] fp32
        sin_ptr,         # [max_seq, HALF_D] fp32
        o_part_ptr,      # [P_SPLITS, Hq, D] fp32
        lse_part_ptr,    # [P_SPLITS, Hq] fp32
        C,
        P_SPLITS: tl.constexpr,
        S_sink: tl.constexpr,
        G: tl.constexpr,
        max_groups: tl.constexpr,
        R_cap: tl.constexpr,
        Hq: tl.constexpr,
        Hkv: tl.constexpr,
        N_REP: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        scaling,
    ):
        """Immutable Request AH B3 Fused Selected-Position Triton Split-KV Kernel (`grid = (P_SPLITS, Hq)`)."""
        p_id = tl.program_id(0)
        h_q = tl.program_id(1)
        h_kv = h_q // N_REP

        chunk = (C + P_SPLITS - 1) // P_SPLITS
        c_start = p_id * chunk
        c_end = tl.minimum(c_start + chunk, C)

        d_lo = tl.arange(0, HALF_D)
        d_hi = d_lo + HALF_D

        q_lo = tl.load(q_ptr + h_q * D + d_lo).to(tl.float32)
        q_hi = tl.load(q_ptr + h_q * D + d_hi).to(tl.float32)
        kn_lo = tl.load(knw_ptr + d_lo).to(tl.float32)
        kn_hi = tl.load(knw_ptr + d_hi).to(tl.float32)
        quant_len = tl.load(quant_len_ptr).to(tl.int64)

        m_i = tl.full((), -1e9, dtype=tl.float32)
        l_i = tl.zeros((), dtype=tl.float32)
        acc_lo = tl.zeros((HALF_D,), dtype=tl.float32)
        acc_hi = tl.zeros((HALF_D,), dtype=tl.float32)

        for c_idx in range(c_start, c_end):
            is_val = tl.load(valid_ptr + c_idx) != 0
            if is_val:
                pos = tl.load(cand_pos_ptr + c_idx).to(tl.int64)
                is_sink = pos < S_sink
                rel = tl.maximum(pos - S_sink, 0)
                is_quant = (~is_sink) & (rel < quant_len)

                if is_sink:
                    s_base = (h_kv * S_sink + pos) * D
                    p_lo = tl.load(sink_p_ptr + s_base + d_lo).to(tl.float32)
                    p_hi = tl.load(sink_p_ptr + s_base + d_hi).to(tl.float32)
                elif is_quant:
                    grp_idx = tl.minimum(rel // G, max_groups - 1)
                    in_grp = rel % G
                    q_base = ((h_kv * max_groups + grp_idx) * G + in_grp) * D
                    sc_base = (h_kv * max_groups + grp_idx) * D
                    p_lo = tl.load(quant_q_ptr + q_base + d_lo).to(tl.float32) * tl.load(quant_s_ptr + sc_base + d_lo).to(tl.float32)
                    p_hi = tl.load(quant_q_ptr + q_base + d_hi).to(tl.float32) * tl.load(quant_s_ptr + sc_base + d_hi).to(tl.float32)
                else:
                    ring_idx = rel % R_cap
                    r_base = (h_kv * R_cap + ring_idx) * D
                    p_lo = tl.load(ring_p_ptr + r_base + d_lo).to(tl.float32)
                    p_hi = tl.load(ring_p_ptr + r_base + d_hi).to(tl.float32)

                mean_sq = (tl.sum(p_lo * p_lo, axis=0) + tl.sum(p_hi * p_hi, axis=0)) / D
                inv_rms = tl.rsqrt(mean_sq + 1e-6)
                v_lo = p_lo * inv_rms
                v_hi = p_hi * inv_rms

                cos_v = tl.load(cos_ptr + pos * HALF_D + d_lo).to(tl.float32)
                sin_v = tl.load(sin_ptr + pos * HALF_D + d_lo).to(tl.float32)
                kn_p_lo = v_lo * kn_lo
                kn_p_hi = v_hi * kn_hi
                k_lo = kn_p_lo * cos_v - kn_p_hi * sin_v
                k_hi = kn_p_hi * cos_v + kn_p_lo * sin_v

                sc = (tl.sum(q_lo * k_lo, axis=0) + tl.sum(q_hi * k_hi, axis=0)) * scaling
                m_new = tl.maximum(m_i, sc)
                alpha = tl.exp(m_i - m_new)
                beta = tl.exp(sc - m_new)
                l_i = l_i * alpha + beta
                acc_lo = acc_lo * alpha + beta * v_lo
                acc_hi = acc_hi * alpha + beta * v_hi
                m_i = m_new

        has_any = l_i > 0.0
        inv_l = tl.where(has_any, 1.0 / tl.maximum(l_i, 1e-12), 0.0)
        lse_out = tl.where(has_any, m_i + tl.log(tl.maximum(l_i, 1e-12)), -1e9)
        o_base = (p_id * Hq + h_q) * D
        tl.store(o_part_ptr + o_base + d_lo, acc_lo * inv_l)
        tl.store(o_part_ptr + o_base + d_hi, acc_hi * inv_l)
        tl.store(lse_part_ptr + p_id * Hq + h_q, lse_out)

    @triton.jit
    def _triton_kivi_int8_block_id_gather_no_r1_kernel(
        sink_p_ptr,      # [Hkv, S_sink, D]
        quant_q_ptr,     # [Hkv, max_groups, G, D] int8
        quant_s_ptr,     # [Hkv, max_groups, D] fp32
        ring_p_ptr,      # [Hkv, R_cap, D]
        top_cb_ptr,      # [C_BLOCKS] int64 SELECTED BLOCK IDs ONLY! (ZERO cand_pos expansion!)
        device_pos_ptr,  # [1] int64 LIVE GPU query position (tk = device_pos + 1)
        quant_len_ptr,   # [1] int64 LIVE GPU quant_len
        knw_ptr,         # [D] fp32
        cos_ptr,         # [max_seq, HALF_D] fp32
        sin_ptr,         # [max_seq, HALF_D] fp32
        k_out_ptr,       # [Hkv, TOTAL_SLOTS, D] bf16/fp32
        v_out_ptr,       # [Hkv, TOTAL_SLOTS, D] bf16/fp32
        valid_out_ptr,   # [TOTAL_SLOTS] uint8
        C_BLOCKS,
        BLOCK_R: tl.constexpr,
        PROT_SINK: tl.constexpr,
        PROT_REC: tl.constexpr,
        S_sink: tl.constexpr,
        G: tl.constexpr,
        max_groups: tl.constexpr,
        R_cap: tl.constexpr,
        Hkv: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        """Request AI P0-2.2 `B2b` Genuine Block-ID Gather-Only Kernel (ZERO R1, ZERO Q loads, ZERO cand_pos!)."""
        slot_id = tl.program_id(0)
        coarse_n = C_BLOCKS * BLOCK_R
        dev_pos = tl.load(device_pos_ptr).to(tl.int64)
        tk = dev_pos + 1
        rec_start = tl.maximum(tk - PROT_REC, 0)
        quant_len = tl.load(quant_len_ptr).to(tl.int64)

        if slot_id < coarse_n:
            b_idx = slot_id // BLOCK_R
            in_b = slot_id % BLOCK_R
            blk_id = tl.load(top_cb_ptr + b_idx).to(tl.int64)
            raw_pos = blk_id * BLOCK_R + in_b
            is_val = (raw_pos < tk) & (raw_pos >= PROT_SINK) & (raw_pos < rec_start)
        elif slot_id < coarse_n + PROT_SINK:
            raw_pos = (slot_id - coarse_n).to(tl.int64)
            is_val = raw_pos < tk
        else:
            raw_pos = rec_start + (slot_id - coarse_n - PROT_SINK).to(tl.int64)
            is_val = (raw_pos >= PROT_SINK) & (raw_pos < tk)

        tl.store(valid_out_ptr + slot_id, is_val.to(tl.uint8))
        pos = tl.minimum(tl.maximum(raw_pos, 0), dev_pos)

        d_lo = tl.arange(0, HALF_D)
        d_hi = d_lo + HALF_D
        cos_v = tl.load(cos_ptr + pos * HALF_D + d_lo).to(tl.float32)
        sin_v = tl.load(sin_ptr + pos * HALF_D + d_lo).to(tl.float32)
        kn_lo = tl.load(knw_ptr + d_lo).to(tl.float32)
        kn_hi = tl.load(knw_ptr + d_hi).to(tl.float32)

        is_sink = pos < S_sink
        rel = tl.maximum(pos - S_sink, 0)
        is_quant = (~is_sink) & (rel < quant_len)
        grp_idx = tl.minimum(rel // G, max_groups - 1)
        in_grp = rel % G
        ring_idx = rel % R_cap
        total_slots = coarse_n + PROT_SINK + PROT_REC

        for h_kv in range(Hkv):
            if is_sink:
                s_base = (h_kv * S_sink + pos) * D
                p_lo = tl.load(sink_p_ptr + s_base + d_lo).to(tl.float32)
                p_hi = tl.load(sink_p_ptr + s_base + d_hi).to(tl.float32)
            elif is_quant:
                q_base = ((h_kv * max_groups + grp_idx) * G + in_grp) * D
                sc_base = (h_kv * max_groups + grp_idx) * D
                p_lo = tl.load(quant_q_ptr + q_base + d_lo).to(tl.float32) * tl.load(quant_s_ptr + sc_base + d_lo).to(tl.float32)
                p_hi = tl.load(quant_q_ptr + q_base + d_hi).to(tl.float32) * tl.load(quant_s_ptr + sc_base + d_hi).to(tl.float32)
            else:
                r_base = (h_kv * R_cap + ring_idx) * D
                p_lo = tl.load(ring_p_ptr + r_base + d_lo).to(tl.float32)
                p_hi = tl.load(ring_p_ptr + r_base + d_hi).to(tl.float32)

            mean_sq = (tl.sum(p_lo * p_lo, axis=0) + tl.sum(p_hi * p_hi, axis=0)) / D
            inv_rms = tl.rsqrt(mean_sq + 1e-6)
            v_lo = p_lo * inv_rms
            v_hi = p_hi * inv_rms
            out_base = (h_kv * total_slots + slot_id) * D
            tl.store(v_out_ptr + out_base + d_lo, v_lo)
            tl.store(v_out_ptr + out_base + d_hi, v_hi)

            kn_p_lo = v_lo * kn_lo
            kn_p_hi = v_hi * kn_hi
            k_lo = kn_p_lo * cos_v - kn_p_hi * sin_v
            k_hi = kn_p_hi * cos_v + kn_p_lo * sin_v
            tl.store(k_out_ptr + out_base + d_lo, k_lo)
            tl.store(k_out_ptr + out_base + d_hi, k_hi)

    @triton.jit
    def _triton_b3b_tensorcore_block_id_splitkv_kernel(
        q_ptr,           # [Hq, D] bf16
        sink_p_ptr,      # [Hkv, S_sink, D] bf16
        quant_q_ptr,     # [Hkv, max_groups, G, D] int8
        quant_s_ptr,     # [Hkv, max_groups, D] fp32
        ring_p_ptr,      # [Hkv, R_cap, D] bf16
        top_cb_ptr,      # [C_BLOCKS] int64 SELECTED BLOCK IDs ONLY!
        device_pos_ptr,  # [1] int64 LIVE GPU query pos
        quant_len_ptr,   # [1] int64 LIVE GPU quant_len
        knw_ptr,         # [D] fp32
        cos_ptr,         # [max_seq, HALF_D] fp32
        sin_ptr,         # [max_seq, HALF_D] fp32
        o_part_ptr,      # [P_SPLITS, Hq, D] fp32
        lse_part_ptr,    # [P_SPLITS, Hq] fp32
        C_BLOCKS,
        P_SPLITS: tl.constexpr,
        BLOCK_R: tl.constexpr,
        TILE_N: tl.constexpr,  # 16 tokens per Tensor-Core MMA tile!
        PROT_SINK: tl.constexpr,
        PROT_REC: tl.constexpr,
        S_sink: tl.constexpr,
        G: tl.constexpr,
        max_groups: tl.constexpr,
        R_cap: tl.constexpr,
        Hq: tl.constexpr,
        Hkv: tl.constexpr,
        N_REP: tl.constexpr,   # 16 on Gemma 4 -> exact MMA M=16!
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        scaling,
    ):
        """Request AI Track B `B3b` Genuine Block-ID Fused BF16 Tensor-Core (`tl.dot`) Split-KV Kernel!

        Grid = `(P_SPLITS, Hkv)`:
          - Loads ALL `N_REP = 16` query heads `[16, HALF_D]` (BF16) ONCE into registers!
          - Addresses tokens directly from `top_cb [C_BLOCKS]` + protected sink/recent (ZERO `cand_pos` expansion!).
          - Processes `TILE_N = 16` tokens at a time via **Hopper BF16 Tensor-Core `tl.dot([16, 256], [256, 16])`**
            for BOTH `Q @ K^T` AND `P @ V` — ZERO intermediate `k_buf/v_buf` HBM writes!
        """
        p_id = tl.program_id(0)
        h_kv = tl.program_id(1)
        coarse_n = C_BLOCKS * BLOCK_R
        total_n = coarse_n + PROT_SINK + PROT_REC

        dev_pos = tl.load(device_pos_ptr).to(tl.int64)
        tk = dev_pos + 1
        rec_start = tl.maximum(tk - PROT_REC, 0)
        quant_len = tl.load(quant_len_ptr).to(tl.int64)

        chunk_tiles = ((total_n + TILE_N - 1) // TILE_N + P_SPLITS - 1) // P_SPLITS
        t_start = p_id * chunk_tiles * TILE_N
        t_end = tl.minimum(t_start + chunk_tiles * TILE_N, total_n)

        d_lo = tl.arange(0, HALF_D)
        d_hi = d_lo + HALF_D
        hq_offs = h_kv * N_REP + tl.arange(0, N_REP)  # [16]

        # Load Q [16, HALF_D] BF16 & k_norm_w [HALF_D] FP32 ONCE!
        q_lo = tl.load(q_ptr + hq_offs[:, None] * D + d_lo[None, :]).to(tl.bfloat16)
        q_hi = tl.load(q_ptr + hq_offs[:, None] * D + d_hi[None, :]).to(tl.bfloat16)
        kn_lo = tl.load(knw_ptr + d_lo).to(tl.float32)
        kn_hi = tl.load(knw_ptr + d_hi).to(tl.float32)

        m_i = tl.full((N_REP,), -1e9, dtype=tl.float32)
        l_i = tl.zeros((N_REP,), dtype=tl.float32)
        acc_lo = tl.zeros((N_REP, HALF_D), dtype=tl.float32)
        acc_hi = tl.zeros((N_REP, HALF_D), dtype=tl.float32)
        n_offs = tl.arange(0, TILE_N)

        for base_s in range(t_start, t_end, TILE_N):
            s_ids = base_s + n_offs  # [TILE_N]
            in_bounds = s_ids < total_n
            is_coarse = s_ids < coarse_n
            is_psink = (~is_coarse) & (s_ids < coarse_n + PROT_SINK)

            # Direct block-ID addressing in registers (ZERO cand_pos buffer!)
            b_idx = tl.minimum(s_ids // BLOCK_R, C_BLOCKS - 1)
            in_b = s_ids % BLOCK_R
            blk_id = tl.load(top_cb_ptr + b_idx, mask=is_coarse, other=0).to(tl.int64)
            pos_coarse = blk_id * BLOCK_R + in_b
            pos_psink = (s_ids - coarse_n).to(tl.int64)
            pos_prec = rec_start + (s_ids - coarse_n - PROT_SINK).to(tl.int64)

            raw_pos = tl.where(is_coarse, pos_coarse, tl.where(is_psink, pos_psink, pos_prec))
            val_c = (raw_pos < tk) & (raw_pos >= PROT_SINK) & (raw_pos < rec_start)
            val_s = raw_pos < tk
            val_r = (raw_pos >= PROT_SINK) & (raw_pos < tk)
            is_val = in_bounds & tl.where(is_coarse, val_c, tl.where(is_psink, val_s, val_r))
            pos = tl.minimum(tl.maximum(raw_pos, 0), dev_pos)  # [TILE_N]

            # Vectorized KIVI INT8 gather across TILE_N=16 tokens simultaneously!
            is_sink = pos < S_sink
            rel = tl.maximum(pos - S_sink, 0)
            is_quant = (~is_sink) & (rel < quant_len)
            grp_idx = tl.minimum(rel // G, max_groups - 1)
            in_grp = rel % G
            ring_idx = rel % R_cap

            s_off = (h_kv * S_sink + tl.minimum(pos, S_sink - 1)) * D
            p_s_lo = tl.load(sink_p_ptr + s_off[:, None] + d_lo[None, :], mask=is_sink[:, None], other=0.0).to(tl.float32)
            p_s_hi = tl.load(sink_p_ptr + s_off[:, None] + d_hi[None, :], mask=is_sink[:, None], other=0.0).to(tl.float32)

            q_off = ((h_kv * max_groups + grp_idx) * G + in_grp) * D
            sc_off = (h_kv * max_groups + grp_idx) * D
            p_q_lo = tl.load(quant_q_ptr + q_off[:, None] + d_lo[None, :], mask=is_quant[:, None], other=0).to(tl.float32) * tl.load(quant_s_ptr + sc_off[:, None] + d_lo[None, :], mask=is_quant[:, None], other=0.0).to(tl.float32)
            p_q_hi = tl.load(quant_q_ptr + q_off[:, None] + d_hi[None, :], mask=is_quant[:, None], other=0).to(tl.float32) * tl.load(quant_s_ptr + sc_off[:, None] + d_hi[None, :], mask=is_quant[:, None], other=0.0).to(tl.float32)

            is_ring = (~is_sink) & (~is_quant)
            r_off = (h_kv * R_cap + ring_idx) * D
            p_r_lo = tl.load(ring_p_ptr + r_off[:, None] + d_lo[None, :], mask=is_ring[:, None], other=0.0).to(tl.float32)
            p_r_hi = tl.load(ring_p_ptr + r_off[:, None] + d_hi[None, :], mask=is_ring[:, None], other=0.0).to(tl.float32)

            p_lo = tl.where(is_sink[:, None], p_s_lo, tl.where(is_quant[:, None], p_q_lo, p_r_lo))
            p_hi = tl.where(is_sink[:, None], p_s_hi, tl.where(is_quant[:, None], p_q_hi, p_r_hi))

            # RMSNorm -> V, k_norm + RoPE -> K [TILE_N, HALF_D]
            mean_sq = (tl.sum(p_lo * p_lo, axis=1) + tl.sum(p_hi * p_hi, axis=1)) / D
            inv_rms = tl.rsqrt(mean_sq + 1e-6)[:, None]
            v_lo = p_lo * inv_rms
            v_hi = p_hi * inv_rms

            cos_v = tl.load(cos_ptr + pos[:, None] * HALF_D + d_lo[None, :]).to(tl.float32)
            sin_v = tl.load(sin_ptr + pos[:, None] * HALF_D + d_lo[None, :]).to(tl.float32)
            kn_p_lo = v_lo * kn_lo[None, :]
            kn_p_hi = v_hi * kn_hi[None, :]
            k_lo = (kn_p_lo * cos_v - kn_p_hi * sin_v).to(tl.bfloat16)
            k_hi = (kn_p_hi * cos_v + kn_p_lo * sin_v).to(tl.bfloat16)

            # REAL HOPPER BF16 TENSOR-CORE `tl.dot`: [16, 256] @ [256, 16] -> [16, 16] FP32 scores!
            sc = (tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))) * scaling
            sc = tl.where(is_val[None, :], sc, -1e9)

            tile_m = tl.max(sc, axis=1)  # [16]
            m_new = tl.maximum(m_i, tile_m)
            alpha = tl.exp(m_i - m_new)
            p_mat = tl.where(is_val[None, :], tl.exp(sc - m_new[:, None]), 0.0)  # [16, 16]
            l_i = l_i * alpha + tl.sum(p_mat, axis=1)
            p_bf16 = p_mat.to(tl.bfloat16)
            acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, v_lo.to(tl.bfloat16))
            acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, v_hi.to(tl.bfloat16))
            m_i = m_new

        has_any = l_i > 0.0
        inv_l = tl.where(has_any, 1.0 / tl.maximum(l_i, 1e-12), 0.0)[:, None]
        lse_out = tl.where(has_any, m_i + tl.log(tl.maximum(l_i, 1e-12)), -1e9)
        tl.store(o_part_ptr + (p_id * Hq + hq_offs[:, None]) * D + d_lo[None, :], acc_lo * inv_l)
        tl.store(o_part_ptr + (p_id * Hq + hq_offs[:, None]) * D + d_hi[None, :], acc_hi * inv_l)
        tl.store(lse_part_ptr + p_id * Hq + hq_offs, lse_out)


def genuine_block_id_gather_no_r1(
    *,
    scache_obj: Any,
    top_cb: torch.Tensor,          # [C_BLOCKS] int64
    device_pos: torch.Tensor,      # [1] int64
    k_norm_weight: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    block_size: int,
    sink_tokens: int,
    recent_tokens: int,
    k_out_buf: torch.Tensor,       # [1, Hkv, max_c, D]
    v_out_buf: torch.Tensor,       # [1, Hkv, max_c, D]
    valid_out_buf: torch.Tensor,   # [max_c] uint8
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Request AI P0-2.2 `B2b` Genuine Block-ID Gather-Only (ZERO R1, ZERO Q loads, ZERO cand_pos expansion!)."""
    c_blocks = int(top_cb.numel())
    total_slots = c_blocks * int(block_size) + int(sink_tokens) + int(recent_tokens)
    hkv = int(scache_obj.sink_p.shape[1])
    d = int(scache_obj.sink_p.shape[3])
    k_out = k_out_buf[:, :, :total_slots, :]
    v_out = v_out_buf[:, :, :total_slots, :]
    val_u8 = valid_out_buf[:total_slots]

    if use_triton and _TRITON_AVAILABLE and top_cb.is_cuda and (d & (d - 1)) == 0 and int(scache_obj.config.bits) == 8:
        _triton_kivi_int8_block_id_gather_no_r1_kernel[(total_slots,)](
            scache_obj.sink_p,
            scache_obj.quant_p_q,
            scache_obj.quant_p_scale,
            scache_obj.ring_p,
            top_cb.contiguous(),
            device_pos,
            scache_obj.quant_len_buf,
            k_norm_weight.float().contiguous(),
            cos_h.contiguous(),
            sin_h.contiguous(),
            k_out,
            v_out,
            val_u8,
            c_blocks,
            BLOCK_R=int(block_size),
            PROT_SINK=int(sink_tokens),
            PROT_REC=int(recent_tokens),
            S_sink=int(scache_obj.config.sink_tokens),
            G=int(scache_obj.config.group_size),
            max_groups=int(scache_obj.quant_p_q.shape[2]),
            R_cap=int(scache_obj.ring_p.shape[2]),
            Hkv=hkv,
            D=d,
            HALF_D=d // 2,
        )
        return k_out, v_out, val_u8.bool(), True

    # Exact PyTorch reference (CPU or non-INT8)
    tk = device_pos + 1
    rec_start = (tk - int(recent_tokens)).clamp_min(0)
    r = int(block_size)
    offs = torch.arange(r, device=top_cb.device, dtype=torch.long)
    coarse_raw = (top_cb.unsqueeze(-1) * r + offs.unsqueeze(0)).reshape(-1)
    c_val = (coarse_raw < tk) & (coarse_raw >= int(sink_tokens)) & (coarse_raw < rec_start)
    s_pos = torch.arange(int(sink_tokens), device=top_cb.device, dtype=torch.long)
    s_val = s_pos < tk
    r_pos = rec_start + torch.arange(int(recent_tokens), device=top_cb.device, dtype=torch.long)
    r_val = (r_pos >= int(sink_tokens)) & (r_pos < tk)
    raw = torch.cat([coarse_raw, s_pos, r_pos], dim=0)
    val = torch.cat([c_val, s_val, r_val], dim=0)
    pos = torch.minimum(raw.clamp_min(0), device_pos)
    p_c = scache_obj.gather_dequantized_p(pos).float()
    rms = torch.rsqrt(p_c.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    vc = p_c * rms
    kc = apply_proportional_rope(
        vc * k_norm_weight.float().view(1, 1, 1, d),
        cos_h[pos].view(1, 1, total_slots, d // 2),
        sin_h[pos].view(1, 1, total_slots, d // 2),
    )
    k_out.copy_(kc.to(k_out.dtype))
    v_out.copy_(vc.to(v_out.dtype))
    return k_out, v_out, val, False


def fused_b3b_tensorcore_block_id_splitkv_attention(
    *,
    q: torch.Tensor,            # [1, Hq, 1, D]
    scache_obj: Any,            # KiviSharedProjectionKVCache (bits=8)
    top_cb: torch.Tensor,       # [C_BLOCKS] int64 SELECTED BLOCK IDs ONLY!
    device_pos: torch.Tensor,   # [1] int64
    k_norm_weight: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    scaling: float,
    block_size: int = 4,
    sink_tokens: int = 4,
    recent_tokens: int = 16,
    p_splits: int = 32,
    o_part_buf: torch.Tensor | None = None,
    lse_part_buf: torch.Tensor | None = None,
    use_triton: bool = True,
) -> tuple[torch.Tensor, bool]:
    """Request AI Track B `B3b` Genuine Block-ID BF16 Tensor-Core (`tl.dot`) Fused Split-KV Attention!"""
    _b, hq, _tq, d = q.shape
    hkv = int(scache_obj.sink_p.shape[1])
    n_rep = hq // hkv
    c_blocks = int(top_cb.numel())
    total_n = c_blocks * int(block_size) + int(sink_tokens) + int(recent_tokens)
    p_use = max(1, min(int(p_splits), max(1, (total_n + 15) // 16)))

    if (
        use_triton
        and _TRITON_AVAILABLE
        and q.is_cuda
        and (d & (d - 1)) == 0
        and n_rep >= 16
        and (n_rep & (n_rep - 1)) == 0
        and int(scache_obj.config.bits) == 8
        and int(scache_obj.config.sink_tokens) > 0
    ):
        q_bf16 = q[0, :, 0, :].to(torch.bfloat16).contiguous()
        knw_f = k_norm_weight.float().contiguous()
        o_part = (
            o_part_buf[:p_use]
            if (o_part_buf is not None and o_part_buf.shape[0] >= p_use and o_part_buf.shape[1] == hq and o_part_buf.shape[2] == d)
            else torch.empty((p_use, hq, d), device=q.device, dtype=torch.float32)
        )
        lse_part = (
            lse_part_buf[:p_use]
            if (lse_part_buf is not None and lse_part_buf.shape[0] >= p_use and lse_part_buf.shape[1] == hq)
            else torch.empty((p_use, hq), device=q.device, dtype=torch.float32)
        )
        _triton_b3b_tensorcore_block_id_splitkv_kernel[(p_use, hkv)](
            q_bf16,
            scache_obj.sink_p,
            scache_obj.quant_p_q,
            scache_obj.quant_p_scale,
            scache_obj.ring_p,
            top_cb.contiguous(),
            device_pos,
            scache_obj.quant_len_buf,
            knw_f,
            cos_h.contiguous(),
            sin_h.contiguous(),
            o_part,
            lse_part,
            c_blocks,
            P_SPLITS=p_use,
            BLOCK_R=int(block_size),
            TILE_N=16,
            PROT_SINK=int(sink_tokens),
            PROT_REC=int(recent_tokens),
            S_sink=int(scache_obj.config.sink_tokens),
            G=int(scache_obj.config.group_size),
            max_groups=int(scache_obj.quant_p_q.shape[2]),
            R_cap=int(scache_obj.ring_p.shape[2]),
            Hq=hq,
            Hkv=hkv,
            N_REP=n_rep,
            D=d,
            HALF_D=d // 2,
            scaling=float(scaling),
            num_stages=1,
            num_warps=4,
        )
        m_max = lse_part.amax(dim=0, keepdim=True)
        w = torch.exp((lse_part - m_max).clamp_min(-80.0)) * (lse_part > -1e8).float()
        out = (w.unsqueeze(-1) * o_part).sum(dim=0) / w.sum(dim=0).clamp_min(1e-12).unsqueeze(-1)
        return out.view(1, hq, 1, d).to(q.dtype), True

    # Exact PyTorch reference
    k_tmp = torch.empty((1, hkv, total_n, d), device=q.device, dtype=torch.float32)
    v_tmp = torch.empty((1, hkv, total_n, d), device=q.device, dtype=torch.float32)
    val_tmp = torch.empty((total_n,), device=q.device, dtype=torch.uint8)
    kc, vc, val, _ = genuine_block_id_gather_no_r1(
        scache_obj=scache_obj, top_cb=top_cb, device_pos=device_pos,
        k_norm_weight=k_norm_weight, cos_h=cos_h, sin_h=sin_h,
        block_size=block_size, sink_tokens=sink_tokens, recent_tokens=recent_tokens,
        k_out_buf=k_tmp, v_out_buf=v_tmp, valid_out_buf=val_tmp, use_triton=False,
    )
    k_e = kc.repeat_interleave(n_rep, dim=1) if n_rep > 1 else kc
    v_e = vc.repeat_interleave(n_rep, dim=1) if n_rep > 1 else vc
    logits = torch.matmul(q.float(), k_e.transpose(-1, -2)) * float(scaling)
    logits = logits.masked_fill(~val.view(1, 1, 1, total_n), -1e9)
    probs = torch.softmax(logits, dim=-1)
    return torch.matmul(probs, v_e).to(q.dtype), False


def fused_kivi_int8_selected_splitkv_attention(
    *,
    q: torch.Tensor,            # [1, Hq, 1, D]
    scache_obj: Any,            # KiviSharedProjectionKVCache (bits=8)
    cand_pos: torch.Tensor,     # [C] int64
    valid_slot: torch.Tensor,   # [C] bool
    k_norm_weight: torch.Tensor,# [D]
    cos_h: torch.Tensor,        # [max_seq, D//2]
    sin_h: torch.Tensor,        # [max_seq, D//2]
    scaling: float,
    p_splits: int = 32,
    o_part_buf: torch.Tensor | None = None,
    lse_part_buf: torch.Tensor | None = None,
    use_triton: bool = True,
) -> tuple[torch.Tensor, bool]:
    """Immutable Request AH B3 Fused Selected-Position Split-KV Attention."""
    _b, hq, _tq, d = q.shape
    hkv = int(scache_obj.sink_p.shape[1])
    n_rep = hq // hkv
    c_len = int(cand_pos.numel())
    p_use = max(1, min(int(p_splits), max(1, c_len)))

    if (
        use_triton
        and _TRITON_AVAILABLE
        and q.is_cuda
        and (d & (d - 1)) == 0
        and int(scache_obj.config.bits) == 8
        and int(scache_obj.config.sink_tokens) > 0
    ):
        qf = q[0, :, 0, :].float().contiguous()
        knw_f = k_norm_weight.float().contiguous()
        val_u8 = valid_slot.to(torch.uint8).contiguous()
        o_part = (
            o_part_buf[:p_use]
            if (o_part_buf is not None and o_part_buf.shape[0] >= p_use and o_part_buf.shape[1] == hq and o_part_buf.shape[2] == d)
            else torch.empty((p_use, hq, d), device=q.device, dtype=torch.float32)
        )
        lse_part = (
            lse_part_buf[:p_use]
            if (lse_part_buf is not None and lse_part_buf.shape[0] >= p_use and lse_part_buf.shape[1] == hq)
            else torch.empty((p_use, hq), device=q.device, dtype=torch.float32)
        )
        _triton_fused_kivi_int8_selected_pos_splitkv_kernel[(p_use, hq)](
            qf,
            scache_obj.sink_p,
            scache_obj.quant_p_q,
            scache_obj.quant_p_scale,
            scache_obj.ring_p,
            cand_pos.contiguous(),
            val_u8,
            scache_obj.quant_len_buf,
            knw_f,
            cos_h.contiguous(),
            sin_h.contiguous(),
            o_part,
            lse_part,
            c_len,
            P_SPLITS=p_use,
            S_sink=int(scache_obj.config.sink_tokens),
            G=int(scache_obj.config.group_size),
            max_groups=int(scache_obj.quant_p_q.shape[2]),
            R_cap=int(scache_obj.ring_p.shape[2]),
            Hq=hq,
            Hkv=hkv,
            N_REP=n_rep,
            D=d,
            HALF_D=d // 2,
            scaling=float(scaling),
            num_stages=1,
            num_warps=4,
        )
        m_max = lse_part.amax(dim=0, keepdim=True)
        w = torch.exp((lse_part - m_max).clamp_min(-80.0)) * (lse_part > -1e8).float()
        out = (w.unsqueeze(-1) * o_part).sum(dim=0) / w.sum(dim=0).clamp_min(1e-12).unsqueeze(-1)
        return out.view(1, hq, 1, d).to(q.dtype), True

    p_c = scache_obj.gather_dequantized_p(cand_pos).float()
    rms = torch.rsqrt(p_c.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    v_c = p_c * rms
    k_c = apply_proportional_rope(
        v_c * k_norm_weight.float().view(1, 1, 1, d),
        cos_h[cand_pos].view(1, 1, c_len, d // 2),
        sin_h[cand_pos].view(1, 1, c_len, d // 2),
    )
    k_e = k_c.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_c
    v_e = v_c.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_c
    logits = torch.matmul(q.float(), k_e.transpose(-1, -2)) * float(scaling)
    logits = logits.masked_fill(~valid_slot.view(1, 1, 1, c_len), -1e9)
    probs = torch.softmax(logits, dim=-1)
    return torch.matmul(probs, v_e).to(q.dtype), False
