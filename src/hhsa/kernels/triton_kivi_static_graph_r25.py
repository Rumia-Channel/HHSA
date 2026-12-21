"""R25 — Zero-Spill Target Register-Tiled (D=256 -> 2x128) K8V4 Kernels for Fair GQA-1 / GQA-2 / GQA-4 Comparison.

STRICT PRESERVATION RULE:
  - `src/hhsa/kernels/triton_kivi_static_graph.py` (`ref`) is preserved 100% UNTOUCHED.
  - `src/hhsa/kernels/triton_kivi_static_graph_opt.py` (`opt_v1`, `opt_v2`) is preserved 100% UNTOUCHED
    as the formal b8834d1 comparison baseline (`opt_v2_gqa2_bk16 @ Split-K=32`).
  - All R25 kernels live behind independent feature-flag variants:
      `r25_gqa1_d128`, `r25_gqa2_d128`, `r25_gqa4_d128`.

DESIGN PRINCIPLES (Targeting registers < 128, spills = 0; fair GQA-1 vs GQA-2 vs GQA-4 comparison):
  1. D=256 -> 2x128 Sequential Register Tiling (`HALF_D = 128`, `QTR_D = 64` packed V4 bytes):
     Never holds a `[BLOCK_K, 256]` FP32 K tile or `[BLOCK_K, 128]` packed V4 tile simultaneously live.
     Each K half (`0..127`, `128..255`) is loaded, dequantized, reduced into scalar Q·K scores, and dead
     before the next half loads. Each V4 half (`0..63` bytes = dims `0..127`; `64..127` bytes = dims
     `128..255`) is loaded, unpacked into even/odd nibbles, accumulated into separate register tiles,
     and dead before the next half loads.
  2. Tile-uniform quantized-only fast path (`any_non_quant`): skips sink & ring loads on >98% of tiles.
  3. Vectorized packed V4 nibble unpacking + metadata reuse (loads `v_sc`/`v_zp` once per V group).
  4. Configurable `BLOCK_K`, `num_warps`, `num_stages`, and `Split-K` (`8, 16, 32, 64`).
  5. Reuses exact `KiviSplitKWorkspace` & `_static_kivi_sparse_attn_splitk_reduce_kernel` (100% CUDA-Graph safe).
"""

from __future__ import annotations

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
    from hhsa.kernels.triton_kivi_static_graph import _static_kivi_sparse_attn_splitk_reduce_kernel

    @triton.jit
    def _r25_k8v4_gqa1_d128_stage1_kernel(
        Q_ptr,
        SINK_K_ptr, SINK_V_ptr,
        KQ_P_ptr, KQ_S_ptr, KQ_Z_ptr,
        VQ_P_ptr, VQ_S_ptr, VQ_Z_ptr,
        RES_K_ptr, RES_V_ptr,
        SLOTS_ptr,
        TOTAL_LEN_ptr, QUANT_LEN_ptr,
        PARTIAL_ACC_ptr, PARTIAL_M_ptr, PARTIAL_L_ptr,
        sqh, sqd,
        skh, sks, skd,
        svh, svs, svd,
        kqh, kqg, kqo, kqd,
        kqsh, kqsg, kqsd,
        kqzh, kqzg, kqzd,
        vqh, vqt, vqg, vqo,
        vqsh, vqst, vqsg,
        vqzh, vqzt, vqzg,
        rkh, rkt, rkd,
        rvh, rvt, rvd,
        ssel,
        pah, pas, pad,
        pmh, pms,
        plh, pls,
        n_rep, ksel, split_len, scale,
        SINK_LEN: tl.constexpr,
        R_CAP: tl.constexpr,
        K_GROUP_SIZE: tl.constexpr,
        V_GROUP_SIZE: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        QTR_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """R25 GQA-1 with D=256 -> 2x128 sequential register tiling (lowest register footprint)."""
        h_q = tl.program_id(0).to(tl.int64)
        split_id = tl.program_id(1).to(tl.int64)
        hkv = h_q // n_rep

        total = tl.load(TOTAL_LEN_ptr).to(tl.int64)
        quant_len = tl.load(QUANT_LEN_ptr).to(tl.int64)
        k_start = split_id * split_len
        k_end = tl.minimum(k_start + split_len, ksel)

        d0 = tl.arange(0, HALF_D).to(tl.int64)
        d1 = d0 + HALF_D
        q_lo = tl.load(Q_ptr + h_q * sqh + d0 * sqd).to(tl.float32)
        q_hi = tl.load(Q_ptr + h_q * sqh + d1 * sqd).to(tl.float32)

        q0 = tl.arange(0, QTR_D).to(tl.int64)
        ev0 = q0 * 2
        od0 = ev0 + 1
        ev1 = ev0 + HALF_D
        od1 = od0 + HALF_D
        vg0 = ev0 // V_GROUP_SIZE
        vb0 = (ev0 % V_GROUP_SIZE) // 2
        vg1 = ev1 // V_GROUP_SIZE
        vb1 = (ev1 % V_GROUP_SIZE) // 2

        m = tl.full((), float("-inf"), tl.float32)
        l = tl.full((), 0.0, tl.float32)
        a_ev0 = tl.zeros([QTR_D], dtype=tl.float32)
        a_od0 = tl.zeros([QTR_D], dtype=tl.float32)
        a_ev1 = tl.zeros([QTR_D], dtype=tl.float32)
        a_od1 = tl.zeros([QTR_D], dtype=tl.float32)

        for k0 in range(k_start, k_end, BLOCK_K):
            slot_offs = k0 + tl.arange(0, BLOCK_K)
            in_range = slot_offs < k_end
            slot = tl.load(SLOTS_ptr + slot_offs.to(tl.int64) * ssel, mask=in_range, other=-1).to(tl.int64)
            valid = in_range & (slot >= 0) & (slot < total)
            slot_safe = tl.where(valid, slot, 0)

            rel = slot_safe - SINK_LEN
            in_quant = valid & (rel >= 0) & (rel < quant_len)
            rel_q = tl.where(in_quant, rel, 0)
            q_row = in_quant[:, None]
            any_non_quant = tl.max((valid & (~in_quant)).to(tl.int32), axis=0) > 0

            k_group = rel_q // K_GROUP_SIZE
            k_off = rel_q % K_GROUP_SIZE
            k_idx = k_group * kqg + k_off * kqo

            # K Half 0: dims [0..127]
            k0_v = (
                tl.load(KQ_P_ptr + hkv * kqh + k_idx[:, None] + d0[None, :] * kqd, mask=q_row, other=0).to(tl.float32)
                * tl.load(KQ_S_ptr + hkv * kqsh + k_group[:, None] * kqsg + d0[None, :] * kqsd, mask=q_row, other=0.0).to(tl.float32)
                + tl.load(KQ_Z_ptr + hkv * kqzh + k_group[:, None] * kqzg + d0[None, :] * kqzd, mask=q_row, other=0.0).to(tl.float32)
            )
            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                k0_v = tl.where(r_row, tl.load(RES_K_ptr + hkv * rkh + res_idx[:, None] * rkt + d0[None, :] * rkd, mask=r_row, other=0.0).to(tl.float32), k0_v)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_row = in_sink[:, None]
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    k0_v = tl.where(s_row, tl.load(SINK_K_ptr + hkv * skh + s_idx[:, None] * sks + d0[None, :] * skd, mask=s_row, other=0.0).to(tl.float32), k0_v)
            dot = tl.sum(k0_v * q_lo[None, :], axis=1)

            # K Half 1: dims [128..255]
            k1_v = (
                tl.load(KQ_P_ptr + hkv * kqh + k_idx[:, None] + d1[None, :] * kqd, mask=q_row, other=0).to(tl.float32)
                * tl.load(KQ_S_ptr + hkv * kqsh + k_group[:, None] * kqsg + d1[None, :] * kqsd, mask=q_row, other=0.0).to(tl.float32)
                + tl.load(KQ_Z_ptr + hkv * kqzh + k_group[:, None] * kqzg + d1[None, :] * kqzd, mask=q_row, other=0.0).to(tl.float32)
            )
            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                k1_v = tl.where(r_row, tl.load(RES_K_ptr + hkv * rkh + res_idx[:, None] * rkt + d1[None, :] * rkd, mask=r_row, other=0.0).to(tl.float32), k1_v)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_row = in_sink[:, None]
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    k1_v = tl.where(s_row, tl.load(SINK_K_ptr + hkv * skh + s_idx[:, None] * sks + d1[None, :] * skd, mask=s_row, other=0.0).to(tl.float32), k1_v)
            scores = tl.where(valid, (dot + tl.sum(k1_v * q_hi[None, :], axis=1)) * scale, float("-inf"))

            new_m = tl.maximum(m, tl.max(scores, axis=0))
            alpha = tl.where(m == float("-inf"), 0.0, tl.exp(m - new_m))
            p = tl.where(valid & (new_m > float("-inf")), tl.exp(scores - new_m), 0.0)
            l = l * alpha + tl.sum(p, axis=0)
            m = new_m

            # V Half 0: 64 packed bytes -> dims [0..127]
            vp0 = tl.load(VQ_P_ptr + hkv * vqh + rel_q[:, None] * vqt + vg0[None, :] * vqg + vb0[None, :] * vqo, mask=q_row, other=0).to(tl.int32)
            vs0 = tl.load(VQ_S_ptr + hkv * vqsh + rel_q[:, None] * vqst + vg0[None, :] * vqsg, mask=q_row, other=0.0).to(tl.float32)
            vz0 = tl.load(VQ_Z_ptr + hkv * vqzh + rel_q[:, None] * vqzt + vg0[None, :] * vqzg, mask=q_row, other=0.0).to(tl.float32)
            ve0 = ((vp0 & 0x0F).to(tl.float32)) * vs0 + vz0
            vo0 = (((vp0 >> 4) & 0x0F).to(tl.float32)) * vs0 + vz0
            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                ve0 = tl.where(r_row, tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + ev0[None, :] * rvd, mask=r_row, other=0.0).to(tl.float32), ve0)
                vo0 = tl.where(r_row, tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + od0[None, :] * rvd, mask=r_row, other=0.0).to(tl.float32), vo0)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_row = in_sink[:, None]
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    ve0 = tl.where(s_row, tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + ev0[None, :] * svd, mask=s_row, other=0.0).to(tl.float32), ve0)
                    vo0 = tl.where(s_row, tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + od0[None, :] * svd, mask=s_row, other=0.0).to(tl.float32), vo0)
            a_ev0 = a_ev0 * alpha + tl.sum(p[:, None] * ve0, axis=0)
            a_od0 = a_od0 * alpha + tl.sum(p[:, None] * vo0, axis=0)

            # V Half 1: 64 packed bytes -> dims [128..255]
            vp1 = tl.load(VQ_P_ptr + hkv * vqh + rel_q[:, None] * vqt + vg1[None, :] * vqg + vb1[None, :] * vqo, mask=q_row, other=0).to(tl.int32)
            vs1 = tl.load(VQ_S_ptr + hkv * vqsh + rel_q[:, None] * vqst + vg1[None, :] * vqsg, mask=q_row, other=0.0).to(tl.float32)
            vz1 = tl.load(VQ_Z_ptr + hkv * vqzh + rel_q[:, None] * vqzt + vg1[None, :] * vqzg, mask=q_row, other=0.0).to(tl.float32)
            ve1 = ((vp1 & 0x0F).to(tl.float32)) * vs1 + vz1
            vo1 = (((vp1 >> 4) & 0x0F).to(tl.float32)) * vs1 + vz1
            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                ve1 = tl.where(r_row, tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + ev1[None, :] * rvd, mask=r_row, other=0.0).to(tl.float32), ve1)
                vo1 = tl.where(r_row, tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + od1[None, :] * rvd, mask=r_row, other=0.0).to(tl.float32), vo1)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_row = in_sink[:, None]
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    ve1 = tl.where(s_row, tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + ev1[None, :] * svd, mask=s_row, other=0.0).to(tl.float32), ve1)
                    vo1 = tl.where(s_row, tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + od1[None, :] * svd, mask=s_row, other=0.0).to(tl.float32), vo1)
            a_ev1 = a_ev1 * alpha + tl.sum(p[:, None] * ve1, axis=0)
            a_od1 = a_od1 * alpha + tl.sum(p[:, None] * vo1, axis=0)

        pa = PARTIAL_ACC_ptr + h_q * pah + split_id * pas
        tl.store(pa + ev0 * pad, a_ev0)
        tl.store(pa + od0 * pad, a_od0)
        tl.store(pa + ev1 * pad, a_ev1)
        tl.store(pa + od1 * pad, a_od1)
        tl.store(PARTIAL_M_ptr + h_q * pmh + split_id * pms, m)
        tl.store(PARTIAL_L_ptr + h_q * plh + split_id * pls, l)

    @triton.jit
    def _r25_k8v4_gqa2_d128_stage1_kernel(
        Q_ptr,
        SINK_K_ptr, SINK_V_ptr,
        KQ_P_ptr, KQ_S_ptr, KQ_Z_ptr,
        VQ_P_ptr, VQ_S_ptr, VQ_Z_ptr,
        RES_K_ptr, RES_V_ptr,
        SLOTS_ptr,
        TOTAL_LEN_ptr, QUANT_LEN_ptr,
        PARTIAL_ACC_ptr, PARTIAL_M_ptr, PARTIAL_L_ptr,
        sqh, sqd,
        skh, sks, skd,
        svh, svs, svd,
        kqh, kqg, kqo, kqd,
        kqsh, kqsg, kqsd,
        kqzh, kqzg, kqzd,
        vqh, vqt, vqg, vqo,
        vqsh, vqst, vqsg,
        vqzh, vqzt, vqzg,
        rkh, rkt, rkd,
        rvh, rvt, rvd,
        ssel,
        pah, pas, pad,
        pmh, pms,
        plh, pls,
        n_rep, ksel, split_len, scale,
        SINK_LEN: tl.constexpr,
        R_CAP: tl.constexpr,
        K_GROUP_SIZE: tl.constexpr,
        V_GROUP_SIZE: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        QTR_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """R25 GQA-2 (2 Q heads/CTA) with D=256 -> 2x128 sequential register tiling."""
        pair_id = tl.program_id(0).to(tl.int64)
        split_id = tl.program_id(1).to(tl.int64)
        h_q0 = pair_id * 2
        h_q1 = h_q0 + 1
        hkv = h_q0 // n_rep

        total = tl.load(TOTAL_LEN_ptr).to(tl.int64)
        quant_len = tl.load(QUANT_LEN_ptr).to(tl.int64)
        k_start = split_id * split_len
        k_end = tl.minimum(k_start + split_len, ksel)

        d0 = tl.arange(0, HALF_D).to(tl.int64)
        d1 = d0 + HALF_D
        q0_lo = tl.load(Q_ptr + h_q0 * sqh + d0 * sqd).to(tl.float32)
        q0_hi = tl.load(Q_ptr + h_q0 * sqh + d1 * sqd).to(tl.float32)
        q1_lo = tl.load(Q_ptr + h_q1 * sqh + d0 * sqd).to(tl.float32)
        q1_hi = tl.load(Q_ptr + h_q1 * sqh + d1 * sqd).to(tl.float32)

        q0 = tl.arange(0, QTR_D).to(tl.int64)
        ev0 = q0 * 2
        od0 = ev0 + 1
        ev1 = ev0 + HALF_D
        od1 = od0 + HALF_D
        vg0 = ev0 // V_GROUP_SIZE
        vb0 = (ev0 % V_GROUP_SIZE) // 2
        vg1 = ev1 // V_GROUP_SIZE
        vb1 = (ev1 % V_GROUP_SIZE) // 2

        m0 = tl.full((), float("-inf"), tl.float32)
        l0 = tl.full((), 0.0, tl.float32)
        m1 = tl.full((), float("-inf"), tl.float32)
        l1 = tl.full((), 0.0, tl.float32)
        a0_e0 = tl.zeros([QTR_D], dtype=tl.float32)
        a0_o0 = tl.zeros([QTR_D], dtype=tl.float32)
        a0_e1 = tl.zeros([QTR_D], dtype=tl.float32)
        a0_o1 = tl.zeros([QTR_D], dtype=tl.float32)
        a1_e0 = tl.zeros([QTR_D], dtype=tl.float32)
        a1_o0 = tl.zeros([QTR_D], dtype=tl.float32)
        a1_e1 = tl.zeros([QTR_D], dtype=tl.float32)
        a1_o1 = tl.zeros([QTR_D], dtype=tl.float32)

        for k0 in range(k_start, k_end, BLOCK_K):
            slot_offs = k0 + tl.arange(0, BLOCK_K)
            in_range = slot_offs < k_end
            slot = tl.load(SLOTS_ptr + slot_offs.to(tl.int64) * ssel, mask=in_range, other=-1).to(tl.int64)
            valid = in_range & (slot >= 0) & (slot < total)
            slot_safe = tl.where(valid, slot, 0)

            rel = slot_safe - SINK_LEN
            in_quant = valid & (rel >= 0) & (rel < quant_len)
            rel_q = tl.where(in_quant, rel, 0)
            q_row = in_quant[:, None]
            any_non_quant = tl.max((valid & (~in_quant)).to(tl.int32), axis=0) > 0

            k_group = rel_q // K_GROUP_SIZE
            k_off = rel_q % K_GROUP_SIZE
            k_idx = k_group * kqg + k_off * kqo

            # K Half 0: [0..127]
            k0_v = (
                tl.load(KQ_P_ptr + hkv * kqh + k_idx[:, None] + d0[None, :] * kqd, mask=q_row, other=0).to(tl.float32)
                * tl.load(KQ_S_ptr + hkv * kqsh + k_group[:, None] * kqsg + d0[None, :] * kqsd, mask=q_row, other=0.0).to(tl.float32)
                + tl.load(KQ_Z_ptr + hkv * kqzh + k_group[:, None] * kqzg + d0[None, :] * kqzd, mask=q_row, other=0.0).to(tl.float32)
            )
            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                k0_v = tl.where(r_row, tl.load(RES_K_ptr + hkv * rkh + res_idx[:, None] * rkt + d0[None, :] * rkd, mask=r_row, other=0.0).to(tl.float32), k0_v)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_row = in_sink[:, None]
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    k0_v = tl.where(s_row, tl.load(SINK_K_ptr + hkv * skh + s_idx[:, None] * sks + d0[None, :] * skd, mask=s_row, other=0.0).to(tl.float32), k0_v)
            dot0 = tl.sum(k0_v * q0_lo[None, :], axis=1)
            dot1 = tl.sum(k0_v * q1_lo[None, :], axis=1)

            # K Half 1: [128..255]
            k1_v = (
                tl.load(KQ_P_ptr + hkv * kqh + k_idx[:, None] + d1[None, :] * kqd, mask=q_row, other=0).to(tl.float32)
                * tl.load(KQ_S_ptr + hkv * kqsh + k_group[:, None] * kqsg + d1[None, :] * kqsd, mask=q_row, other=0.0).to(tl.float32)
                + tl.load(KQ_Z_ptr + hkv * kqzh + k_group[:, None] * kqzg + d1[None, :] * kqzd, mask=q_row, other=0.0).to(tl.float32)
            )
            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                k1_v = tl.where(r_row, tl.load(RES_K_ptr + hkv * rkh + res_idx[:, None] * rkt + d1[None, :] * rkd, mask=r_row, other=0.0).to(tl.float32), k1_v)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_row = in_sink[:, None]
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    k1_v = tl.where(s_row, tl.load(SINK_K_ptr + hkv * skh + s_idx[:, None] * sks + d1[None, :] * skd, mask=s_row, other=0.0).to(tl.float32), k1_v)
            s0 = tl.where(valid, (dot0 + tl.sum(k1_v * q0_hi[None, :], axis=1)) * scale, float("-inf"))
            s1 = tl.where(valid, (dot1 + tl.sum(k1_v * q1_hi[None, :], axis=1)) * scale, float("-inf"))

            nm0 = tl.maximum(m0, tl.max(s0, axis=0))
            al0 = tl.where(m0 == float("-inf"), 0.0, tl.exp(m0 - nm0))
            p0 = tl.where(valid & (nm0 > float("-inf")), tl.exp(s0 - nm0), 0.0)
            l0 = l0 * al0 + tl.sum(p0, axis=0)
            m0 = nm0

            nm1 = tl.maximum(m1, tl.max(s1, axis=0))
            al1 = tl.where(m1 == float("-inf"), 0.0, tl.exp(m1 - nm1))
            p1 = tl.where(valid & (nm1 > float("-inf")), tl.exp(s1 - nm1), 0.0)
            l1 = l1 * al1 + tl.sum(p1, axis=0)
            m1 = nm1

            # V Half 0: dims [0..127]
            vp0 = tl.load(VQ_P_ptr + hkv * vqh + rel_q[:, None] * vqt + vg0[None, :] * vqg + vb0[None, :] * vqo, mask=q_row, other=0).to(tl.int32)
            vs0 = tl.load(VQ_S_ptr + hkv * vqsh + rel_q[:, None] * vqst + vg0[None, :] * vqsg, mask=q_row, other=0.0).to(tl.float32)
            vz0 = tl.load(VQ_Z_ptr + hkv * vqzh + rel_q[:, None] * vqzt + vg0[None, :] * vqzg, mask=q_row, other=0.0).to(tl.float32)
            ve0 = ((vp0 & 0x0F).to(tl.float32)) * vs0 + vz0
            vo0 = (((vp0 >> 4) & 0x0F).to(tl.float32)) * vs0 + vz0
            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                ve0 = tl.where(r_row, tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + ev0[None, :] * rvd, mask=r_row, other=0.0).to(tl.float32), ve0)
                vo0 = tl.where(r_row, tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + od0[None, :] * rvd, mask=r_row, other=0.0).to(tl.float32), vo0)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_row = in_sink[:, None]
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    ve0 = tl.where(s_row, tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + ev0[None, :] * svd, mask=s_row, other=0.0).to(tl.float32), ve0)
                    vo0 = tl.where(s_row, tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + od0[None, :] * svd, mask=s_row, other=0.0).to(tl.float32), vo0)
            a0_e0 = a0_e0 * al0 + tl.sum(p0[:, None] * ve0, axis=0)
            a0_o0 = a0_o0 * al0 + tl.sum(p0[:, None] * vo0, axis=0)
            a1_e0 = a1_e0 * al1 + tl.sum(p1[:, None] * ve0, axis=0)
            a1_o0 = a1_o0 * al1 + tl.sum(p1[:, None] * vo0, axis=0)

            # V Half 1: dims [128..255]
            vp1 = tl.load(VQ_P_ptr + hkv * vqh + rel_q[:, None] * vqt + vg1[None, :] * vqg + vb1[None, :] * vqo, mask=q_row, other=0).to(tl.int32)
            vs1 = tl.load(VQ_S_ptr + hkv * vqsh + rel_q[:, None] * vqst + vg1[None, :] * vqsg, mask=q_row, other=0.0).to(tl.float32)
            vz1 = tl.load(VQ_Z_ptr + hkv * vqzh + rel_q[:, None] * vqzt + vg1[None, :] * vqzg, mask=q_row, other=0.0).to(tl.float32)
            ve1 = ((vp1 & 0x0F).to(tl.float32)) * vs1 + vz1
            vo1 = (((vp1 >> 4) & 0x0F).to(tl.float32)) * vs1 + vz1
            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                ve1 = tl.where(r_row, tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + ev1[None, :] * rvd, mask=r_row, other=0.0).to(tl.float32), ve1)
                vo1 = tl.where(r_row, tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + od1[None, :] * rvd, mask=r_row, other=0.0).to(tl.float32), vo1)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_row = in_sink[:, None]
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    ve1 = tl.where(s_row, tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + ev1[None, :] * svd, mask=s_row, other=0.0).to(tl.float32), ve1)
                    vo1 = tl.where(s_row, tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + od1[None, :] * svd, mask=s_row, other=0.0).to(tl.float32), vo1)
            a0_e1 = a0_e1 * al0 + tl.sum(p0[:, None] * ve1, axis=0)
            a0_o1 = a0_o1 * al0 + tl.sum(p0[:, None] * vo1, axis=0)
            a1_e1 = a1_e1 * al1 + tl.sum(p1[:, None] * ve1, axis=0)
            a1_o1 = a1_o1 * al1 + tl.sum(p1[:, None] * vo1, axis=0)

        pa0 = PARTIAL_ACC_ptr + h_q0 * pah + split_id * pas
        tl.store(pa0 + ev0 * pad, a0_e0)
        tl.store(pa0 + od0 * pad, a0_o0)
        tl.store(pa0 + ev1 * pad, a0_e1)
        tl.store(pa0 + od1 * pad, a0_o1)
        tl.store(PARTIAL_M_ptr + h_q0 * pmh + split_id * pms, m0)
        tl.store(PARTIAL_L_ptr + h_q0 * plh + split_id * pls, l0)

        pa1 = PARTIAL_ACC_ptr + h_q1 * pah + split_id * pas
        tl.store(pa1 + ev0 * pad, a1_e0)
        tl.store(pa1 + od0 * pad, a1_o0)
        tl.store(pa1 + ev1 * pad, a1_e1)
        tl.store(pa1 + od1 * pad, a1_o1)
        tl.store(PARTIAL_M_ptr + h_q1 * pmh + split_id * pms, m1)
        tl.store(PARTIAL_L_ptr + h_q1 * plh + split_id * pls, l1)

    @triton.jit
    def _r25_k8v4_gqa4_d128_stage1_kernel(
        Q_ptr,
        SINK_K_ptr, SINK_V_ptr,
        KQ_P_ptr, KQ_S_ptr, KQ_Z_ptr,
        VQ_P_ptr, VQ_S_ptr, VQ_Z_ptr,
        RES_K_ptr, RES_V_ptr,
        SLOTS_ptr,
        TOTAL_LEN_ptr, QUANT_LEN_ptr,
        PARTIAL_ACC_ptr, PARTIAL_M_ptr, PARTIAL_L_ptr,
        sqh, sqd,
        skh, sks, skd,
        svh, svs, svd,
        kqh, kqg, kqo, kqd,
        kqsh, kqsg, kqsd,
        kqzh, kqzg, kqzd,
        vqh, vqt, vqg, vqo,
        vqsh, vqst, vqsg,
        vqzh, vqzt, vqzg,
        rkh, rkt, rkd,
        rvh, rvt, rvd,
        ssel,
        pah, pas, pad,
        pmh, pms,
        plh, pls,
        n_rep, ksel, split_len, scale,
        SINK_LEN: tl.constexpr,
        R_CAP: tl.constexpr,
        K_GROUP_SIZE: tl.constexpr,
        V_GROUP_SIZE: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        QTR_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """R25 GQA-4 (all 4 Q heads sharing 1 KV head in 1 CTA) with D=256 -> 2x128 sequential register tiling.

        Loads every K8 and packed V4 byte ONCE per KV head (2x fewer HBM KV reads than opt_v2, 4x fewer than ref).
        """
        hkv = tl.program_id(0).to(tl.int64)
        split_id = tl.program_id(1).to(tl.int64)
        hq_base = hkv * 4

        total = tl.load(TOTAL_LEN_ptr).to(tl.int64)
        quant_len = tl.load(QUANT_LEN_ptr).to(tl.int64)
        k_start = split_id * split_len
        k_end = tl.minimum(k_start + split_len, ksel)

        d0 = tl.arange(0, HALF_D).to(tl.int64)
        d1 = d0 + HALF_D
        # Explicit 4-head 1D vectors: ZERO 3D [4, BLOCK_K, 128] register blow-up!
        q0_lo = tl.load(Q_ptr + (hq_base + 0) * sqh + d0 * sqd).to(tl.float32)
        q1_lo = tl.load(Q_ptr + (hq_base + 1) * sqh + d0 * sqd).to(tl.float32)
        q2_lo = tl.load(Q_ptr + (hq_base + 2) * sqh + d0 * sqd).to(tl.float32)
        q3_lo = tl.load(Q_ptr + (hq_base + 3) * sqh + d0 * sqd).to(tl.float32)
        q0_hi = tl.load(Q_ptr + (hq_base + 0) * sqh + d1 * sqd).to(tl.float32)
        q1_hi = tl.load(Q_ptr + (hq_base + 1) * sqh + d1 * sqd).to(tl.float32)
        q2_hi = tl.load(Q_ptr + (hq_base + 2) * sqh + d1 * sqd).to(tl.float32)
        q3_hi = tl.load(Q_ptr + (hq_base + 3) * sqh + d1 * sqd).to(tl.float32)

        q0 = tl.arange(0, QTR_D).to(tl.int64)
        ev0 = q0 * 2
        od0 = ev0 + 1
        ev1 = ev0 + HALF_D
        od1 = od0 + HALF_D
        vg0 = ev0 // V_GROUP_SIZE
        vb0 = (ev0 % V_GROUP_SIZE) // 2
        vg1 = ev1 // V_GROUP_SIZE
        vb1 = (ev1 % V_GROUP_SIZE) // 2

        m0 = tl.full((), float("-inf"), tl.float32); l0 = tl.full((), 0.0, tl.float32)
        m1 = tl.full((), float("-inf"), tl.float32); l1 = tl.full((), 0.0, tl.float32)
        m2 = tl.full((), float("-inf"), tl.float32); l2 = tl.full((), 0.0, tl.float32)
        m3 = tl.full((), float("-inf"), tl.float32); l3 = tl.full((), 0.0, tl.float32)
        a0_e0 = tl.zeros([QTR_D], dtype=tl.float32); a0_o0 = tl.zeros([QTR_D], dtype=tl.float32)
        a0_e1 = tl.zeros([QTR_D], dtype=tl.float32); a0_o1 = tl.zeros([QTR_D], dtype=tl.float32)
        a1_e0 = tl.zeros([QTR_D], dtype=tl.float32); a1_o0 = tl.zeros([QTR_D], dtype=tl.float32)
        a1_e1 = tl.zeros([QTR_D], dtype=tl.float32); a1_o1 = tl.zeros([QTR_D], dtype=tl.float32)
        a2_e0 = tl.zeros([QTR_D], dtype=tl.float32); a2_o0 = tl.zeros([QTR_D], dtype=tl.float32)
        a2_e1 = tl.zeros([QTR_D], dtype=tl.float32); a2_o1 = tl.zeros([QTR_D], dtype=tl.float32)
        a3_e0 = tl.zeros([QTR_D], dtype=tl.float32); a3_o0 = tl.zeros([QTR_D], dtype=tl.float32)
        a3_e1 = tl.zeros([QTR_D], dtype=tl.float32); a3_o1 = tl.zeros([QTR_D], dtype=tl.float32)

        for k0 in range(k_start, k_end, BLOCK_K):
            slot_offs = k0 + tl.arange(0, BLOCK_K)
            in_range = slot_offs < k_end
            slot = tl.load(SLOTS_ptr + slot_offs.to(tl.int64) * ssel, mask=in_range, other=-1).to(tl.int64)
            valid = in_range & (slot >= 0) & (slot < total)
            slot_safe = tl.where(valid, slot, 0)

            rel = slot_safe - SINK_LEN
            in_quant = valid & (rel >= 0) & (rel < quant_len)
            rel_q = tl.where(in_quant, rel, 0)
            q_row = in_quant[:, None]
            any_non_quant = tl.max((valid & (~in_quant)).to(tl.int32), axis=0) > 0

            k_group = rel_q // K_GROUP_SIZE
            k_off = rel_q % K_GROUP_SIZE
            k_idx = k_group * kqg + k_off * kqo

            # K Half 0: [BLOCK_K, 128] shared across all 4 Q heads (2D only!)
            k0_v = (
                tl.load(KQ_P_ptr + hkv * kqh + k_idx[:, None] + d0[None, :] * kqd, mask=q_row, other=0).to(tl.float32)
                * tl.load(KQ_S_ptr + hkv * kqsh + k_group[:, None] * kqsg + d0[None, :] * kqsd, mask=q_row, other=0.0).to(tl.float32)
                + tl.load(KQ_Z_ptr + hkv * kqzh + k_group[:, None] * kqzg + d0[None, :] * kqzd, mask=q_row, other=0.0).to(tl.float32)
            )
            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                k0_v = tl.where(r_row, tl.load(RES_K_ptr + hkv * rkh + res_idx[:, None] * rkt + d0[None, :] * rkd, mask=r_row, other=0.0).to(tl.float32), k0_v)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_row = in_sink[:, None]
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    k0_v = tl.where(s_row, tl.load(SINK_K_ptr + hkv * skh + s_idx[:, None] * sks + d0[None, :] * skd, mask=s_row, other=0.0).to(tl.float32), k0_v)
            dot0 = tl.sum(k0_v * q0_lo[None, :], axis=1)
            dot1 = tl.sum(k0_v * q1_lo[None, :], axis=1)
            dot2 = tl.sum(k0_v * q2_lo[None, :], axis=1)
            dot3 = tl.sum(k0_v * q3_lo[None, :], axis=1)

            # K Half 1: [BLOCK_K, 128]
            k1_v = (
                tl.load(KQ_P_ptr + hkv * kqh + k_idx[:, None] + d1[None, :] * kqd, mask=q_row, other=0).to(tl.float32)
                * tl.load(KQ_S_ptr + hkv * kqsh + k_group[:, None] * kqsg + d1[None, :] * kqsd, mask=q_row, other=0.0).to(tl.float32)
                + tl.load(KQ_Z_ptr + hkv * kqzh + k_group[:, None] * kqzg + d1[None, :] * kqzd, mask=q_row, other=0.0).to(tl.float32)
            )
            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                k1_v = tl.where(r_row, tl.load(RES_K_ptr + hkv * rkh + res_idx[:, None] * rkt + d1[None, :] * rkd, mask=r_row, other=0.0).to(tl.float32), k1_v)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_row = in_sink[:, None]
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    k1_v = tl.where(s_row, tl.load(SINK_K_ptr + hkv * skh + s_idx[:, None] * sks + d1[None, :] * skd, mask=s_row, other=0.0).to(tl.float32), k1_v)
            s0 = tl.where(valid, (dot0 + tl.sum(k1_v * q0_hi[None, :], axis=1)) * scale, float("-inf"))
            s1 = tl.where(valid, (dot1 + tl.sum(k1_v * q1_hi[None, :], axis=1)) * scale, float("-inf"))
            s2 = tl.where(valid, (dot2 + tl.sum(k1_v * q2_hi[None, :], axis=1)) * scale, float("-inf"))
            s3 = tl.where(valid, (dot3 + tl.sum(k1_v * q3_hi[None, :], axis=1)) * scale, float("-inf"))

            nm0 = tl.maximum(m0, tl.max(s0, axis=0)); al0 = tl.where(m0 == float("-inf"), 0.0, tl.exp(m0 - nm0)); p0 = tl.where(valid & (nm0 > float("-inf")), tl.exp(s0 - nm0), 0.0); l0 = l0 * al0 + tl.sum(p0, axis=0); m0 = nm0
            nm1 = tl.maximum(m1, tl.max(s1, axis=0)); al1 = tl.where(m1 == float("-inf"), 0.0, tl.exp(m1 - nm1)); p1 = tl.where(valid & (nm1 > float("-inf")), tl.exp(s1 - nm1), 0.0); l1 = l1 * al1 + tl.sum(p1, axis=0); m1 = nm1
            nm2 = tl.maximum(m2, tl.max(s2, axis=0)); al2 = tl.where(m2 == float("-inf"), 0.0, tl.exp(m2 - nm2)); p2 = tl.where(valid & (nm2 > float("-inf")), tl.exp(s2 - nm2), 0.0); l2 = l2 * al2 + tl.sum(p2, axis=0); m2 = nm2
            nm3 = tl.maximum(m3, tl.max(s3, axis=0)); al3 = tl.where(m3 == float("-inf"), 0.0, tl.exp(m3 - nm3)); p3 = tl.where(valid & (nm3 > float("-inf")), tl.exp(s3 - nm3), 0.0); l3 = l3 * al3 + tl.sum(p3, axis=0); m3 = nm3

            # V Half 0: 64 packed bytes -> dims [0..127] shared across all 4 Q heads!
            vp0 = tl.load(VQ_P_ptr + hkv * vqh + rel_q[:, None] * vqt + vg0[None, :] * vqg + vb0[None, :] * vqo, mask=q_row, other=0).to(tl.int32)
            vs0 = tl.load(VQ_S_ptr + hkv * vqsh + rel_q[:, None] * vqst + vg0[None, :] * vqsg, mask=q_row, other=0.0).to(tl.float32)
            vz0 = tl.load(VQ_Z_ptr + hkv * vqzh + rel_q[:, None] * vqzt + vg0[None, :] * vqzg, mask=q_row, other=0.0).to(tl.float32)
            ve0 = ((vp0 & 0x0F).to(tl.float32)) * vs0 + vz0
            vo0 = (((vp0 >> 4) & 0x0F).to(tl.float32)) * vs0 + vz0
            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                ve0 = tl.where(r_row, tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + ev0[None, :] * rvd, mask=r_row, other=0.0).to(tl.float32), ve0)
                vo0 = tl.where(r_row, tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + od0[None, :] * rvd, mask=r_row, other=0.0).to(tl.float32), vo0)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_row = in_sink[:, None]
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    ve0 = tl.where(s_row, tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + ev0[None, :] * svd, mask=s_row, other=0.0).to(tl.float32), ve0)
                    vo0 = tl.where(s_row, tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + od0[None, :] * svd, mask=s_row, other=0.0).to(tl.float32), vo0)
            a0_e0 = a0_e0 * al0 + tl.sum(p0[:, None] * ve0, axis=0); a0_o0 = a0_o0 * al0 + tl.sum(p0[:, None] * vo0, axis=0)
            a1_e0 = a1_e0 * al1 + tl.sum(p1[:, None] * ve0, axis=0); a1_o0 = a1_o0 * al1 + tl.sum(p1[:, None] * vo0, axis=0)
            a2_e0 = a2_e0 * al2 + tl.sum(p2[:, None] * ve0, axis=0); a2_o0 = a2_o0 * al2 + tl.sum(p2[:, None] * vo0, axis=0)
            a3_e0 = a3_e0 * al3 + tl.sum(p3[:, None] * ve0, axis=0); a3_o0 = a3_o0 * al3 + tl.sum(p3[:, None] * vo0, axis=0)

            # V Half 1: 64 packed bytes -> dims [128..255]
            vp1 = tl.load(VQ_P_ptr + hkv * vqh + rel_q[:, None] * vqt + vg1[None, :] * vqg + vb1[None, :] * vqo, mask=q_row, other=0).to(tl.int32)
            vs1 = tl.load(VQ_S_ptr + hkv * vqsh + rel_q[:, None] * vqst + vg1[None, :] * vqsg, mask=q_row, other=0.0).to(tl.float32)
            vz1 = tl.load(VQ_Z_ptr + hkv * vqzh + rel_q[:, None] * vqzt + vg1[None, :] * vqzg, mask=q_row, other=0.0).to(tl.float32)
            ve1 = ((vp1 & 0x0F).to(tl.float32)) * vs1 + vz1
            vo1 = (((vp1 >> 4) & 0x0F).to(tl.float32)) * vs1 + vz1
            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                ve1 = tl.where(r_row, tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + ev1[None, :] * rvd, mask=r_row, other=0.0).to(tl.float32), ve1)
                vo1 = tl.where(r_row, tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + od1[None, :] * rvd, mask=r_row, other=0.0).to(tl.float32), vo1)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_row = in_sink[:, None]
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    ve1 = tl.where(s_row, tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + ev1[None, :] * svd, mask=s_row, other=0.0).to(tl.float32), ve1)
                    vo1 = tl.where(s_row, tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + od1[None, :] * svd, mask=s_row, other=0.0).to(tl.float32), vo1)
            a0_e1 = a0_e1 * al0 + tl.sum(p0[:, None] * ve1, axis=0); a0_o1 = a0_o1 * al0 + tl.sum(p0[:, None] * vo1, axis=0)
            a1_e1 = a1_e1 * al1 + tl.sum(p1[:, None] * ve1, axis=0); a1_o1 = a1_o1 * al1 + tl.sum(p1[:, None] * vo1, axis=0)
            a2_e1 = a2_e1 * al2 + tl.sum(p2[:, None] * ve1, axis=0); a2_o1 = a2_o1 * al2 + tl.sum(p2[:, None] * vo1, axis=0)
            a3_e1 = a3_e1 * al3 + tl.sum(p3[:, None] * ve1, axis=0); a3_o1 = a3_o1 * al3 + tl.sum(p3[:, None] * vo1, axis=0)

        pa0 = PARTIAL_ACC_ptr + (hq_base + 0) * pah + split_id * pas
        tl.store(pa0 + ev0 * pad, a0_e0); tl.store(pa0 + od0 * pad, a0_o0); tl.store(pa0 + ev1 * pad, a0_e1); tl.store(pa0 + od1 * pad, a0_o1)
        tl.store(PARTIAL_M_ptr + (hq_base + 0) * pmh + split_id * pms, m0); tl.store(PARTIAL_L_ptr + (hq_base + 0) * plh + split_id * pls, l0)

        pa1 = PARTIAL_ACC_ptr + (hq_base + 1) * pah + split_id * pas
        tl.store(pa1 + ev0 * pad, a1_e0); tl.store(pa1 + od0 * pad, a1_o0); tl.store(pa1 + ev1 * pad, a1_e1); tl.store(pa1 + od1 * pad, a1_o1)
        tl.store(PARTIAL_M_ptr + (hq_base + 1) * pmh + split_id * pms, m1); tl.store(PARTIAL_L_ptr + (hq_base + 1) * plh + split_id * pls, l1)

        pa2 = PARTIAL_ACC_ptr + (hq_base + 2) * pah + split_id * pas
        tl.store(pa2 + ev0 * pad, a2_e0); tl.store(pa2 + od0 * pad, a2_o0); tl.store(pa2 + ev1 * pad, a2_e1); tl.store(pa2 + od1 * pad, a2_o1)
        tl.store(PARTIAL_M_ptr + (hq_base + 2) * pmh + split_id * pms, m2); tl.store(PARTIAL_L_ptr + (hq_base + 2) * plh + split_id * pls, l2)

        pa3 = PARTIAL_ACC_ptr + (hq_base + 3) * pah + split_id * pas
        tl.store(pa3 + ev0 * pad, a3_e0); tl.store(pa3 + od0 * pad, a3_o0); tl.store(pa3 + ev1 * pad, a3_e1); tl.store(pa3 + od1 * pad, a3_o1)
        tl.store(PARTIAL_M_ptr + (hq_base + 3) * pmh + split_id * pms, m3); tl.store(PARTIAL_L_ptr + (hq_base + 3) * plh + split_id * pls, l3)


def launch_r25_k8v4(
    variant: str,
    q: torch.Tensor,
    kivi_layer: Any,
    token_slots: torch.Tensor,
    *,
    scaling: float,
    num_splits: int = 32,
    block_k: int = 16,
    num_warps: int = 4,
    num_stages: int = 2,
    splitk_workspace: KiviSplitKWorkspace | None = None,
    out: torch.Tensor | None = None,
    return_compiled_meta: bool = False,
) -> Any:
    """Launch R25 register-tiled (D=256 -> 2x128) K8V4 kernel for fair GQA-1 / GQA-2 / GQA-4 comparison."""
    b, hq, tq, d = q.shape
    if b != 1 or tq != 1:
        raise ValueError(f"Expected [1, Hq, 1, D], got {tuple(q.shape)}")
    hkv = int(kivi_layer.num_kv_heads)
    n_rep = hq // hkv
    ksel = int(token_slots.shape[-1])
    v = str(variant).strip().lower()

    valid_geom = (
        int(kivi_layer.key_bits) == 8
        and int(kivi_layer.value_bits) == 4
        and d == 256
        and (
            (v == "r25_gqa1_d128")
            or (v == "r25_gqa2_d128" and n_rep % 2 == 0)
            or (v == "r25_gqa4_d128" and n_rep == 4)
        )
    )
    if not (valid_geom and TRITON_AVAILABLE and q.is_cuda):
        res = triton_kivi_static_sparse_attention(
            q, kivi_layer, token_slots, scaling=scaling, num_splits=num_splits, splitk_workspace=splitk_workspace, out=out
        )
        return (res, {"used_triton_r25": False, "fallback": "cpu_or_geometry"}) if return_compiled_meta else res

    ns = max(1, int(num_splits))
    split_len = (ksel + ns - 1) // ns
    ws = splitk_workspace or allocate_kivi_splitk_workspace(hq, d, ns, q.device)
    if out is None:
        out = torch.empty_like(q)
    slots_1d = token_slots.reshape(-1)

    kq_p, kq_s, kq_z = kivi_layer.kq_p, kivi_layer.kq_s, kivi_layer.kq_z
    vq_p, vq_s, vq_z = kivi_layer.vq_p, kivi_layer.vq_s, kivi_layer.vq_z
    res_k, res_v = kivi_layer.res_k, kivi_layer.res_v
    sink_k = kivi_layer.sink_k if kivi_layer.sink_k is not None else res_k
    sink_v = kivi_layer.sink_v if kivi_layer.sink_v is not None else res_v

    if v == "r25_gqa1_d128":
        kernel = _r25_k8v4_gqa1_d128_stage1_kernel
        grid = (hq, ns)
    elif v == "r25_gqa2_d128":
        kernel = _r25_k8v4_gqa2_d128_stage1_kernel
        grid = (hq // 2, ns)
    elif v == "r25_gqa4_d128":
        kernel = _r25_k8v4_gqa4_d128_stage1_kernel
        grid = (hkv, ns)
    else:
        raise ValueError(f"Unknown R25 variant {variant!r}")

    compiled = kernel[grid](
        q, sink_k, sink_v,
        kq_p, kq_s, kq_z,
        vq_p, vq_s, vq_z,
        res_k, res_v,
        slots_1d,
        kivi_layer.total_len_buf, kivi_layer.quant_len_buf,
        ws.partial_acc, ws.partial_m, ws.partial_l,
        q.stride(1), q.stride(3),
        sink_k.stride(1), sink_k.stride(2), sink_k.stride(3),
        sink_v.stride(1), sink_v.stride(2), sink_v.stride(3),
        kq_p.stride(1), kq_p.stride(2), kq_p.stride(3), kq_p.stride(4),
        kq_s.stride(1), kq_s.stride(2), kq_s.stride(4),
        kq_z.stride(1), kq_z.stride(2), kq_z.stride(4),
        vq_p.stride(1), vq_p.stride(2), vq_p.stride(3), vq_p.stride(4),
        vq_s.stride(1), vq_s.stride(2), vq_s.stride(3),
        vq_z.stride(1), vq_z.stride(2), vq_z.stride(3),
        res_k.stride(1), res_k.stride(2), res_k.stride(3),
        res_v.stride(1), res_v.stride(2), res_v.stride(3),
        slots_1d.stride(0),
        ws.partial_acc.stride(0), ws.partial_acc.stride(1), ws.partial_acc.stride(2),
        ws.partial_m.stride(0), ws.partial_m.stride(1),
        ws.partial_l.stride(0), ws.partial_l.stride(1),
        n_rep, ksel, split_len, float(scaling),
        SINK_LEN=int(kivi_layer.sink_tokens),
        R_CAP=int(kivi_layer.ring_capacity),
        K_GROUP_SIZE=int(kivi_layer.group_size),
        V_GROUP_SIZE=int(kivi_layer.group_size),
        D=256,
        HALF_D=128,
        QTR_D=64,
        BLOCK_K=int(block_k),
        num_warps=int(num_warps),
        num_stages=int(num_stages),
    )
    _static_kivi_sparse_attn_splitk_reduce_kernel[(hq,)](
        ws.partial_acc, ws.partial_m, ws.partial_l,
        out,
        ws.partial_acc.stride(0), ws.partial_acc.stride(1), ws.partial_acc.stride(2),
        ws.partial_m.stride(0), ws.partial_m.stride(1),
        ws.partial_l.stride(0), ws.partial_l.stride(1),
        out.stride(1), out.stride(3),
        NUM_SPLITS=ns,
        D=256,
        BLOCK_D=256,
        num_warps=4,
    )
    if return_compiled_meta:
        meta = {
            "used_triton_r25": True,
            "variant": v,
            "grid": list(grid),
            "block_k": int(block_k),
            "num_warps": int(num_warps),
            "num_stages": int(num_stages),
            "n_regs": getattr(compiled, "n_regs", None),
            "n_spills": getattr(compiled, "n_spills", None),
            "shared_bytes": getattr(getattr(compiled, "metadata", None), "shared", None),
        }
        return out, meta
    return out
