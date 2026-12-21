"""R10 — Optimized KIVI K8V4 Split-K Decode Attention Kernels (Two Independent Variants, Reference Preserved).

STRICT PRESERVATION RULE:
  `src/hhsa/kernels/triton_kivi_static_graph.py` is preserved 100% UNTOUCHED as the exact
  numerical reference implementation. Both optimized variants reuse its exact `KiviSplitKWorkspace`
  and Triton `_static_kivi_sparse_attn_splitk_reduce_kernel` (100% CUDA-Graph-safe, identical
  quantization spec & KV memory footprint!).

  Variant 1 (`triton_kivi_k8v4_opt_v1_quant_fastpath`):
    - Configurable `BLOCK_K` (default 32 vs ref 16 -> halves serial online-softmax steps).
    - Tile-uniform quantized-only fast path (`any_non_quant = tl.max(...) > 0`): skips sink & ring
      addressing and loads completely on the 98%+ of tiles lying strictly inside the quantized span!
    - Single vectorized `D/2` uint8 V4 load unpacking both even & odd nibbles in registers
      (eliminating redundant `lane // 2` double indexing and BF16 re-rounding!).
    - Explicit `num_warps` and `num_stages` pipelining parameters.

  Variant 2 (`triton_kivi_k8v4_opt_v2_gqa_2head`):
    - Processes 2 Q heads sharing the SAME KV head inside ONE CTA (`H_q=16, H_kv=4 -> 8 pairs`).
    - Loads & dequantizes K8 and packed V4 ONCE per CTA for both Q heads — halving KV HBM reads
      and dequantization ALU instructions!

HONESTY CLAUSE:
  CPU parity tests do NOT prove Triton GPU parity or GPU speedup. Real GPU numerical parity,
  register usage (`n_regs`, `n_spills`), CUDA Graph capture/replay, and latency MUST be verified
  live on H100 (`r14_k8v4_kernel_bench.py`).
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
    def _kivi_k8v4_opt_v1_stage1_kernel(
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
        BLOCK_D: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Variant 1: quantized fast-path, single D/2 packed V4 byte load, configurable BLOCK_K."""
        h_q = tl.program_id(0).to(tl.int64)
        split_id = tl.program_id(1).to(tl.int64)
        hkv = h_q // n_rep

        total = tl.load(TOTAL_LEN_ptr).to(tl.int64)
        quant_len = tl.load(QUANT_LEN_ptr).to(tl.int64)

        k_start = split_id * split_len
        k_end = tl.minimum(k_start + split_len, ksel)

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D
        q_f32 = tl.load(Q_ptr + h_q * sqh + d_offs * sqd, mask=d_mask, other=0.0).to(tl.float32)

        hd_offs = tl.arange(0, HALF_D).to(tl.int64)
        hd_mask = hd_offs < (D // 2)
        even_d = hd_offs * 2
        odd_d = even_d + 1
        vg_hd = even_d // V_GROUP_SIZE
        vbyte_hd = (even_d % V_GROUP_SIZE) // 2

        m_i = tl.full((), float("-inf"), tl.float32)
        l_i = tl.full((), 0.0, tl.float32)
        acc_lo = tl.zeros([HALF_D], dtype=tl.float32)
        acc_hi = tl.zeros([HALF_D], dtype=tl.float32)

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

            # Quantized K8 (contiguous along D)
            k_group = rel_q // K_GROUP_SIZE
            k_off = rel_q % K_GROUP_SIZE
            k_idx = k_group * kqg + k_off * kqo
            k_code = tl.load(KQ_P_ptr + hkv * kqh + k_idx[:, None] + d_offs[None, :] * kqd, mask=q_row & d_mask[None, :], other=0).to(tl.float32)
            k_sc = tl.load(KQ_S_ptr + hkv * kqsh + k_group[:, None] * kqsg + d_offs[None, :] * kqsd, mask=q_row & d_mask[None, :], other=0.0).to(tl.float32)
            k_zp = tl.load(KQ_Z_ptr + hkv * kqzh + k_group[:, None] * kqzg + d_offs[None, :] * kqzd, mask=q_row & d_mask[None, :], other=0.0).to(tl.float32)
            k_vals = k_code * k_sc + k_zp

            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                rk = tl.load(RES_K_ptr + hkv * rkh + res_idx[:, None] * rkt + d_offs[None, :] * rkd, mask=r_row & d_mask[None, :], other=0.0).to(tl.float32)
                k_vals = tl.where(r_row, rk, k_vals)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    s_row = in_sink[:, None]
                    sk = tl.load(SINK_K_ptr + hkv * skh + s_idx[:, None] * sks + d_offs[None, :] * skd, mask=s_row & d_mask[None, :], other=0.0).to(tl.float32)
                    k_vals = tl.where(s_row, sk, k_vals)

            scores = tl.sum(k_vals * q_f32[None, :], axis=1) * scale
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=0)
            new_m = tl.maximum(m_i, block_max)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - new_m))
            p = tl.where(valid & (new_m > float("-inf")), tl.exp(scores - new_m), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = new_m

            # Single vectorized packed uint8 V4 load over HALF_D = D/2 bytes -> unpack BOTH even & odd nibbles!
            v_packed = tl.load(
                VQ_P_ptr + hkv * vqh + rel_q[:, None] * vqt + vg_hd[None, :] * vqg + vbyte_hd[None, :] * vqo,
                mask=q_row & hd_mask[None, :], other=0,
            ).to(tl.int32)
            v_sc = tl.load(
                VQ_S_ptr + hkv * vqsh + rel_q[:, None] * vqst + vg_hd[None, :] * vqsg,
                mask=q_row & hd_mask[None, :], other=0.0,
            ).to(tl.float32)
            v_zp = tl.load(
                VQ_Z_ptr + hkv * vqzh + rel_q[:, None] * vqzt + vg_hd[None, :] * vqzg,
                mask=q_row & hd_mask[None, :], other=0.0,
            ).to(tl.float32)
            v_lo = ((v_packed & 0x0F).to(tl.float32)) * v_sc + v_zp
            v_hi = (((v_packed >> 4) & 0x0F).to(tl.float32)) * v_sc + v_zp

            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                rv_lo = tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + even_d[None, :] * rvd, mask=r_row & hd_mask[None, :], other=0.0).to(tl.float32)
                rv_hi = tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + odd_d[None, :] * rvd, mask=r_row & hd_mask[None, :], other=0.0).to(tl.float32)
                v_lo = tl.where(r_row, rv_lo, v_lo)
                v_hi = tl.where(r_row, rv_hi, v_hi)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    s_row = in_sink[:, None]
                    sv_lo = tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + even_d[None, :] * svd, mask=s_row & hd_mask[None, :], other=0.0).to(tl.float32)
                    sv_hi = tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + odd_d[None, :] * svd, mask=s_row & hd_mask[None, :], other=0.0).to(tl.float32)
                    v_lo = tl.where(s_row, sv_lo, v_lo)
                    v_hi = tl.where(s_row, sv_hi, v_hi)

            acc_lo = acc_lo * alpha + tl.sum(p[:, None] * v_lo, axis=0)
            acc_hi = acc_hi * alpha + tl.sum(p[:, None] * v_hi, axis=0)

        # Store UN-NORMALIZED partial acc directly matching `_static_kivi_sparse_attn_splitk_reduce_kernel`!
        pa_base = PARTIAL_ACC_ptr + h_q * pah + split_id * pas
        tl.store(pa_base + even_d * pad, acc_lo, mask=hd_mask)
        tl.store(pa_base + odd_d * pad, acc_hi, mask=hd_mask)
        tl.store(PARTIAL_M_ptr + h_q * pmh + split_id * pms, m_i)
        tl.store(PARTIAL_L_ptr + h_q * plh + split_id * pls, l_i)

    @triton.jit
    def _kivi_k8v4_opt_v2_gqa2_stage1_kernel(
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
        BLOCK_D: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Variant 2: 2 Q heads sharing ONE KV head per CTA -> halves KV HBM reads & dequant ALU!"""
        pair_id = tl.program_id(0).to(tl.int64)
        split_id = tl.program_id(1).to(tl.int64)
        h_q0 = pair_id * 2
        h_q1 = h_q0 + 1
        hkv = h_q0 // n_rep

        total = tl.load(TOTAL_LEN_ptr).to(tl.int64)
        quant_len = tl.load(QUANT_LEN_ptr).to(tl.int64)

        k_start = split_id * split_len
        k_end = tl.minimum(k_start + split_len, ksel)

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D
        q0 = tl.load(Q_ptr + h_q0 * sqh + d_offs * sqd, mask=d_mask, other=0.0).to(tl.float32)
        q1 = tl.load(Q_ptr + h_q1 * sqh + d_offs * sqd, mask=d_mask, other=0.0).to(tl.float32)

        hd_offs = tl.arange(0, HALF_D).to(tl.int64)
        hd_mask = hd_offs < (D // 2)
        even_d = hd_offs * 2
        odd_d = even_d + 1
        vg_hd = even_d // V_GROUP_SIZE
        vbyte_hd = (even_d % V_GROUP_SIZE) // 2

        m0 = tl.full((), float("-inf"), tl.float32)
        l0 = tl.full((), 0.0, tl.float32)
        m1 = tl.full((), float("-inf"), tl.float32)
        l1 = tl.full((), 0.0, tl.float32)
        a0_lo = tl.zeros([HALF_D], dtype=tl.float32)
        a0_hi = tl.zeros([HALF_D], dtype=tl.float32)
        a1_lo = tl.zeros([HALF_D], dtype=tl.float32)
        a1_hi = tl.zeros([HALF_D], dtype=tl.float32)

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

            # Load & dequantize K8 ONCE for BOTH Q heads!
            k_group = rel_q // K_GROUP_SIZE
            k_off = rel_q % K_GROUP_SIZE
            k_idx = k_group * kqg + k_off * kqo
            k_vals = (
                tl.load(KQ_P_ptr + hkv * kqh + k_idx[:, None] + d_offs[None, :] * kqd, mask=q_row & d_mask[None, :], other=0).to(tl.float32)
                * tl.load(KQ_S_ptr + hkv * kqsh + k_group[:, None] * kqsg + d_offs[None, :] * kqsd, mask=q_row & d_mask[None, :], other=0.0).to(tl.float32)
                + tl.load(KQ_Z_ptr + hkv * kqzh + k_group[:, None] * kqzg + d_offs[None, :] * kqzd, mask=q_row & d_mask[None, :], other=0.0).to(tl.float32)
            )
            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                rk = tl.load(RES_K_ptr + hkv * rkh + res_idx[:, None] * rkt + d_offs[None, :] * rkd, mask=r_row & d_mask[None, :], other=0.0).to(tl.float32)
                k_vals = tl.where(r_row, rk, k_vals)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    s_row = in_sink[:, None]
                    sk = tl.load(SINK_K_ptr + hkv * skh + s_idx[:, None] * sks + d_offs[None, :] * skd, mask=s_row & d_mask[None, :], other=0.0).to(tl.float32)
                    k_vals = tl.where(s_row, sk, k_vals)

            s0 = tl.where(valid, tl.sum(k_vals * q0[None, :], axis=1) * scale, float("-inf"))
            s1 = tl.where(valid, tl.sum(k_vals * q1[None, :], axis=1) * scale, float("-inf"))

            new_m0 = tl.maximum(m0, tl.max(s0, axis=0))
            al0 = tl.where(m0 == float("-inf"), 0.0, tl.exp(m0 - new_m0))
            p0 = tl.where(valid & (new_m0 > float("-inf")), tl.exp(s0 - new_m0), 0.0)
            l0 = l0 * al0 + tl.sum(p0, axis=0)
            m0 = new_m0

            new_m1 = tl.maximum(m1, tl.max(s1, axis=0))
            al1 = tl.where(m1 == float("-inf"), 0.0, tl.exp(m1 - new_m1))
            p1 = tl.where(valid & (new_m1 > float("-inf")), tl.exp(s1 - new_m1), 0.0)
            l1 = l1 * al1 + tl.sum(p1, axis=0)
            m1 = new_m1

            # Load & unpack V4 ONCE for BOTH Q heads!
            v_packed = tl.load(
                VQ_P_ptr + hkv * vqh + rel_q[:, None] * vqt + vg_hd[None, :] * vqg + vbyte_hd[None, :] * vqo,
                mask=q_row & hd_mask[None, :], other=0,
            ).to(tl.int32)
            v_sc = tl.load(
                VQ_S_ptr + hkv * vqsh + rel_q[:, None] * vqst + vg_hd[None, :] * vqsg,
                mask=q_row & hd_mask[None, :], other=0.0,
            ).to(tl.float32)
            v_zp = tl.load(
                VQ_Z_ptr + hkv * vqzh + rel_q[:, None] * vqzt + vg_hd[None, :] * vqzg,
                mask=q_row & hd_mask[None, :], other=0.0,
            ).to(tl.float32)
            v_lo = ((v_packed & 0x0F).to(tl.float32)) * v_sc + v_zp
            v_hi = (((v_packed >> 4) & 0x0F).to(tl.float32)) * v_sc + v_zp

            if any_non_quant:
                in_res = valid & (rel >= quant_len)
                res_idx = tl.where(in_res, rel % R_CAP, 0)
                r_row = in_res[:, None]
                rv_lo = tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + even_d[None, :] * rvd, mask=r_row & hd_mask[None, :], other=0.0).to(tl.float32)
                rv_hi = tl.load(RES_V_ptr + hkv * rvh + res_idx[:, None] * rvt + odd_d[None, :] * rvd, mask=r_row & hd_mask[None, :], other=0.0).to(tl.float32)
                v_lo = tl.where(r_row, rv_lo, v_lo)
                v_hi = tl.where(r_row, rv_hi, v_hi)
                if SINK_LEN > 0:
                    in_sink = valid & (slot_safe < SINK_LEN)
                    s_idx = tl.where(in_sink, slot_safe, 0)
                    s_row = in_sink[:, None]
                    sv_lo = tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + even_d[None, :] * svd, mask=s_row & hd_mask[None, :], other=0.0).to(tl.float32)
                    sv_hi = tl.load(SINK_V_ptr + hkv * svh + s_idx[:, None] * svs + odd_d[None, :] * svd, mask=s_row & hd_mask[None, :], other=0.0).to(tl.float32)
                    v_lo = tl.where(s_row, sv_lo, v_lo)
                    v_hi = tl.where(s_row, sv_hi, v_hi)

            a0_lo = a0_lo * al0 + tl.sum(p0[:, None] * v_lo, axis=0)
            a0_hi = a0_hi * al0 + tl.sum(p0[:, None] * v_hi, axis=0)
            a1_lo = a1_lo * al1 + tl.sum(p1[:, None] * v_lo, axis=0)
            a1_hi = a1_hi * al1 + tl.sum(p1[:, None] * v_hi, axis=0)

        pa0 = PARTIAL_ACC_ptr + h_q0 * pah + split_id * pas
        tl.store(pa0 + even_d * pad, a0_lo, mask=hd_mask)
        tl.store(pa0 + odd_d * pad, a0_hi, mask=hd_mask)
        tl.store(PARTIAL_M_ptr + h_q0 * pmh + split_id * pms, m0)
        tl.store(PARTIAL_L_ptr + h_q0 * plh + split_id * pls, l0)

        pa1 = PARTIAL_ACC_ptr + h_q1 * pah + split_id * pas
        tl.store(pa1 + even_d * pad, a1_lo, mask=hd_mask)
        tl.store(pa1 + odd_d * pad, a1_hi, mask=hd_mask)
        tl.store(PARTIAL_M_ptr + h_q1 * pmh + split_id * pms, m1)
        tl.store(PARTIAL_L_ptr + h_q1 * plh + split_id * pls, l1)


def _launch_opt_k8v4(
    variant: str,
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
    return_compiled_meta: bool = False,
) -> Any:
    b, hq, tq, d = q.shape
    if b != 1 or tq != 1:
        raise ValueError(f"Expected [1, Hq, 1, D], got {tuple(q.shape)}")
    hkv = int(kivi_layer.num_kv_heads)
    n_rep = hq // hkv
    ksel = int(token_slots.shape[-1])
    if int(kivi_layer.key_bits) != 8 or int(kivi_layer.value_bits) != 4 or (variant == "opt_v2" and n_rep % 2 != 0):
        res = triton_kivi_static_sparse_attention(
            q, kivi_layer, token_slots, scaling=scaling, num_splits=num_splits, splitk_workspace=splitk_workspace, out=out
        )
        return (res, {"used_triton_opt": False, "fallback": "unsupported_bits_or_nrep"}) if return_compiled_meta else res

    if not (TRITON_AVAILABLE and q.is_cuda):
        res = triton_kivi_static_sparse_attention(
            q, kivi_layer, token_slots, scaling=scaling, num_splits=num_splits, splitk_workspace=splitk_workspace, out=out
        )
        return (res, {"used_triton_opt": False, "fallback": "non_cuda_cpu_ref"}) if return_compiled_meta else res

    if out is None:
        out = torch.empty_like(q)
    ns = max(1, int(num_splits))
    ws = splitk_workspace
    if ws is None or ws.num_splits < ns or ws.partial_acc.shape[0] != hq or ws.partial_acc.shape[2] != d:
        ws = allocate_kivi_splitk_workspace(hq, d, ns, q.device)

    block_d = 1 << (d - 1).bit_length()
    half_d = block_d // 2
    split_len = (ksel + ns - 1) // ns
    sink_k, sink_v = kivi_layer.sink_k, kivi_layer.sink_v
    kq_p, kq_s, kq_z = kivi_layer.kq_p, kivi_layer.kq_s, kivi_layer.kq_z
    vq_p, vq_s = kivi_layer.vq_p, kivi_layer.vq_s
    vq_z = kivi_layer.vq_z if kivi_layer.vq_z is not None else vq_s
    res_k, res_v = kivi_layer.res_k, kivi_layer.res_v

    kernel = _kivi_k8v4_opt_v1_stage1_kernel if variant == "opt_v1" else _kivi_k8v4_opt_v2_gqa2_stage1_kernel
    grid = (hq, ns) if variant == "opt_v1" else (hq // 2, ns)
    compiled = kernel[grid](
        q,
        sink_k, sink_v,
        kq_p, kq_s, kq_z,
        vq_p, vq_s, vq_z,
        res_k, res_v,
        token_slots,
        kivi_layer.total_len_buf,
        kivi_layer.quant_len_buf,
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
        token_slots.stride(-1),
        ws.partial_acc.stride(0), ws.partial_acc.stride(1), ws.partial_acc.stride(2),
        ws.partial_m.stride(0), ws.partial_m.stride(1),
        ws.partial_l.stride(0), ws.partial_l.stride(1),
        n_rep, ksel, split_len, float(scaling),
        SINK_LEN=int(kivi_layer.sink_tokens),
        R_CAP=int(kivi_layer.ring_capacity),
        K_GROUP_SIZE=int(kivi_layer.group_size),
        V_GROUP_SIZE=int(kivi_layer.group_size),
        D=d,
        BLOCK_D=block_d,
        HALF_D=half_d,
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
        D=d,
        BLOCK_D=block_d,
        num_warps=4,
    )
    if return_compiled_meta:
        meta = {
            "used_triton_opt": True,
            "variant": variant,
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
    return_compiled_meta: bool = False,
) -> Any:
    return _launch_opt_k8v4(
        "opt_v1", q, kivi_layer, token_slots, scaling=scaling, num_splits=num_splits,
        block_k=block_k, num_warps=num_warps, num_stages=num_stages,
        splitk_workspace=splitk_workspace, out=out, return_compiled_meta=return_compiled_meta,
    )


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
    return_compiled_meta: bool = False,
) -> Any:
    return _launch_opt_k8v4(
        "opt_v2", q, kivi_layer, token_slots, scaling=scaling, num_splits=num_splits,
        block_k=block_k, num_warps=num_warps, num_stages=num_stages,
        splitk_workspace=splitk_workspace, out=out, return_compiled_meta=return_compiled_meta,
    )


def dispatch_kivi_k8v4_attention(
    variant: str,
    q: torch.Tensor,
    kivi_layer: Any,
    token_slots: torch.Tensor,
    *,
    scaling: float,
    num_splits: int = 16,
    splitk_workspace: KiviSplitKWorkspace | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unified production dispatcher for `ref` / `opt_v1` / `opt_v2`."""
    v = str(variant or "ref").strip().lower()
    if v == "ref":
        return triton_kivi_static_sparse_attention(
            q, kivi_layer, token_slots, scaling=scaling, num_splits=num_splits, splitk_workspace=splitk_workspace, out=out
        )
    if v == "opt_v1":
        return triton_kivi_k8v4_opt_v1_quant_fastpath(
            q, kivi_layer, token_slots, scaling=scaling, num_splits=num_splits, splitk_workspace=splitk_workspace, out=out
        )
    if v == "opt_v2":
        return triton_kivi_k8v4_opt_v2_gqa_2head(
            q, kivi_layer, token_slots, scaling=scaling, num_splits=num_splits, splitk_workspace=splitk_workspace, out=out
        )
    if v in ("r25_gqa1_d128", "r25_gqa2_d128", "r25_gqa4_d128"):
        from hhsa.kernels.triton_kivi_static_graph_r25 import launch_r25_k8v4

        return launch_r25_k8v4(
            v, q, kivi_layer, token_slots, scaling=scaling, num_splits=num_splits, splitk_workspace=splitk_workspace, out=out
        )
    raise ValueError(
        f"Unknown kivi_kernel_variant {variant!r}; expected one of ('ref', 'opt_v1', 'opt_v2', 'r25_gqa1_d128', 'r25_gqa2_d128', 'r25_gqa4_d128')"
    )
