"""CUDA-Graph-safe Static KIVI K8V4/K4V4 Triton kernels (append+flush & sparse decode).

All buffers have fixed pre-allocated GPU addresses and shapes; dynamic sequence length
(`total_len_buf`) and quantized prefix length (`quant_len_buf`) live in `[1]` int64 GPU
tensors so Whole-Model CUDA Graph Replay handles:
  - single-token append into sink or recent-window ring buffer (zero shifting),
  - exact quantization group boundary detection and flush from ring buffer -> quantized
    K/V buffers on GPU (zero CPU-GPU sync, zero dynamic allocation),
  - fused KIVI sparse decode attention directly over sink + quantized + ring-buffered
    recent window (zero BF16 full-KV materialization).

Ring buffer invariant
---------------------
Let `S = sink_tokens`, `W = recent_window`, `G = group_size`, and
`R_cap = ((W + G - 1) // G + 1) * G` (for default `W=128, G=64`, `R_cap = 192 = 3 * G`).
Every token at global position `pos >= S` with `rel = pos - S` is written to
`ring_idx = rel % R_cap`. Because `R_cap >= W + G` and `R_cap % G == 0`:
  1. At any step, the unquantized residual length is in `[0, W + G - 1] < R_cap`, so no
     unquantized token is ever overwritten before it is flushed.
  2. Every flushed group `g` (`rel in [g*G, (g+1)*G)`) occupies a single contiguous slice
     `[ring_start, ring_start + G)` with `ring_start = (g * G) % R_cap`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch

from hhsa.cache.quantized_kv_cache import (
    dequantize_kv_per_channel,
    dequantize_kv_tensor,
    quantize_kv_per_channel,
    quantize_kv_tensor,
)

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - CPU-only environments
    TRITON_AVAILABLE = False

try:
    from triton.language.extra.cuda import libdevice as _tl_libdevice  # type: ignore[import-untyped]
except Exception:  # pragma: no cover
    _tl_libdevice = None


__all__ = [
    "TRITON_AVAILABLE",
    "compute_ring_capacity",
    "static_kivi_decode_append_and_flush",
    "triton_kivi_static_sparse_attention",
]


def compute_ring_capacity(recent_window: int, group_size: int) -> int:
    """Smallest multiple of `group_size` strictly >= `recent_window + group_size`."""
    w = max(0, int(recent_window))
    g = max(1, int(group_size))
    n_blocks = (w + g - 1) // g + 1
    return max(g, n_blocks * g)


if TRITON_AVAILABLE:

    @triton.jit
    def _rint_f32(x):
        # Round-half-to-even matching PyTorch `torch.round` on FP32.
        # Floor + bank-rounding without external libdevice dependency so it compiles
        # identically across all Triton versions.
        f = tl.floor(x)
        diff = x - f
        is_half = diff == 0.5
        is_odd = (f.to(tl.int32) & 1) != 0
        up = (diff > 0.5) | (is_half & is_odd)
        return tl.where(up, f + 1.0, f)

    @triton.jit
    def _static_kivi_write_token_kernel(
        K_NEW, V_NEW,  # [1, Hkv, 1, D]
        SINK_K, SINK_V,  # [1, Hkv, S, D]
        RES_K, RES_V,  # [1, Hkv, R_cap, D]
        TOTAL_PTR,  # [1] int64 (current length BEFORE writing this token)
        skn_h, skn_d,
        svn_h, svn_d,
        sk_h, sk_t, sk_d,
        sv_h, sv_t, sv_d,
        rk_h, rk_t, rk_d,
        rv_h, rv_t, rv_d,
        SINK_LEN: tl.constexpr,
        R_CAP: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        hkv = tl.program_id(0).to(tl.int64)
        pos = tl.load(TOTAL_PTR).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        k_val = tl.load(K_NEW + hkv * skn_h + d_offs * skn_d, mask=d_mask, other=0.0)
        v_val = tl.load(V_NEW + hkv * svn_h + d_offs * svn_d, mask=d_mask, other=0.0)

        if pos < SINK_LEN:
            tl.store(SINK_K + hkv * sk_h + pos * sk_t + d_offs * sk_d, k_val, mask=d_mask)
            tl.store(SINK_V + hkv * sv_h + pos * sv_t + d_offs * sv_d, v_val, mask=d_mask)
        else:
            ring_idx = (pos - SINK_LEN) % R_CAP
            tl.store(RES_K + hkv * rk_h + ring_idx * rk_t + d_offs * rk_d, k_val, mask=d_mask)
            tl.store(RES_V + hkv * rv_h + ring_idx * rv_t + d_offs * rv_d, v_val, mask=d_mask)

    @triton.jit
    def _static_kivi_flush_k_kernel(
        RES_K,  # [1, Hkv, R_cap, D]
        KQ_P, KQ_S, KQ_Z,  # [1, Hkv, max_G, G or G/2, D], [1, Hkv, max_G, 1, D] x2
        TOTAL_PTR,  # [1] int64 (length BEFORE this token)
        rk_h, rk_t, rk_d,
        kqp_h, kqp_g, kqp_o, kqp_d,
        kqs_h, kqs_g, kqs_d,
        kqz_h, kqz_g, kqz_d,
        SINK_LEN: tl.constexpr,
        RECENT_W: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        R_CAP: tl.constexpr,
        KEY_BITS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pos = tl.load(TOTAL_PTR).to(tl.int64)
        old_rem = pos - SINK_LEN - RECENT_W
        new_rem = (pos + 1) - SINK_LEN - RECENT_W
        old_g = tl.where(old_rem > 0, old_rem // GROUP_SIZE, 0)
        new_g = tl.where(new_rem > 0, new_rem // GROUP_SIZE, 0)
        if new_g <= old_g:
            return

        hkv = tl.program_id(0).to(tl.int64)
        d_blk = tl.program_id(1).to(tl.int64)
        d_offs = d_blk * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        g_idx = old_g
        ring_start = (g_idx * GROUP_SIZE) % R_CAP
        t_offs = tl.arange(0, GROUP_SIZE).to(tl.int64)

        # Load [GROUP_SIZE, BLOCK_D] slice from contiguous ring segment
        ptrs = RES_K + hkv * rk_h + (ring_start + t_offs[:, None]) * rk_t + d_offs[None, :] * rk_d
        x = tl.load(ptrs, mask=d_mask[None, :], other=0.0).to(tl.float32)

        x_min = tl.min(x, axis=0)  # [BLOCK_D]
        x_max = tl.max(x, axis=0)  # [BLOCK_D]
        levels: tl.constexpr = 255.0 if KEY_BITS == 8 else 15.0
        max_code: tl.constexpr = 255 if KEY_BITS == 8 else 15

        scale_raw = tl.maximum((x_max - x_min) / levels, 1e-4)
        scale_raw = tl.minimum(scale_raw, 65504.0)  # avoid FP16 inf scale
        scale_fp16 = scale_raw.to(tl.float16)
        x_min_fp16 = tl.maximum(tl.minimum(x_min, 65504.0), -65504.0)
        zp_fp16 = x_min_fp16.to(tl.float16)

        tl.store(KQ_S + hkv * kqs_h + g_idx * kqs_g + d_offs * kqs_d, scale_fp16, mask=d_mask)
        tl.store(KQ_Z + hkv * kqz_h + g_idx * kqz_g + d_offs * kqz_d, zp_fp16, mask=d_mask)

        scale_f = scale_fp16.to(tl.float32)
        zp_f = zp_fp16.to(tl.float32)
        q_f = _rint_f32((x - zp_f[None, :]) / scale_f[None, :])
        q_i = tl.minimum(tl.maximum(q_f, 0.0), float(max_code)).to(tl.uint8)

        if KEY_BITS == 8:
            out_ptrs = (
                KQ_P
                + hkv * kqp_h
                + g_idx * kqp_g
                + t_offs[:, None] * kqp_o
                + d_offs[None, :] * kqp_d
            )
            tl.store(out_ptrs, q_i, mask=d_mask[None, :])
        else:
            # Pack pairs of time-adjacent 4-bit codes: even=low nibble, odd=high nibble
            half_offs = tl.arange(0, GROUP_SIZE // 2).to(tl.int64)
            t_even = ring_start + half_offs * 2
            t_odd = t_even + 1
            x_even = tl.load(
                RES_K + hkv * rk_h + t_even[:, None] * rk_t + d_offs[None, :] * rk_d,
                mask=d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            x_odd = tl.load(
                RES_K + hkv * rk_h + t_odd[:, None] * rk_t + d_offs[None, :] * rk_d,
                mask=d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            q_even = tl.minimum(
                tl.maximum(_rint_f32((x_even - zp_f[None, :]) / scale_f[None, :]), 0.0), 15.0
            ).to(tl.uint8)
            q_odd = tl.minimum(
                tl.maximum(_rint_f32((x_odd - zp_f[None, :]) / scale_f[None, :]), 0.0), 15.0
            ).to(tl.uint8)
            packed = q_even | (q_odd << 4)
            out_ptrs = (
                KQ_P
                + hkv * kqp_h
                + g_idx * kqp_g
                + half_offs[:, None] * kqp_o
                + d_offs[None, :] * kqp_d
            )
            tl.store(out_ptrs, packed, mask=d_mask[None, :])

    @triton.jit
    def _static_kivi_flush_v4_kernel(
        RES_V,  # [1, Hkv, R_cap, D]
        VQ_P, VQ_S, VQ_Z,  # [1, Hkv, max_q, n_vg, Vg/2], [1, Hkv, max_q, n_vg] x2
        TOTAL_PTR,  # [1] int64
        rv_h, rv_t, rv_d,
        vqp_h, vqp_t, vqp_g, vqp_o,
        vqs_h, vqs_t, vqs_g,
        vqz_h, vqz_t, vqz_g,
        SINK_LEN: tl.constexpr,
        RECENT_W: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        V_GROUP_SIZE: tl.constexpr,
        R_CAP: tl.constexpr,
        N_VG: tl.constexpr,
    ):
        pos = tl.load(TOTAL_PTR).to(tl.int64)
        old_rem = pos - SINK_LEN - RECENT_W
        new_rem = (pos + 1) - SINK_LEN - RECENT_W
        old_g = tl.where(old_rem > 0, old_rem // GROUP_SIZE, 0)
        new_g = tl.where(new_rem > 0, new_rem // GROUP_SIZE, 0)
        if new_g <= old_g:
            return

        hkv = tl.program_id(0).to(tl.int64)
        t_local = tl.program_id(1).to(tl.int64)  # 0 .. GROUP_SIZE - 1
        vg_idx = tl.program_id(2).to(tl.int64)  # 0 .. N_VG - 1

        g_idx = old_g
        ring_idx = (g_idx * GROUP_SIZE) % R_CAP + t_local
        dst_t = g_idx * GROUP_SIZE + t_local

        d_base = vg_idx * V_GROUP_SIZE
        half_offs = tl.arange(0, V_GROUP_SIZE // 2).to(tl.int64)
        d_even = d_base + half_offs * 2
        d_odd = d_even + 1

        x_even = tl.load(RES_V + hkv * rv_h + ring_idx * rv_t + d_even * rv_d).to(tl.float32)
        x_odd = tl.load(RES_V + hkv * rv_h + ring_idx * rv_t + d_odd * rv_d).to(tl.float32)

        x_min = tl.minimum(tl.min(x_even, axis=0), tl.min(x_odd, axis=0))
        x_max = tl.maximum(tl.max(x_even, axis=0), tl.max(x_odd, axis=0))

        scale_raw = tl.maximum((x_max - x_min) / 15.0, 1e-4)
        scale_raw = tl.minimum(scale_raw, 65504.0)
        scale_fp16 = scale_raw.to(tl.float16)
        x_min_fp16 = tl.maximum(tl.minimum(x_min, 65504.0), -65504.0)
        zp_fp16 = x_min_fp16.to(tl.float16)
        tl.store(VQ_S + hkv * vqs_h + dst_t * vqs_t + vg_idx * vqs_g, scale_fp16)
        tl.store(VQ_Z + hkv * vqz_h + dst_t * vqz_t + vg_idx * vqz_g, zp_fp16)

        scale_f = scale_fp16.to(tl.float32)
        zp_f = zp_fp16.to(tl.float32)
        q_even = tl.minimum(tl.maximum(_rint_f32((x_even - zp_f) / scale_f), 0.0), 15.0).to(tl.uint8)
        q_odd = tl.minimum(tl.maximum(_rint_f32((x_odd - zp_f) / scale_f), 0.0), 15.0).to(tl.uint8)
        packed = q_even | (q_odd << 4)
        tl.store(
            VQ_P + hkv * vqp_h + dst_t * vqp_t + vg_idx * vqp_g + half_offs * vqp_o,
            packed,
        )

    @triton.jit
    def _static_kivi_flush_v8_kernel(
        RES_V,  # [1, Hkv, R_cap, D]
        VQ_P, VQ_S,  # [1, Hkv, max_q, D] int8, [1, Hkv, max_q, 1] fp16
        TOTAL_PTR,  # [1] int64
        rv_h, rv_t, rv_d,
        vqp_h, vqp_t, vqp_d,
        vqs_h, vqs_t,
        SINK_LEN: tl.constexpr,
        RECENT_W: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        R_CAP: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pos = tl.load(TOTAL_PTR).to(tl.int64)
        old_rem = pos - SINK_LEN - RECENT_W
        new_rem = (pos + 1) - SINK_LEN - RECENT_W
        old_g = tl.where(old_rem > 0, old_rem // GROUP_SIZE, 0)
        new_g = tl.where(new_rem > 0, new_rem // GROUP_SIZE, 0)
        if new_g <= old_g:
            return

        hkv = tl.program_id(0).to(tl.int64)
        t_local = tl.program_id(1).to(tl.int64)
        g_idx = old_g
        ring_idx = (g_idx * GROUP_SIZE) % R_CAP + t_local
        dst_t = g_idx * GROUP_SIZE + t_local

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D
        x = tl.load(RES_V + hkv * rv_h + ring_idx * rv_t + d_offs * rv_d, mask=d_mask, other=0.0).to(tl.float32)
        max_abs = tl.max(tl.abs(x), axis=0)
        scale_raw = tl.maximum(max_abs / 127.0, 1e-4)
        scale_raw = tl.minimum(scale_raw, 65504.0)
        scale_fp16 = scale_raw.to(tl.float16)
        tl.store(VQ_S + hkv * vqs_h + dst_t * vqs_t, scale_fp16)

        scale_f = scale_fp16.to(tl.float32)
        q = tl.minimum(tl.maximum(_rint_f32(x / scale_f), -127.0), 127.0).to(tl.int8)
        tl.store(VQ_P + hkv * vqp_h + dst_t * vqp_t + d_offs * vqp_d, q, mask=d_mask)

    @triton.jit
    def _static_kivi_advance_counters_kernel(
        TOTAL_PTR,  # [1] int64
        QUANT_LEN_PTR,  # [1] int64
        SINK_LEN: tl.constexpr,
        RECENT_W: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
    ):
        pos = tl.load(TOTAL_PTR).to(tl.int64)
        new_total = pos + 1
        new_rem = new_total - SINK_LEN - RECENT_W
        new_g = tl.where(new_rem > 0, new_rem // GROUP_SIZE, 0)
        tl.store(TOTAL_PTR, new_total)
        tl.store(QUANT_LEN_PTR, new_g * GROUP_SIZE)

    @triton.jit
    def _static_kivi_sparse_attn_decode_kernel(
        Q,  # [1, Hq, 1, D]
        SINK_K, SINK_V,  # [1, Hkv, S, D]
        KQ_P, KQ_S, KQ_Z,  # [1, Hkv, max_G, G or G/2, D] / [1, Hkv, max_G, 1, D] x2
        VQ_P, VQ_S, VQ_Z,  # V4: [1, Hkv, max_q, n_vg, Vg/2] / [1, Hkv, max_q, n_vg] x2
        RES_K, RES_V,  # [1, Hkv, R_cap, D]
        SEL,  # [1, 1, Ksel] int32/int64 physical slots
        TOTAL_PTR,  # [1] int64
        QUANT_LEN_PTR,  # [1] int64
        OUT,  # [1, Hq, 1, D]
        sqh, sqd,
        skh, sks, skd,
        svh, svs, svd,
        kqh, kqg, kqo, kqd,
        kqsh, kqsg, kqsd,
        kqzh, kqzg, kqzd,
        vqh, vqt, vqd, vqg, vqo,
        vqsh, vqst, vqsg,
        vqzh, vqzt, vqzg,
        rkh, rkt, rkd,
        rvh, rvt, rvd,
        ssel, soh, sod,
        n_rep, ksel, scale,
        SINK_LEN: tl.constexpr,
        R_CAP: tl.constexpr,
        KEY_BITS: tl.constexpr,
        VAL_BITS: tl.constexpr,
        K_GROUP_SIZE: tl.constexpr,
        V_GROUP_SIZE: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
        CACHE_FP32: tl.constexpr,
    ):
        """CUDA-Graph-safe Fused KIVI Sparse Decode Attention with GPU-resident lengths & ring buffer."""
        h_q = tl.program_id(0).to(tl.int64)
        hkv = h_q // n_rep

        total = tl.load(TOTAL_PTR).to(tl.int64)
        quant_len = tl.load(QUANT_LEN_PTR).to(tl.int64)

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        q_vec = tl.load(Q + h_q * sqh + d_offs * sqd, mask=d_mask, other=0.0)
        q_dtype = q_vec.dtype
        q_f32 = q_vec.to(tl.float32)

        m_i = tl.full((), float("-inf"), tl.float32)
        l_i = tl.full((), 0.0, tl.float32)
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for k0 in range(0, ksel, BLOCK_K):
            slot_offs = k0 + tl.arange(0, BLOCK_K)
            in_range = slot_offs < ksel
            slot = tl.load(SEL + slot_offs.to(tl.int64) * ssel, mask=in_range, other=-1).to(tl.int64)
            valid = in_range & (slot >= 0) & (slot < total)
            slot_safe = tl.where(valid, slot, 0)

            rel = slot_safe - SINK_LEN
            in_quant = valid & (rel >= 0) & (rel < quant_len)
            rel_q = tl.where(in_quant, rel, 0)
            q_row = in_quant[:, None]
            in_res = valid & (rel >= quant_len)
            res_idx = tl.where(in_res, rel % R_CAP, 0)
            r_row = in_res[:, None]

            # --- Phase 1: Load & dequantize Keys ONLY (minimizes live register pressure) ---
            k_vals = tl.zeros([BLOCK_K, BLOCK_D], dtype=tl.float32)

            if SINK_LEN > 0:
                in_sink = valid & (slot_safe < SINK_LEN)
                s_idx = tl.where(in_sink, slot_safe, 0)
                s_row = in_sink[:, None]
                sk = tl.load(
                    SINK_K + hkv * skh + s_idx[:, None] * sks + d_offs[None, :] * skd,
                    mask=s_row & d_mask[None, :],
                    other=0.0,
                )
                k_vals = tl.where(s_row, sk.to(tl.float32), k_vals)

            k_group = rel_q // K_GROUP_SIZE
            k_off = rel_q % K_GROUP_SIZE
            if KEY_BITS == 8:
                k_idx = k_group * kqg + k_off * kqo
            else:
                k_idx = k_group * kqg + (k_off // 2) * kqo
            k_packed = tl.load(
                KQ_P + hkv * kqh + k_idx[:, None] + d_offs[None, :] * kqd,
                mask=q_row & d_mask[None, :],
                other=0,
            )
            if KEY_BITS == 8:
                k_code = k_packed.to(tl.float32)
            else:
                k_hi = (k_off % 2) != 0
                k_shift = tl.where(k_hi, 4, 0)[:, None]
                k_code = ((k_packed >> k_shift) & 0x0F).to(tl.float32)
            k_sc = tl.load(
                KQ_S + hkv * kqsh + k_group[:, None] * kqsg + d_offs[None, :] * kqsd,
                mask=q_row & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            k_zp = tl.load(
                KQ_Z + hkv * kqzh + k_group[:, None] * kqzg + d_offs[None, :] * kqzd,
                mask=q_row & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            k_deq = k_code * k_sc + k_zp
            if not CACHE_FP32:
                k_deq = k_deq.to(tl.bfloat16).to(tl.float32)
            k_vals = tl.where(q_row, k_deq, k_vals)

            rk = tl.load(
                RES_K + hkv * rkh + res_idx[:, None] * rkt + d_offs[None, :] * rkd,
                mask=r_row & d_mask[None, :],
                other=0.0,
            )
            k_vals = tl.where(r_row, rk.to(tl.float32), k_vals)

            # --- Scores + Online Softmax (k_vals dies right here) ---
            scores = tl.sum(k_vals * q_f32[None, :], axis=1) * scale
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=0)
            new_m = tl.maximum(m_i, block_max)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - new_m))
            p = tl.where(valid, tl.exp(scores - new_m), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = new_m

            # --- Phase 2: Load & dequantize Values ONLY ---
            v_vals = tl.zeros([BLOCK_K, BLOCK_D], dtype=tl.float32)

            if SINK_LEN > 0:
                in_sink_v = valid & (slot_safe < SINK_LEN)
                s_idx_v = tl.where(in_sink_v, slot_safe, 0)
                s_row_v = in_sink_v[:, None]
                sv = tl.load(
                    SINK_V + hkv * svh + s_idx_v[:, None] * svs + d_offs[None, :] * svd,
                    mask=s_row_v & d_mask[None, :],
                    other=0.0,
                )
                v_vals = tl.where(s_row_v, sv.to(tl.float32), v_vals)

            if VAL_BITS == 8:
                v_code = tl.load(
                    VQ_P + hkv * vqh + rel_q[:, None] * vqt + d_offs[None, :] * vqd,
                    mask=q_row & d_mask[None, :],
                    other=0,
                ).to(tl.float32)
                v_sc = tl.load(
                    VQ_S + hkv * vqsh + rel_q[:, None] * vqst,
                    mask=q_row,
                    other=0.0,
                ).to(tl.float32)
                v_deq = v_code * v_sc
            else:
                vg = d_offs // V_GROUP_SIZE
                v_lane = d_offs % V_GROUP_SIZE
                v_byte = v_lane // 2
                v_hi = (v_lane % 2) != 0
                v_packed = tl.load(
                    VQ_P + hkv * vqh + rel_q[:, None] * vqt + vg[None, :] * vqg + v_byte[None, :] * vqo,
                    mask=q_row & d_mask[None, :],
                    other=0,
                )
                v_shift = tl.where(v_hi, 4, 0)[None, :]
                v_code = ((v_packed >> v_shift) & 0x0F).to(tl.float32)
                v_sc = tl.load(
                    VQ_S + hkv * vqsh + rel_q[:, None] * vqst + vg[None, :] * vqsg,
                    mask=q_row & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                v_zp = tl.load(
                    VQ_Z + hkv * vqzh + rel_q[:, None] * vqzt + vg[None, :] * vqzg,
                    mask=q_row & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                v_deq = v_code * v_sc + v_zp
            if not CACHE_FP32:
                v_deq = v_deq.to(tl.bfloat16).to(tl.float32)
            v_vals = tl.where(q_row, v_deq, v_vals)

            rv = tl.load(
                RES_V + hkv * rvh + res_idx[:, None] * rvt + d_offs[None, :] * rvd,
                mask=r_row & d_mask[None, :],
                other=0.0,
            )
            v_vals = tl.where(r_row, rv.to(tl.float32), v_vals)

            acc = acc * alpha + tl.sum(p[:, None] * v_vals, axis=0)

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out_vec = (acc * inv_l).to(q_dtype)
        tl.store(OUT + h_q * soh + d_offs * sod, out_vec, mask=d_mask)

    @triton.jit
    def _static_kivi_sparse_attn_splitk_stage1_kernel(
        Q,  # [1, Hq, 1, D]
        SINK_K, SINK_V,
        KQ_P, KQ_S, KQ_Z,
        VQ_P, VQ_S, VQ_Z,
        RES_K, RES_V,
        SEL,  # [1, 1, Ksel]
        TOTAL_PTR,
        QUANT_LEN_PTR,
        PARTIAL_ACC,  # [Hq, NUM_SPLITS, D] fp32
        PARTIAL_M,  # [Hq, NUM_SPLITS] fp32
        PARTIAL_L,  # [Hq, NUM_SPLITS] fp32
        sqh, sqd,
        skh, sks, skd,
        svh, svs, svd,
        kqh, kqg, kqo, kqd,
        kqsh, kqsg, kqsd,
        kqzh, kqzg, kqzd,
        vqh, vqt, vqd, vqg, vqo,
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
        KEY_BITS: tl.constexpr,
        VAL_BITS: tl.constexpr,
        K_GROUP_SIZE: tl.constexpr,
        V_GROUP_SIZE: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
        CACHE_FP32: tl.constexpr,
    ):
        """Split-K Stage 1: processes one K-slice [split_id*split_len, end) per (Hq, split_id)."""
        h_q = tl.program_id(0).to(tl.int64)
        split_id = tl.program_id(1).to(tl.int64)
        hkv = h_q // n_rep

        total = tl.load(TOTAL_PTR).to(tl.int64)
        quant_len = tl.load(QUANT_LEN_PTR).to(tl.int64)

        k_start = split_id * split_len
        k_end = tl.minimum(k_start + split_len, ksel)

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        q_vec = tl.load(Q + h_q * sqh + d_offs * sqd, mask=d_mask, other=0.0)
        q_f32 = q_vec.to(tl.float32)

        m_i = tl.full((), float("-inf"), tl.float32)
        l_i = tl.full((), 0.0, tl.float32)
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for k0 in range(k_start, k_end, BLOCK_K):
            slot_offs = k0 + tl.arange(0, BLOCK_K)
            in_range = slot_offs < k_end
            slot = tl.load(SEL + slot_offs.to(tl.int64) * ssel, mask=in_range, other=-1).to(tl.int64)
            valid = in_range & (slot >= 0) & (slot < total)
            slot_safe = tl.where(valid, slot, 0)

            rel = slot_safe - SINK_LEN
            in_quant = valid & (rel >= 0) & (rel < quant_len)
            rel_q = tl.where(in_quant, rel, 0)
            q_row = in_quant[:, None]
            in_res = valid & (rel >= quant_len)
            res_idx = tl.where(in_res, rel % R_CAP, 0)
            r_row = in_res[:, None]

            # --- Phase 1: Keys ONLY ---
            k_vals = tl.zeros([BLOCK_K, BLOCK_D], dtype=tl.float32)
            if SINK_LEN > 0:
                in_sink = valid & (slot_safe < SINK_LEN)
                s_idx = tl.where(in_sink, slot_safe, 0)
                s_row = in_sink[:, None]
                sk = tl.load(
                    SINK_K + hkv * skh + s_idx[:, None] * sks + d_offs[None, :] * skd,
                    mask=s_row & d_mask[None, :],
                    other=0.0,
                )
                k_vals = tl.where(s_row, sk.to(tl.float32), k_vals)

            k_group = rel_q // K_GROUP_SIZE
            k_off = rel_q % K_GROUP_SIZE
            if KEY_BITS == 8:
                k_idx = k_group * kqg + k_off * kqo
            else:
                k_idx = k_group * kqg + (k_off // 2) * kqo
            k_packed = tl.load(
                KQ_P + hkv * kqh + k_idx[:, None] + d_offs[None, :] * kqd,
                mask=q_row & d_mask[None, :],
                other=0,
            )
            if KEY_BITS == 8:
                k_code = k_packed.to(tl.float32)
            else:
                k_hi = (k_off % 2) != 0
                k_shift = tl.where(k_hi, 4, 0)[:, None]
                k_code = ((k_packed >> k_shift) & 0x0F).to(tl.float32)
            k_sc = tl.load(
                KQ_S + hkv * kqsh + k_group[:, None] * kqsg + d_offs[None, :] * kqsd,
                mask=q_row & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            k_zp = tl.load(
                KQ_Z + hkv * kqzh + k_group[:, None] * kqzg + d_offs[None, :] * kqzd,
                mask=q_row & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            k_deq = k_code * k_sc + k_zp
            if not CACHE_FP32:
                k_deq = k_deq.to(tl.bfloat16).to(tl.float32)
            k_vals = tl.where(q_row, k_deq, k_vals)

            rk = tl.load(
                RES_K + hkv * rkh + res_idx[:, None] * rkt + d_offs[None, :] * rkd,
                mask=r_row & d_mask[None, :],
                other=0.0,
            )
            k_vals = tl.where(r_row, rk.to(tl.float32), k_vals)

            scores = tl.sum(k_vals * q_f32[None, :], axis=1) * scale
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=0)
            new_m = tl.maximum(m_i, block_max)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - new_m))
            p = tl.where(valid, tl.exp(scores - new_m), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = new_m

            # --- Phase 2: Values ONLY ---
            v_vals = tl.zeros([BLOCK_K, BLOCK_D], dtype=tl.float32)
            if SINK_LEN > 0:
                in_sink_v = valid & (slot_safe < SINK_LEN)
                s_idx_v = tl.where(in_sink_v, slot_safe, 0)
                s_row_v = in_sink_v[:, None]
                sv = tl.load(
                    SINK_V + hkv * svh + s_idx_v[:, None] * svs + d_offs[None, :] * svd,
                    mask=s_row_v & d_mask[None, :],
                    other=0.0,
                )
                v_vals = tl.where(s_row_v, sv.to(tl.float32), v_vals)

            if VAL_BITS == 8:
                v_code = tl.load(
                    VQ_P + hkv * vqh + rel_q[:, None] * vqt + d_offs[None, :] * vqd,
                    mask=q_row & d_mask[None, :],
                    other=0,
                ).to(tl.float32)
                v_sc = tl.load(
                    VQ_S + hkv * vqsh + rel_q[:, None] * vqst,
                    mask=q_row,
                    other=0.0,
                ).to(tl.float32)
                v_deq = v_code * v_sc
            else:
                vg = d_offs // V_GROUP_SIZE
                v_lane = d_offs % V_GROUP_SIZE
                v_byte = v_lane // 2
                v_hi = (v_lane % 2) != 0
                v_packed = tl.load(
                    VQ_P + hkv * vqh + rel_q[:, None] * vqt + vg[None, :] * vqg + v_byte[None, :] * vqo,
                    mask=q_row & d_mask[None, :],
                    other=0,
                )
                v_shift = tl.where(v_hi, 4, 0)[None, :]
                v_code = ((v_packed >> v_shift) & 0x0F).to(tl.float32)
                v_sc = tl.load(
                    VQ_S + hkv * vqsh + rel_q[:, None] * vqst + vg[None, :] * vqsg,
                    mask=q_row & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                v_zp = tl.load(
                    VQ_Z + hkv * vqzh + rel_q[:, None] * vqzt + vg[None, :] * vqzg,
                    mask=q_row & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                v_deq = v_code * v_sc + v_zp
            if not CACHE_FP32:
                v_deq = v_deq.to(tl.bfloat16).to(tl.float32)
            v_vals = tl.where(q_row, v_deq, v_vals)

            rv = tl.load(
                RES_V + hkv * rvh + res_idx[:, None] * rvt + d_offs[None, :] * rvd,
                mask=r_row & d_mask[None, :],
                other=0.0,
            )
            v_vals = tl.where(r_row, rv.to(tl.float32), v_vals)

            acc = acc * alpha + tl.sum(p[:, None] * v_vals, axis=0)

        tl.store(PARTIAL_ACC + h_q * pah + split_id * pas + d_offs * pad, acc, mask=d_mask)
        tl.store(PARTIAL_M + h_q * pmh + split_id * pms, m_i)
        tl.store(PARTIAL_L + h_q * plh + split_id * pls, l_i)

    @triton.jit
    def _static_kivi_sparse_attn_splitk_reduce_kernel(
        PARTIAL_ACC,  # [Hq, NUM_SPLITS, D] fp32
        PARTIAL_M,  # [Hq, NUM_SPLITS] fp32
        PARTIAL_L,  # [Hq, NUM_SPLITS] fp32
        OUT,  # [1, Hq, 1, D]
        pah, pas, pad,
        pmh, pms,
        plh, pls,
        soh, sod,
        NUM_SPLITS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Split-K Stage 2: numerically stable log-sum-exp reduction across NUM_SPLITS."""
        h_q = tl.program_id(0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        m_glob = tl.full((), float("-inf"), tl.float32)
        l_glob = tl.full((), 0.0, tl.float32)
        acc_glob = tl.zeros([BLOCK_D], dtype=tl.float32)

        for s_idx in range(0, NUM_SPLITS):
            m_s = tl.load(PARTIAL_M + h_q * pmh + s_idx * pms)
            l_s = tl.load(PARTIAL_L + h_q * plh + s_idx * pls)
            acc_s = tl.load(PARTIAL_ACC + h_q * pah + s_idx * pas + d_offs * pad, mask=d_mask, other=0.0)
            has_s = l_s > 0.0
            new_m = tl.where(has_s, tl.maximum(m_glob, m_s), m_glob)
            alpha_g = tl.where(m_glob == float("-inf"), 0.0, tl.exp(m_glob - new_m))
            alpha_s = tl.where(has_s, tl.exp(m_s - new_m), 0.0)
            l_glob = l_glob * alpha_g + l_s * alpha_s
            acc_glob = acc_glob * alpha_g + acc_s * alpha_s
            m_glob = new_m

        inv_l = tl.where(l_glob > 0.0, 1.0 / l_glob, 0.0)
        out_ptr = OUT + h_q * soh + d_offs * sod
        tl.store(out_ptr, (acc_glob * inv_l).to(out_ptr.dtype.element_ty), mask=d_mask)


@dataclass
class KiviSplitKWorkspace:
    """Pre-allocated static FP32 workspace for CUDA-Graph-safe Split-K KIVI decode."""

    partial_acc: torch.Tensor  # [Hq, num_splits, D] fp32
    partial_m: torch.Tensor  # [Hq, num_splits] fp32
    partial_l: torch.Tensor  # [Hq, num_splits] fp32
    num_splits: int

    def bytes(self) -> int:
        return int(
            self.partial_acc.numel() * self.partial_acc.element_size()
            + self.partial_m.numel() * self.partial_m.element_size()
            + self.partial_l.numel() * self.partial_l.element_size()
        )


def allocate_kivi_splitk_workspace(
    num_q_heads: int,
    head_dim: int,
    num_splits: int,
    device: torch.device,
) -> KiviSplitKWorkspace:
    ns = max(1, int(num_splits))
    return KiviSplitKWorkspace(
        partial_acc=torch.empty((num_q_heads, ns, head_dim), dtype=torch.float32, device=device),
        partial_m=torch.empty((num_q_heads, ns), dtype=torch.float32, device=device),
        partial_l=torch.empty((num_q_heads, ns), dtype=torch.float32, device=device),
        num_splits=ns,
    )


@torch.no_grad()
def static_kivi_decode_append_and_flush(
    *,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    sink_k: torch.Tensor,
    sink_v: torch.Tensor,
    res_k: torch.Tensor,
    res_v: torch.Tensor,
    kq_p: torch.Tensor,
    kq_s: torch.Tensor,
    kq_z: torch.Tensor,
    vq_p: torch.Tensor,
    vq_s: torch.Tensor,
    vq_z: torch.Tensor | None,
    total_len_buf: torch.Tensor,
    quant_len_buf: torch.Tensor,
    sink_tokens: int,
    recent_window: int,
    group_size: int,
    key_bits: int,
    value_bits: int,
) -> None:
    """Append 1 token and conditionally flush 1 complete KIVI group in-place (CUDA-Graph safe)."""
    _, hkv, tq, d = k_new.shape
    if tq != 1:
        raise ValueError(f"static_kivi_decode_append_and_flush expects Tq=1, got {tq}")
    r_cap = int(res_k.shape[2])
    g = int(group_size)
    s = int(sink_tokens)
    w = int(recent_window)

    if TRITON_AVAILABLE and k_new.is_cuda:
        block_d = 1 << (d - 1).bit_length()
        _static_kivi_write_token_kernel[(hkv,)](
            k_new, v_new,
            sink_k, sink_v,
            res_k, res_v,
            total_len_buf,
            k_new.stride(1), k_new.stride(3),
            v_new.stride(1), v_new.stride(3),
            sink_k.stride(1), sink_k.stride(2), sink_k.stride(3),
            sink_v.stride(1), sink_v.stride(2), sink_v.stride(3),
            res_k.stride(1), res_k.stride(2), res_k.stride(3),
            res_v.stride(1), res_v.stride(2), res_v.stride(3),
            SINK_LEN=s,
            R_CAP=r_cap,
            D=d,
            BLOCK_D=block_d,
        )
        k_block_d = min(64, block_d)
        _static_kivi_flush_k_kernel[(hkv, triton.cdiv(d, k_block_d))](
            res_k,
            kq_p, kq_s, kq_z,
            total_len_buf,
            res_k.stride(1), res_k.stride(2), res_k.stride(3),
            kq_p.stride(1), kq_p.stride(2), kq_p.stride(3), kq_p.stride(4),
            kq_s.stride(1), kq_s.stride(2), kq_s.stride(4),
            kq_z.stride(1), kq_z.stride(2), kq_z.stride(4),
            SINK_LEN=s,
            RECENT_W=w,
            GROUP_SIZE=g,
            R_CAP=r_cap,
            KEY_BITS=int(key_bits),
            D=d,
            BLOCK_D=k_block_d,
        )
        if int(value_bits) == 4:
            assert vq_z is not None
            n_vg = d // g
            _static_kivi_flush_v4_kernel[(hkv, g, n_vg)](
                res_v,
                vq_p, vq_s, vq_z,
                total_len_buf,
                res_v.stride(1), res_v.stride(2), res_v.stride(3),
                vq_p.stride(1), vq_p.stride(2), vq_p.stride(3), vq_p.stride(4),
                vq_s.stride(1), vq_s.stride(2), vq_s.stride(3),
                vq_z.stride(1), vq_z.stride(2), vq_z.stride(3),
                SINK_LEN=s,
                RECENT_W=w,
                GROUP_SIZE=g,
                V_GROUP_SIZE=g,
                R_CAP=r_cap,
                N_VG=n_vg,
            )
        else:
            _static_kivi_flush_v8_kernel[(hkv, g)](
                res_v,
                vq_p, vq_s,
                total_len_buf,
                res_v.stride(1), res_v.stride(2), res_v.stride(3),
                vq_p.stride(1), vq_p.stride(2), vq_p.stride(3),
                vq_s.stride(1), vq_s.stride(2),
                SINK_LEN=s,
                RECENT_W=w,
                GROUP_SIZE=g,
                R_CAP=r_cap,
                D=d,
                BLOCK_D=block_d,
            )
        _static_kivi_advance_counters_kernel[(1,)](
            total_len_buf,
            quant_len_buf,
            SINK_LEN=s,
            RECENT_W=w,
            GROUP_SIZE=g,
        )
        return

    # --- Exact CPU / non-Triton reference path ---
    pos = int(total_len_buf.item())
    if pos < s:
        sink_k[:, :, pos : pos + 1, :].copy_(k_new)
        sink_v[:, :, pos : pos + 1, :].copy_(v_new)
    else:
        ring_idx = (pos - s) % r_cap
        res_k[:, :, ring_idx : ring_idx + 1, :].copy_(k_new)
        res_v[:, :, ring_idx : ring_idx + 1, :].copy_(v_new)

    new_total = pos + 1
    old_g = max(0, (pos - s - w) // g)
    new_g = max(0, (new_total - s - w) // g)
    if new_g > old_g:
        g_idx = old_g
        ring_start = (g_idx * g) % r_cap
        k_slice = res_k[:, :, ring_start : ring_start + g, :]
        v_slice = res_v[:, :, ring_start : ring_start + g, :]
        kq = quantize_kv_per_channel(k_slice, bits=int(key_bits), group_size=g, scale_dtype=kq_s.dtype)
        kq_p[:, :, g_idx : g_idx + 1, :, :].copy_(kq.payload)
        kq_s[:, :, g_idx : g_idx + 1, :, :].copy_(kq.scale)
        assert kq.zero_point is not None
        kq_z[:, :, g_idx : g_idx + 1, :, :].copy_(kq.zero_point)

        vq = quantize_kv_tensor(v_slice, bits=int(value_bits), group_size=g, scale_dtype=vq_s.dtype)
        t0 = g_idx * g
        t1 = t0 + g
        vq_p[:, :, t0:t1, ...].copy_(vq.payload)
        vq_s[:, :, t0:t1, ...].copy_(vq.scale)
        if vq_z is not None and vq.zero_point is not None:
            vq_z[:, :, t0:t1, ...].copy_(vq.zero_point)

    total_len_buf.fill_(new_total)
    quant_len_buf.fill_(new_g * g)


@torch.no_grad()
def triton_kivi_static_sparse_attention(
    q: torch.Tensor,  # [1, Hq, 1, D]
    kivi_layer: Any,
    token_slots: torch.Tensor,  # [1, 1, Ksel] int32/int64
    *,
    scaling: float,
    num_splits: int = 1,
    splitk_workspace: KiviSplitKWorkspace | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA-Graph-safe Fused KIVI Sparse Decode Attention over a `KiviStaticCacheLayer`.

    When `num_splits <= 1`, uses the original single-pass `_static_kivi_sparse_attn_decode_kernel`.
    When `num_splits > 1`, uses the two-stage Split-K kernels (`stage1` + `reduce`) with the
    pre-allocated static `splitk_workspace` (zero dynamic allocation inside CUDA Graph).
    """
    b, hq, tq, d = q.shape
    if b != 1 or tq != 1:
        raise ValueError(f"Expected [1, Hq, 1, D] query, got {tuple(q.shape)}")
    hkv = int(kivi_layer.num_kv_heads)
    n_rep = hq // hkv
    ksel = int(token_slots.shape[-1])
    s = int(kivi_layer.sink_tokens)
    g = int(kivi_layer.group_size)
    r_cap = int(kivi_layer.ring_capacity)
    key_bits = int(kivi_layer.key_bits)
    val_bits = int(kivi_layer.value_bits)
    ns = max(1, int(num_splits))

    if TRITON_AVAILABLE and q.is_cuda:
        block_d = 1 << (d - 1).bit_length()
        block_k = min(16, 1 << (max(1, ksel) - 1).bit_length())
        if out is None:
            out = torch.empty_like(q)
        sink_k = kivi_layer.sink_k
        sink_v = kivi_layer.sink_v
        kq_p, kq_s, kq_z = kivi_layer.kq_p, kivi_layer.kq_s, kivi_layer.kq_z
        vq_p, vq_s = kivi_layer.vq_p, kivi_layer.vq_s
        vq_z = kivi_layer.vq_z if kivi_layer.vq_z is not None else vq_s
        res_k, res_v = kivi_layer.res_k, kivi_layer.res_v

        vqd = vq_p.stride(3) if val_bits == 8 else 0
        vqg = vq_p.stride(3) if val_bits == 4 else 0
        vqo = vq_p.stride(4) if val_bits == 4 else 0
        vqsg = vq_s.stride(3) if val_bits == 4 else 0
        vqzg = vq_z.stride(3) if val_bits == 4 else 0

        if ns <= 1:
            _static_kivi_sparse_attn_decode_kernel[(hq,)](
                q,
                sink_k, sink_v,
                kq_p, kq_s, kq_z,
                vq_p, vq_s, vq_z,
                res_k, res_v,
                token_slots,
                kivi_layer.total_len_buf,
                kivi_layer.quant_len_buf,
                out,
                q.stride(1), q.stride(3),
                sink_k.stride(1), sink_k.stride(2), sink_k.stride(3),
                sink_v.stride(1), sink_v.stride(2), sink_v.stride(3),
                kq_p.stride(1), kq_p.stride(2), kq_p.stride(3), kq_p.stride(4),
                kq_s.stride(1), kq_s.stride(2), kq_s.stride(4),
                kq_z.stride(1), kq_z.stride(2), kq_z.stride(4),
                vq_p.stride(1), vq_p.stride(2), vqd, vqg, vqo,
                vq_s.stride(1), vq_s.stride(2), vqsg,
                vq_z.stride(1), vq_z.stride(2), vqzg,
                res_k.stride(1), res_k.stride(2), res_k.stride(3),
                res_v.stride(1), res_v.stride(2), res_v.stride(3),
                token_slots.stride(-1), out.stride(1), out.stride(3),
                n_rep, ksel, float(scaling),
                SINK_LEN=s,
                R_CAP=r_cap,
                KEY_BITS=key_bits,
                VAL_BITS=val_bits,
                K_GROUP_SIZE=g,
                V_GROUP_SIZE=g,
                D=d,
                BLOCK_D=block_d,
                BLOCK_K=block_k,
                CACHE_FP32=(kivi_layer.dtype == torch.float32),
                num_warps=4,
            )
            return out

        ws = splitk_workspace
        if ws is None or ws.num_splits < ns or ws.partial_acc.shape[0] != hq or ws.partial_acc.shape[2] != d:
            ws = allocate_kivi_splitk_workspace(hq, d, ns, q.device)
        split_len = (ksel + ns - 1) // ns
        _static_kivi_sparse_attn_splitk_stage1_kernel[(hq, ns)](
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
            vq_p.stride(1), vq_p.stride(2), vqd, vqg, vqo,
            vq_s.stride(1), vq_s.stride(2), vqsg,
            vq_z.stride(1), vq_z.stride(2), vqzg,
            res_k.stride(1), res_k.stride(2), res_k.stride(3),
            res_v.stride(1), res_v.stride(2), res_v.stride(3),
            token_slots.stride(-1),
            ws.partial_acc.stride(0), ws.partial_acc.stride(1), ws.partial_acc.stride(2),
            ws.partial_m.stride(0), ws.partial_m.stride(1),
            ws.partial_l.stride(0), ws.partial_l.stride(1),
            n_rep, ksel, split_len, float(scaling),
            SINK_LEN=s,
            R_CAP=r_cap,
            KEY_BITS=key_bits,
            VAL_BITS=val_bits,
            K_GROUP_SIZE=g,
            V_GROUP_SIZE=g,
            D=d,
            BLOCK_D=block_d,
            BLOCK_K=block_k,
            CACHE_FP32=(kivi_layer.dtype == torch.float32),
            num_warps=4,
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
        return out

    # --- Exact CPU / non-Triton reference path ---
    total = int(kivi_layer.total_len_buf.item())
    quant_len = int(kivi_layer.quant_len_buf.item())
    slots = token_slots.reshape(-1).to(torch.long)
    valid = (slots >= 0) & (slots < total)
    slots_safe = slots.clamp(0, max(0, total - 1))

    k_sel = torch.zeros((1, hkv, ksel, d), dtype=kivi_layer.dtype, device=q.device)
    v_sel = torch.zeros((1, hkv, ksel, d), dtype=kivi_layer.dtype, device=q.device)

    # Gather from sink
    in_sink = valid & (slots_safe < s)
    if bool(in_sink.any()):
        idx = slots_safe[in_sink]
        k_sel[:, :, in_sink, :] = kivi_layer.sink_k[:, :, idx, :]
        v_sel[:, :, in_sink, :] = kivi_layer.sink_v[:, :, idx, :]

    # Gather from quantized region (dequantize only active groups on CPU reference)
    rel = slots_safe - s
    in_quant = valid & (rel >= 0) & (rel < quant_len)
    if bool(in_quant.any()) and quant_len > 0:
        n_groups = quant_len // g
        from hhsa.cache.quantized_kv_cache import QuantizedTensor

        kq_qt = QuantizedTensor(
            payload=kivi_layer.kq_p[:, :, :n_groups, :, :],
            scale=kivi_layer.kq_s[:, :, :n_groups, :, :],
            zero_point=kivi_layer.kq_z[:, :, :n_groups, :, :],
            bits=key_bits,
            group_size=g,
            orig_shape=(1, hkv, quant_len, d),
            orig_dtype=kivi_layer.dtype,
            quant_axis="per_channel",
        )
        k_deq_all = dequantize_kv_per_channel(kq_qt)
        vq_qt = QuantizedTensor(
            payload=kivi_layer.vq_p[:, :, :quant_len, ...],
            scale=kivi_layer.vq_s[:, :, :quant_len, ...],
            zero_point=(None if val_bits == 8 else kivi_layer.vq_z[:, :, :quant_len, ...]),
            bits=val_bits,
            group_size=g if val_bits == 4 else d,
            orig_shape=(1, hkv, quant_len, d),
            orig_dtype=kivi_layer.dtype,
            quant_axis="per_token",
        )
        v_deq_all = dequantize_kv_tensor(vq_qt)
        rel_idx = rel[in_quant]
        k_sel[:, :, in_quant, :] = k_deq_all[:, :, rel_idx, :]
        v_sel[:, :, in_quant, :] = v_deq_all[:, :, rel_idx, :]

    # Gather from ring-buffered recent window
    in_res = valid & (rel >= quant_len)
    if bool(in_res.any()):
        res_idx = rel[in_res] % r_cap
        k_sel[:, :, in_res, :] = kivi_layer.res_k[:, :, res_idx, :]
        v_sel[:, :, in_res, :] = kivi_layer.res_v[:, :, res_idx, :]

    if n_rep > 1:
        k_sel = k_sel.repeat_interleave(n_rep, dim=1)
        v_sel = v_sel.repeat_interleave(n_rep, dim=1)

    scores = torch.matmul(q.to(torch.float32), k_sel.to(torch.float32).transpose(-1, -2)) * float(scaling)
    scores = scores.masked_fill(~valid.view(1, 1, 1, ksel), float("-inf"))
    all_invalid = ~valid.any()
    if bool(all_invalid):
        return torch.zeros_like(q)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(valid.view(1, 1, 1, ksel), probs, torch.zeros_like(probs))
    out = torch.matmul(probs, v_sel.to(torch.float32)).to(q.dtype)
    return out
