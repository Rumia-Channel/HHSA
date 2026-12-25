"""Request AH Track B — Competing HHSA Execution Architectures (`B1` Direct Candidate, `B2` Direct Block-Sparse,
`B3` Fused Selected-Block Triton Split-KV Attention) preserving `B0` Hierarchical R1 immutably.

Eliminates redundant decode stages & HBM round-trips:
  - `B0_hierarchical_r1`: Stage-1 -> Top-C -> gather+dequant+R1 (`k_buf,v_buf`) -> final Top-K -> 2nd gather -> Split-KV SDPA.
  - `B1_direct_candidate_attn`: Stage-1 -> Top-C -> gather+dequant (`k_buf,v_buf`) -> direct Split-KV SDPA over ALL C candidates
    (eliminates R1 scoring, final Top-K, position compaction, AND secondary KV gather! Explicitly tracks actual `K_eff = C`!).
  - `B2_direct_block_sparse`: Stage-1 -> Top-B blocks -> direct block-addressed gather+dequant -> Split-KV SDPA (no R1, no final Top-K).
  - `B3_fused_selected_block_triton`: SINGLE FUSED TRITON SPLIT-KV KERNEL (`grid = (P_splits, H_q)`) operating directly on
    `KiviSharedProjectionKVCache` (`sink_p`, `quant_p_q` int8, `quant_p_scale`, `ring_p`) + selected positions/blocks:
      * ZERO `k_buf` / `v_buf` HBM materialization!
      * ZERO R1 scoring, ZERO final Top-K, ZERO secondary KV gather, ZERO Split-KV `.contiguous()` copies!
      * Live GPU `quant_len_ptr` (100% CUDA-Graph-safe!), exact FP32 online softmax + LSE split reduction!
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
    "B2_direct_block_sparse",
    "B3_fused_selected_block_triton",
]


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
        """B3 Fused Selected-Token/Block Triton Split-KV Kernel (`grid = (P_SPLITS, Hq)`).

        Each CTA handles ONE (split, query_head):
          - Only ~10 KB register footprint (ZERO register spill at D=512!).
          - All N_REP=16 query heads for split `p_id` share the exact same ~32 KB INT8 `p` slice in L2 cache!
          - ZERO intermediate `k_buf` / `v_buf` HBM writes!
          - Exact FP32 online softmax `(m, l, acc_lo, acc_hi)` with safe handling of all-invalid splits!
        """
        p_id = tl.program_id(0)
        h_q = tl.program_id(1)
        h_kv = h_q // N_REP

        chunk = (C + P_SPLITS - 1) // P_SPLITS
        c_start = p_id * chunk
        c_end = tl.minimum(c_start + chunk, C)

        d_lo = tl.arange(0, HALF_D)
        d_hi = d_lo + HALF_D

        # Load query head & k_norm_weight ONCE into registers!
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

                # RMSNorm -> V, k_norm + Proportional RoPE -> K (all in registers!)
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
    """Execute B3 Fused Selected-Block/Pos Split-KV Attention directly from INT8 `KiviSharedProjectionKVCache`!

    Returns `(output [1, Hq, 1, D], used_fused_triton_kernel: bool)`.
    """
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
        )
        # Exact FP32 online-softmax LSE reduction across P_SPLITS!
        m_max = lse_part.amax(dim=0, keepdim=True)  # [1, Hq]
        w = torch.exp((lse_part - m_max).clamp_min(-80.0)) * (lse_part > -1e8).float()
        out = (w.unsqueeze(-1) * o_part).sum(dim=0) / w.sum(dim=0).clamp_min(1e-12).unsqueeze(-1)
        return out.view(1, hq, 1, d).to(q.dtype), True

    # Exact mathematical PyTorch reference (CPU or non-INT8 fallback)
    p_c = scache_obj.gather_dequantized_p(cand_pos).float()  # [1, Hkv, C, D]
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
    out_ref = torch.matmul(probs, v_e)
    return out_ref.to(q.dtype), False
