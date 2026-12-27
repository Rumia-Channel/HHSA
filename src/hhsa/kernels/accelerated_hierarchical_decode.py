"""Request W Phase D (P0-2 & D1/D3) — Zero-Sync, Lexicographically Exact, Graph-Safe & Fused Triton Decode Engine.

Key upgrades over Phase C:
  1. P0-2A Exact 3-Level `int64` Lexicographic Ordering (`lexicographic_topk_indices`):
     - Packs `(tier [2 bits] | IEEE-754 monotonic u32(score) [32 bits] | pos [28 bits])` into signed `int64`.
     - Mathematically guarantees ZERO positional score perturbation for ANY two unequal finite `float32` scores
       up to 268,435,455 tokens (completely replacing `+ cand_pos * 1e-6` AND Flat-mode `topk(valid_slot.float())`!).
  2. P0-2B Real Operation-Level Kernel Invocation Provenance (`KernelInvocationLedger`):
     - Counts exact runtime dispatches per distinct kernel (Triton INT8 block score, Triton INT8 fused recon+R1,
       Triton packed INT4 fused recon+R1, Triton generic norm+RoPE+R1, PyTorch fallbacks, PyTorch lexicographic Top-K,
       PyTorch SDPA). Never labels PyTorch Top-K or SDPA as custom Triton and never infers Triton from `device == cuda`.
  3. Phase D3 Direct Packed INT4 Fused Triton Kernel + Live Device-Pointer `quant_len_ptr`:
     - Both INT8 and packed INT4 fused Triton kernels read live GPU `quant_len_buf` (zero frozen Python `quant_len`!).
  4. Phase D1 True Graph-Safe Decode (`zero_sync_graph_safe_hierarchical_decode`):
     - Zero frozen Python `tk`, zero frozen absolute positions, zero frozen active block count, zero frozen ring offsets,
       zero host sync; operates over fixed bucket capacity `B_cap` with device-side `device_pos` masking!
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F

from hhsa.cache.incremental_block_indexer_cache import UniversalIncrementalBlockIndexerCache
from hhsa.cache.universal_static_cache import UniversalStaticCache
from hhsa.core.runtime_profiler import OperationLatencyProfiler
from hhsa.kernels.triton_d512_kivi_shared_kv import apply_proportional_rope

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    _TRITON_AVAILABLE = False


@dataclass
class KernelInvocationLedger:
    """P0-2B Authoritative operation-level kernel execution counter (ZERO inferred/guessed flags!)."""

    triton_int8_block_score_calls: int = 0
    pytorch_block_score_fallback_calls: int = 0
    triton_kivi_int8_fused_gather_norm_rope_r1_calls: int = 0
    triton_kivi_int8_gather_only_no_r1_calls: int = 0
    triton_kivi_int4_fused_gather_norm_rope_r1_calls: int = 0
    triton_shared_proj_norm_rope_r1_calls: int = 0
    pytorch_kv_reconstruct_fallback_calls: int = 0
    pytorch_dual_kv_gather_calls: int = 0
    pytorch_lexicographic_topk_calls: int = 0
    pytorch_sdpa_sparse_attn_calls: int = 0
    triton_b2b_direct_block_id_gather_calls: int = 0
    triton_b3_fused_selected_block_attn_calls: int = 0
    triton_b3b_tensorcore_block_id_attn_calls: int = 0
    r1_score_computations: int = 0
    secondary_kv_gather_calls: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    def reset(self) -> None:
        for k in self.__dataclass_fields__:
            setattr(self, k, 0)


def lexicographic_topk_indices(
    scores: torch.Tensor,         # [..., N] float32
    positions: torch.Tensor,      # [..., N] int64 (0 .. 268,435,455)
    valid_mask: torch.Tensor,     # [..., N] bool
    protected_mask: torch.Tensor, # [..., N] bool (protected slots rank in tier 2 above regular tier 1)
    k: int,
) -> torch.Tensor:
    """P0-2A Exact 3-level `(tier, exact_float32_score, exact_pos)` lexicographic Top-K via bit-packed `int64`.

    - Tier 2: valid & protected (sinks/recent); breaks ties among protected slots strictly by larger `pos`.
    - Tier 1: valid & non-protected; preserves EVERY strictly unequal finite `float32` score (even 1-ULP apart
      at position 256K or 268M!), breaking ONLY exact equal scores by larger `pos`.
    - Tier 0: invalid slots (always ranked strictly below every valid slot).
    - Zero host sync, zero `.item()`, 100% CUDA-Graph-safe on CPU & CUDA!
    """
    s = scores.to(torch.float32)
    # Sanitize non-finite values to -FLT_MAX and canonicalize -0.0 -> +0.0
    s = torch.where(torch.isfinite(s), s, torch.full_like(s, -3.4e38))
    s = torch.where(s == 0.0, torch.zeros_like(s), s)

    bits = s.contiguous().view(torch.int32).to(torch.int64)
    # IEEE-754 total-order mapping into unsigned 32-bit range [0, 0xFFFFFFFF] stored in int64:
    #   bits >= 0 (+0.0 .. +FLT_MAX): bits + 0x80000000
    #   bits <  0 (-FLT_MAX .. -eps): 0x80000000 - (bits & 0x7FFFFFFF)
    u32 = torch.where(bits >= 0, bits + 0x80000000, 0x80000000 - (bits & 0x7FFFFFFF))
    prot_valid = protected_mask & valid_mask
    u32_eff = torch.where(prot_valid, torch.zeros_like(u32), u32)
    tier = torch.where(valid_mask, torch.where(prot_valid, 2, 1), 0).to(torch.int64)
    pos_28 = positions.to(torch.int64) & 0x0FFFFFFF  # supports up to 268,435,455 tokens!
    key64 = (tier << 60) | (u32_eff << 28) | pos_28
    return torch.topk(key64, k=int(k), dim=-1).indices


if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_int8_block_score_kernel(
        q_ptr,          # [d_idx] fp32
        bk_ptr,         # [max_blocks, d_idx] int8
        bs_ptr,         # [max_blocks] fp32
        out_ptr,        # [max_blocks] fp32
        num_blocks,
        d_idx: tl.constexpr,
        inv_sqrt_d: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b_offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
        b_mask = b_offs < num_blocks
        d_offs = tl.arange(0, d_idx)
        q_vec = tl.load(q_ptr + d_offs).to(tl.float32)
        bk_vals = tl.load(bk_ptr + b_offs[:, None] * d_idx + d_offs[None, :], mask=b_mask[:, None], other=0).to(tl.float32)
        scales = tl.load(bs_ptr + b_offs, mask=b_mask, other=1.0).to(tl.float32)
        dots = tl.sum(bk_vals * q_vec[None, :], axis=1) * scales * inv_sqrt_d
        tl.store(out_ptr + b_offs, dots, mask=b_mask)

    @triton.jit
    def _triton_shared_proj_norm_rope_r1_kernel(
        p_ptr,          # [Hkv, C, D] fp32/bf16 raw reconstructed p_c
        knw_ptr,        # [D] fp32 k_norm_weight
        cos_ptr,        # [C, D//2] fp32
        sin_ptr,        # [C, D//2] fp32
        q_ptr,          # [Hq, D] fp32
        k_out_ptr,      # [Hkv, C, D] bf16/fp32
        v_out_ptr,      # [Hkv, C, D] bf16/fp32
        r1_out_ptr,     # [C] fp32
        C,
        Hq: tl.constexpr,
        Hkv: tl.constexpr,
        N_REP: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        scaling,
    ):
        """Fused K3+K4 kernel: p_c -> RMSNorm (V) + k_norm_w + Proportional RoPE (K) + R1 mean-head FP32 QK score."""
        c_idx = tl.program_id(0)
        if c_idx >= C:
            return
        d_lo = tl.arange(0, HALF_D)
        d_hi = d_lo + HALF_D
        cos_v = tl.load(cos_ptr + c_idx * HALF_D + d_lo).to(tl.float32)
        sin_v = tl.load(sin_ptr + c_idx * HALF_D + d_lo).to(tl.float32)
        kn_lo = tl.load(knw_ptr + d_lo).to(tl.float32)
        kn_hi = tl.load(knw_ptr + d_hi).to(tl.float32)

        score_acc = tl.zeros((), dtype=tl.float32)
        for h_kv in range(Hkv):
            base = (h_kv * C + c_idx) * D
            p_lo = tl.load(p_ptr + base + d_lo).to(tl.float32)
            p_hi = tl.load(p_ptr + base + d_hi).to(tl.float32)
            mean_sq = (tl.sum(p_lo * p_lo, axis=0) + tl.sum(p_hi * p_hi, axis=0)) / D
            inv_rms = tl.rsqrt(mean_sq + 1e-6)
            v_lo = p_lo * inv_rms
            v_hi = p_hi * inv_rms
            tl.store(v_out_ptr + base + d_lo, v_lo)
            tl.store(v_out_ptr + base + d_hi, v_hi)

            kn_p_lo = v_lo * kn_lo
            kn_p_hi = v_hi * kn_hi
            k_lo = kn_p_lo * cos_v - kn_p_hi * sin_v
            k_hi = kn_p_hi * cos_v + kn_p_lo * sin_v
            tl.store(k_out_ptr + base + d_lo, k_lo)
            tl.store(k_out_ptr + base + d_hi, k_hi)

            for r_i in range(N_REP):
                h_q = h_kv * N_REP + r_i
                q_lo = tl.load(q_ptr + h_q * D + d_lo).to(tl.float32)
                q_hi = tl.load(q_ptr + h_q * D + d_hi).to(tl.float32)
                score_acc += (tl.sum(q_lo * k_lo, axis=0) + tl.sum(q_hi * k_hi, axis=0)) * scaling

        tl.store(r1_out_ptr + c_idx, score_acc / Hq)

    @triton.jit
    def _triton_kivi_int8_fused_gather_norm_rope_r1_kernel(
        sink_p_ptr,      # [Hkv, S_sink, D] bf16/fp32
        quant_q_ptr,     # [Hkv, max_groups, G, D] int8
        quant_s_ptr,     # [Hkv, max_groups, D] fp32
        ring_p_ptr,      # [Hkv, R_cap, D] bf16/fp32
        cand_pos_ptr,    # [C] int64
        quant_len_ptr,   # [1] int64 LIVE device-side quant_len (CUDA-Graph-safe!)
        knw_ptr,         # [D] fp32
        cos_ptr,         # [max_seq, D//2] fp32
        sin_ptr,         # [max_seq, D//2] fp32
        q_ptr,           # [Hq, D] fp32
        k_out_ptr,       # [Hkv, C, D] bf16/fp32
        v_out_ptr,       # [Hkv, C, D] bf16/fp32
        r1_out_ptr,      # [C] fp32
        C,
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
        COMPUTE_R1: tl.constexpr = True,
    ):
        """Fused K2+K3(+K4) INT8 kernel reading live GPU `quant_len_ptr` (CUDA-Graph-safe!).
        Request AI P0-2.1: When `COMPUTE_R1=False`, Triton compiles away 100% of query loads, R1 dots, and r1_out stores!
        """
        c_idx = tl.program_id(0)
        if c_idx >= C:
            return
        pos = tl.load(cand_pos_ptr + c_idx).to(tl.int64)
        quant_len = tl.load(quant_len_ptr).to(tl.int64)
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

        score_acc = tl.zeros((), dtype=tl.float32)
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
            out_base = (h_kv * C + c_idx) * D
            tl.store(v_out_ptr + out_base + d_lo, v_lo)
            tl.store(v_out_ptr + out_base + d_hi, v_hi)

            kn_p_lo = v_lo * kn_lo
            kn_p_hi = v_hi * kn_hi
            k_lo = kn_p_lo * cos_v - kn_p_hi * sin_v
            k_hi = kn_p_hi * cos_v + kn_p_lo * sin_v
            tl.store(k_out_ptr + out_base + d_lo, k_lo)
            tl.store(k_out_ptr + out_base + d_hi, k_hi)

            if COMPUTE_R1:
                for r_i in range(N_REP):
                    h_q = h_kv * N_REP + r_i
                    q_lo = tl.load(q_ptr + h_q * D + d_lo).to(tl.float32)
                    q_hi = tl.load(q_ptr + h_q * D + d_hi).to(tl.float32)
                    score_acc += (tl.sum(q_lo * k_lo, axis=0) + tl.sum(q_hi * k_hi, axis=0)) * scaling

        if COMPUTE_R1:
            tl.store(r1_out_ptr + c_idx, score_acc / Hq)

    @triton.jit
    def _triton_kivi_int4_fused_gather_norm_rope_r1_kernel(
        sink_p_ptr,      # [Hkv, S_sink, D] bf16/fp32
        quant_q_ptr,     # [Hkv, max_groups, G//2, D] uint8 (packed 2x4-bit nibbles, offset +8)
        quant_s_ptr,     # [Hkv, max_groups, D] fp32
        ring_p_ptr,      # [Hkv, R_cap, D] bf16/fp32
        cand_pos_ptr,    # [C] int64
        quant_len_ptr,   # [1] int64 LIVE device-side quant_len (CUDA-Graph-safe!)
        knw_ptr,         # [D] fp32
        cos_ptr,         # [max_seq, D//2] fp32
        sin_ptr,         # [max_seq, D//2] fp32
        q_ptr,           # [Hq, D] fp32
        k_out_ptr,       # [Hkv, C, D] bf16/fp32
        v_out_ptr,       # [Hkv, C, D] bf16/fp32
        r1_out_ptr,      # [C] fp32
        C,
        S_sink: tl.constexpr,
        G: tl.constexpr,
        HALF_G: tl.constexpr,
        max_groups: tl.constexpr,
        R_cap: tl.constexpr,
        Hq: tl.constexpr,
        Hkv: tl.constexpr,
        N_REP: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        scaling,
    ):
        """Phase D3 Direct Packed INT4 Fused K2+K3+K4 kernel reading live GPU `quant_len_ptr`!"""
        c_idx = tl.program_id(0)
        if c_idx >= C:
            return
        pos = tl.load(cand_pos_ptr + c_idx).to(tl.int64)
        quant_len = tl.load(quant_len_ptr).to(tl.int64)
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
        byte_idx = in_grp // 2
        nib_shift = (in_grp & 1) * 4
        ring_idx = rel % R_cap

        score_acc = tl.zeros((), dtype=tl.float32)
        for h_kv in range(Hkv):
            if is_sink:
                s_base = (h_kv * S_sink + pos) * D
                p_lo = tl.load(sink_p_ptr + s_base + d_lo).to(tl.float32)
                p_hi = tl.load(sink_p_ptr + s_base + d_hi).to(tl.float32)
            elif is_quant:
                q_base = ((h_kv * max_groups + grp_idx) * HALF_G + byte_idx) * D
                sc_base = (h_kv * max_groups + grp_idx) * D
                b_lo = tl.load(quant_q_ptr + q_base + d_lo).to(tl.int32)
                b_hi = tl.load(quant_q_ptr + q_base + d_hi).to(tl.int32)
                q_lo = (((b_lo >> nib_shift) & 0xF) - 8).to(tl.float32)
                q_hi = (((b_hi >> nib_shift) & 0xF) - 8).to(tl.float32)
                p_lo = q_lo * tl.load(quant_s_ptr + sc_base + d_lo).to(tl.float32)
                p_hi = q_hi * tl.load(quant_s_ptr + sc_base + d_hi).to(tl.float32)
            else:
                r_base = (h_kv * R_cap + ring_idx) * D
                p_lo = tl.load(ring_p_ptr + r_base + d_lo).to(tl.float32)
                p_hi = tl.load(ring_p_ptr + r_base + d_hi).to(tl.float32)

            mean_sq = (tl.sum(p_lo * p_lo, axis=0) + tl.sum(p_hi * p_hi, axis=0)) / D
            inv_rms = tl.rsqrt(mean_sq + 1e-6)
            v_lo = p_lo * inv_rms
            v_hi = p_hi * inv_rms
            out_base = (h_kv * C + c_idx) * D
            tl.store(v_out_ptr + out_base + d_lo, v_lo)
            tl.store(v_out_ptr + out_base + d_hi, v_hi)

            kn_p_lo = v_lo * kn_lo
            kn_p_hi = v_hi * kn_hi
            k_lo = kn_p_lo * cos_v - kn_p_hi * sin_v
            k_hi = kn_p_hi * cos_v + kn_p_lo * sin_v
            tl.store(k_out_ptr + out_base + d_lo, k_lo)
            tl.store(k_out_ptr + out_base + d_hi, k_hi)

            for r_i in range(N_REP):
                h_q = h_kv * N_REP + r_i
                q_lo = tl.load(q_ptr + h_q * D + d_lo).to(tl.float32)
                q_hi = tl.load(q_ptr + h_q * D + d_hi).to(tl.float32)
                score_acc += (tl.sum(q_lo * k_lo, axis=0) + tl.sum(q_hi * k_hi, axis=0)) * scaling

        tl.store(r1_out_ptr + c_idx, score_acc / Hq)


def score_int8_block_indexer_fast(
    ic: UniversalIncrementalBlockIndexerCache,
    layer_idx: int,
    q_idx: torch.Tensor,  # [1, 1, d_idx]
    *,
    use_triton: bool = True,
    num_blocks_override: int | None = None,
    out_buf: torch.Tensor | None = None,
    ledger: KernelInvocationLedger | None = None,
) -> torch.Tensor:
    """Zero-sync O(S/r) block scoring directly over static INT8/BF16/FP32 block storage (records actual kernel ledger!)."""
    slot = ic._slots[int(layer_idx)]
    nb = int(num_blocks_override) if num_blocks_override is not None else slot.num_completed_blocks
    qf = q_idx[0, 0].float().contiguous()
    d_idx = slot.d_idx
    inv_sqrt_d = 1.0 / math.sqrt(max(1, d_idx))

    if nb > 0 and slot.precision == "int8" and use_triton and _TRITON_AVAILABLE and qf.is_cuda and (d_idx & (d_idx - 1)) == 0:
        assert slot.block_scales is not None
        out = out_buf[:nb] if (out_buf is not None and out_buf.numel() >= nb) else torch.empty((nb,), device=qf.device, dtype=torch.float32)
        BLOCK_B = 64 if d_idx <= 128 else (32 if d_idx <= 256 else (16 if d_idx <= 512 else 8))
        grid = ((nb + BLOCK_B - 1) // BLOCK_B,)
        _triton_int8_block_score_kernel[grid](
            qf,
            slot.block_keys[0],
            slot.block_scales[0, :, 0],
            out,
            nb,
            d_idx=d_idx,
            inv_sqrt_d=inv_sqrt_d,
            BLOCK_B=BLOCK_B,
        )
        if ledger is not None:
            ledger.triton_int8_block_score_calls += 1
        comp_sc = out
    elif nb > 0:
        if slot.precision == "int8":
            assert slot.block_scales is not None
            bk_f = slot.block_keys[0, :nb, :].float() * slot.block_scales[0, :nb, :]
        else:
            bk_f = slot.block_keys[0, :nb, :].float()
        comp_sc = torch.matmul(bk_f, qf) * inv_sqrt_d
        if ledger is not None:
            ledger.pytorch_block_score_fallback_calls += 1
    else:
        comp_sc = torch.empty((0,), device=qf.device, dtype=torch.float32)

    if num_blocks_override is not None:
        return comp_sc

    if slot.partial_count > 0:
        pm = slot.partial_sum[0] / float(slot.partial_count)
        part_sc = (torch.dot(pm, qf) * inv_sqrt_d).unsqueeze(0)
        sc = torch.cat([comp_sc, part_sc], dim=0) if nb > 0 else part_sc
    else:
        sc = comp_sc

    if slot.block_spreads is not None and ic.spread_bonus_alpha > 0.0 and sc.numel() > 0:
        q_norm = torch.linalg.norm(qf) * inv_sqrt_d
        sp_c = slot.block_spreads[0, :nb, 0] if nb > 0 else torch.empty((0,), device=qf.device, dtype=torch.float32)
        if slot.partial_count > 0:
            pm = slot.partial_sum[0] / float(slot.partial_count)
            part_sp = (slot.partial_sq_sum[0, 0] / float(slot.partial_count) - pm.pow(2).sum()).clamp_min(0.0).sqrt().unsqueeze(0)
            all_sp = torch.cat([sp_c, part_sp], dim=0) if nb > 0 else part_sp
        else:
            all_sp = sp_c
        sc = sc + (ic.spread_bonus_alpha * q_norm * all_sp)
    return sc


@dataclass
class StaticHierarchicalWorkspace:
    """Pre-allocated fixed-address workspace for zero-sync K1..K6 hierarchical decode (CUDA-Graph-safe!)."""

    max_candidates: int
    max_k: int
    num_kv_heads: int
    head_dim: int
    k_cand: torch.Tensor       # [1, Hkv, max_candidates, D]
    v_cand: torch.Tensor       # [1, Hkv, max_candidates, D]
    r1_scores: torch.Tensor    # [max_candidates] fp32
    offsets_r: torch.Tensor    # [max_r] int64
    block_scores_buf: torch.Tensor  # [max_blocks_cap] fp32
    block_ids_buf: torch.Tensor     # [max_blocks_cap] int64
    sink_offsets: torch.Tensor      # [max_sink] int64
    recent_offsets: torch.Tensor    # [max_recent] int64
    b3_o_part: torch.Tensor | None = None    # [64, Hq_max, D] fp32 static scratch for B3/B3b fused Triton Split-KV
    b3_lse_part: torch.Tensor | None = None  # [64, Hq_max] fp32 static scratch for B3/B3b fused Triton Split-KV
    b2b_valid_buf: torch.Tensor | None = None    # [max_candidates] uint8 static scratch for B2b genuine block-ID
    diag_out_buf: torch.Tensor | None = None     # [1, Hq, 1, D] static scratch for Track A diag_A1 bypass
    diag_top_cb_buf: torch.Tensor | None = None  # [max_candidates] int64 static precomputed block IDs for diag_A2

    @classmethod
    def allocate(
        cls,
        *,
        max_candidates: int,
        max_k: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int,
        device: torch.device | str,
        dtype: torch.dtype,
        max_blocks_cap: int = 65536,
        max_sink: int = 32,
        max_recent: int = 64,
        num_q_heads: int = 16,
    ) -> "StaticHierarchicalWorkspace":
        dev = torch.device(device)
        return cls(
            max_candidates=int(max_candidates),
            max_k=int(max_k),
            num_kv_heads=int(num_kv_heads),
            head_dim=int(head_dim),
            k_cand=torch.zeros((1, int(num_kv_heads), int(max_candidates), int(head_dim)), device=dev, dtype=dtype),
            v_cand=torch.zeros((1, int(num_kv_heads), int(max_candidates), int(head_dim)), device=dev, dtype=dtype),
            r1_scores=torch.zeros((int(max_candidates),), device=dev, dtype=torch.float32),
            offsets_r=torch.arange(max(16, int(block_size)), device=dev, dtype=torch.long),
            block_scores_buf=torch.zeros((int(max_blocks_cap),), device=dev, dtype=torch.float32),
            block_ids_buf=torch.arange(int(max_blocks_cap), device=dev, dtype=torch.long),
            sink_offsets=torch.arange(int(max_sink), device=dev, dtype=torch.long),
            recent_offsets=torch.arange(int(max_recent), device=dev, dtype=torch.long),
            b3_o_part=torch.zeros((64, int(num_q_heads), int(head_dim)), device=dev, dtype=torch.float32),
            b3_lse_part=torch.zeros((64, int(num_q_heads)), device=dev, dtype=torch.float32),
            b2b_valid_buf=torch.ones((int(max_candidates),), device=dev, dtype=torch.uint8),
            diag_out_buf=torch.zeros((1, int(num_q_heads), 1, int(head_dim)), device=dev, dtype=dtype),
            diag_top_cb_buf=torch.arange(int(max_candidates), device=dev, dtype=torch.long),
        )

    def bytes_allocated(self) -> int:
        ts = [
            self.k_cand, self.v_cand, self.r1_scores, self.offsets_r,
            self.block_scores_buf, self.block_ids_buf, self.sink_offsets, self.recent_offsets,
        ]
        if self.b3_o_part is not None:
            ts.append(self.b3_o_part)
        if self.b3_lse_part is not None:
            ts.append(self.b3_lse_part)
        return int(sum(t.numel() * t.element_size() for t in ts))


def _reconstruct_candidates_and_r1(
    *,
    q: torch.Tensor,
    l_idx: int,
    cand_pos: torch.Tensor,
    active_static: UniversalStaticCache,
    workspace: StaticHierarchicalWorkspace,
    k_norm_weight: torch.Tensor | None,
    cos_h: torch.Tensor | None,
    sin_h: torch.Tensor | None,
    scaling: float,
    rerank_mode: str,
    use_triton: bool,
    ledger: KernelInvocationLedger | None,
    compute_r1: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass candidate gather + dequant + RMSNorm + RoPE + FP32 R1 scoring (reuses k_buf, v_buf for SDPA!)."""
    _b, hq, _tq, d = q.shape
    spec = active_static.specs[int(l_idx)]
    hkv = int(spec.num_kv_heads)
    n_rep = hq // hkv
    c_fixed = int(cand_pos.numel())

    k_buf = workspace.k_cand[:, :, :c_fixed, :]
    v_buf = workspace.v_cand[:, :, :c_fixed, :]
    r1_buf = workspace.r1_scores[:c_fixed]

    if spec.kind == "shared_projection_kv":
        assert k_norm_weight is not None and cos_h is not None and sin_h is not None
        scache_obj = None
        try:
            scache_obj = active_static.get_shared_proj_cache(l_idx)
        except TypeError:
            scache_obj = None
        if (
            use_triton
            and _TRITON_AVAILABLE
            and q.is_cuda
            and (d & (d - 1)) == 0
            and scache_obj is not None
            and int(scache_obj.config.sink_tokens) > 0
            and int(scache_obj.config.bits) in (4, 8)
        ):
            knw_f = k_norm_weight.float().contiguous()
            if int(scache_obj.config.bits) == 8:
                # Request AI P0-2.1: When compute_r1=False, skip FP32 q conversion & compile away ALL R1 loads/dots/stores!
                qf_arg = q[0, :, 0, :].float().contiguous() if compute_r1 else q[0, :, 0, :]
                _triton_kivi_int8_fused_gather_norm_rope_r1_kernel[(c_fixed,)](
                    scache_obj.sink_p,
                    scache_obj.quant_p_q,
                    scache_obj.quant_p_scale,
                    scache_obj.ring_p,
                    cand_pos.contiguous(),
                    scache_obj.quant_len_buf,
                    knw_f,
                    cos_h.contiguous(),
                    sin_h.contiguous(),
                    qf_arg,
                    k_buf,
                    v_buf,
                    r1_buf,
                    c_fixed,
                    S_sink=int(scache_obj.config.sink_tokens),
                    G=int(scache_obj.config.group_size),
                    max_groups=int(scache_obj.max_groups),
                    R_cap=int(scache_obj.ring_cap),
                    Hq=hq,
                    Hkv=hkv,
                    N_REP=n_rep,
                    D=d,
                    HALF_D=d // 2,
                    scaling=float(scaling),
                    COMPUTE_R1=bool(compute_r1),
                )
                if ledger is not None:
                    if compute_r1:
                        ledger.triton_kivi_int8_fused_gather_norm_rope_r1_calls += 1
                        ledger.r1_score_computations += 1
                    else:
                        ledger.triton_kivi_int8_gather_only_no_r1_calls += 1
            else:
                qf_2d = q[0, :, 0, :].float().contiguous()
                _triton_kivi_int4_fused_gather_norm_rope_r1_kernel[(c_fixed,)](
                    scache_obj.sink_p,
                    scache_obj.quant_p_q,
                    scache_obj.quant_p_scale,
                    scache_obj.ring_p,
                    cand_pos.contiguous(),
                    scache_obj.quant_len_buf,
                    knw_f,
                    cos_h.contiguous(),
                    sin_h.contiguous(),
                    qf_2d,
                    k_buf,
                    v_buf,
                    r1_buf,
                    c_fixed,
                    S_sink=int(scache_obj.config.sink_tokens),
                    G=int(scache_obj.config.group_size),
                    HALF_G=int(scache_obj.config.group_size) // 2,
                    max_groups=int(scache_obj.max_groups),
                    R_cap=int(scache_obj.ring_cap),
                    Hq=hq,
                    Hkv=hkv,
                    N_REP=n_rep,
                    D=d,
                    HALF_D=d // 2,
                    scaling=float(scaling),
                )
                if ledger is not None:
                    ledger.triton_kivi_int4_fused_gather_norm_rope_r1_calls += 1
        else:
            p_c = active_static.gather_shared_p(l_idx, cand_pos)
            if use_triton and _TRITON_AVAILABLE and q.is_cuda and (d & (d - 1)) == 0:
                cos_c = cos_h[cand_pos].contiguous()
                sin_c = sin_h[cand_pos].contiguous()
                qf_2d = q[0, :, 0, :].float().contiguous()
                knw_f = k_norm_weight.float().contiguous()
                _triton_shared_proj_norm_rope_r1_kernel[(c_fixed,)](
                    p_c.contiguous(), knw_f, cos_c, sin_c, qf_2d,
                    k_buf, v_buf, r1_buf,
                    c_fixed, Hq=hq, Hkv=hkv, N_REP=n_rep, D=d, HALF_D=d // 2, scaling=float(scaling),
                )
                if ledger is not None:
                    ledger.triton_shared_proj_norm_rope_r1_calls += 1
            else:
                pf = p_c.float()
                rms = torch.rsqrt(pf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                v_fp32 = pf * rms
                k_fp32 = apply_proportional_rope(
                    v_fp32 * k_norm_weight.float().view(1, 1, 1, d),
                    cos_h[cand_pos].view(1, 1, c_fixed, d // 2),
                    sin_h[cand_pos].view(1, 1, c_fixed, d // 2),
                )
                k_buf.copy_(k_fp32.to(q.dtype))
                v_buf.copy_(v_fp32.to(q.dtype))
                if rerank_mode == "R1_compressed_kv_qk":
                    # P0-2 Exact FP32 R1 parity with Triton kernels (no premature BF16 truncation before R1 dot!)
                    qg = q[0, :, 0, :].float().view(hkv, n_rep, d)
                    r1_buf.copy_((torch.einsum("hrd,hcd->hrc", qg, k_fp32[0]) * float(scaling)).mean(dim=(0, 1)))
                if ledger is not None:
                    ledger.pytorch_kv_reconstruct_fallback_calls += 1
    else:
        k_c, v_c = active_static.gather_kv(l_idx, cand_pos)
        k_buf.copy_(k_c.to(q.dtype))
        v_buf.copy_(v_c.to(q.dtype))
        if rerank_mode == "R1_compressed_kv_qk":
            qg = q[0, :, 0, :].float().view(hkv, n_rep, d)
            r1_buf.copy_((torch.einsum("hrd,hcd->hrc", qg, k_c[0].float()) * float(scaling)).mean(dim=(0, 1)))
        if ledger is not None:
            ledger.pytorch_dual_kv_gather_calls += 1
    return k_buf, v_buf, r1_buf


def native_sparse_splitkv_attention(
    q: torch.Tensor,                      # [1, Hq, 1, D]
    k_sel: torch.Tensor,                  # [1, Hkv, K, D]  (NATIVE MQA/GQA — ZERO head expansion!)
    v_sel: torch.Tensor,                  # [1, Hkv, K, D]
    *,
    scaling: float,
    p_splits: int = 32,
    sel_valid: torch.Tensor | None = None,  # optional [1, 1, 1, K] bool mask
) -> torch.Tensor:
    """Request AC Track D (§6.1, §6.3) — Native MQA/GQA Sparse Split-KV Attention (CUDA-Graph-safe!).

    Operates directly on native `[1, H_kv, K, D]` without ever expanding KV heads to `H_q`:
      - Folds `P` KV splits into the batch dimension (`[P, H_kv, seg_l, D]`) so H100 launches
        `P * H_kv` CTAs instead of `H_kv` CTAs!
      - Handles BOTH aligned (`K % (16*P) == 0`, zero-copy!) AND non-aligned `K` (tail pad + exact mask).
      - Exact FP32 online-softmax LSE reduction with safe handling of completely-masked splits (zero NaN!).
    """
    _b, hq, _tq, d = q.shape
    hkv = int(k_sel.shape[1])
    k_len = int(k_sel.shape[2])
    n_rep = hq // hkv
    p = max(1, min(int(p_splits), max(1, k_len // 16)))
    if p <= 1:
        if q.is_cuda and d > 256 and n_rep > 1:
            return F.scaled_dot_product_attention(
                q.view(1, hkv, n_rep, d), k_sel, v_sel, attn_mask=sel_valid, scale=float(scaling),
            ).view(1, hq, 1, d)
        return F.scaled_dot_product_attention(q, k_sel, v_sel, attn_mask=sel_valid, scale=float(scaling), enable_gqa=(n_rep > 1))

    # Align segment length to multiple of 16 for efficient_attention tensor-core alignment!
    seg_l = ((k_len + p * 16 - 1) // (p * 16)) * 16
    k_pad = p * seg_l
    pad_n = k_pad - k_len
    if pad_n > 0:
        k_use = F.pad(k_sel, (0, 0, 0, pad_n))
        v_use = F.pad(v_sel, (0, 0, 0, pad_n))
        if sel_valid is not None:
            valid_1d = F.pad(sel_valid.reshape(k_len), (0, pad_n), value=False)
        else:
            valid_1d = torch.arange(k_pad, device=q.device) < k_len
    else:
        k_use = k_sel
        v_use = v_sel
        valid_1d = sel_valid.reshape(k_len) if sel_valid is not None else None

    # Native MQA/GQA view: [1, Hkv, P, seg_l, D] -> [P, Hkv, seg_l, D] (ZERO expansion to Hq!)
    k_p = k_use.view(1, hkv, p, seg_l, d).squeeze(0).transpose(0, 1).contiguous()
    v_p = v_use.view(1, hkv, p, seg_l, d).squeeze(0).transpose(0, 1).contiguous()
    q_p = q.view(1, hkv, n_rep, d).expand(p, hkv, n_rep, d).contiguous()

    bias_p: torch.Tensor | None = None
    split_has_valid: torch.Tensor | None = None
    if valid_1d is not None:
        v_2d = valid_1d.view(p, seg_l)  # [P, seg_l]
        split_has_valid = v_2d.any(dim=-1).view(p, 1, 1)  # [P, 1, 1]
        # Avoid all-(-1e4) NaN inside a completely padded split by unmasking slot 0 locally & zeroing via split_has_valid!
        v_safe = v_2d.clone()
        v_safe[:, 0] = v_safe[:, 0] | (~v_2d.any(dim=-1))
        bias_p = torch.where(
            v_safe,
            torch.zeros((), device=q.device, dtype=q.dtype),
            torch.full((), -1e4, device=q.device, dtype=q.dtype),
        ).view(p, 1, 1, seg_l).expand(p, hkv, n_rep, seg_l)

    if q.is_cuda and hasattr(torch.ops.aten, "_scaled_dot_product_efficient_attention"):
        o_p, lse_p, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
            q_p, k_p, v_p, bias_p, True, 0.0, False, scale=float(scaling),
        )
        lse_p = lse_p[..., :n_rep].float()  # [P, Hkv, n_rep]
        o_pf = o_p.float()                   # [P, Hkv, n_rep, D]
    else:
        sc_p = torch.matmul(q_p.float(), k_p.float().transpose(-1, -2)) * float(scaling)
        if bias_p is not None:
            sc_p = sc_p + bias_p.float()
        lse_p = torch.logsumexp(sc_p, dim=-1)  # [P, Hkv, n_rep]
        pr_p = torch.softmax(sc_p, dim=-1)
        o_pf = torch.matmul(pr_p, v_p.float())

    if split_has_valid is not None:
        lse_p = torch.where(split_has_valid, lse_p, torch.full_like(lse_p, -1e9))
    m_p = lse_p.amax(dim=0, keepdim=True)
    w_p = torch.exp(lse_p - m_p)
    if split_has_valid is not None:
        w_p = torch.where(split_has_valid, w_p, torch.zeros_like(w_p))
    out = (w_p.unsqueeze(-1) * o_pf).sum(dim=0) / w_p.sum(dim=0).clamp_min(1e-12).unsqueeze(-1)
    return out.view(1, hq, 1, d).to(q.dtype)


def zero_sync_hierarchical_single_token_decode(
    *,
    q: torch.Tensor,                                   # [1, Hq, 1, D]
    l_idx: int,
    tk: int,
    k_budget: int,
    candidate_multiplier: float,
    rerank_mode: Literal["none", "R1_compressed_kv_qk"],
    scaling: float,
    active_static: UniversalStaticCache,
    inc_cache: UniversalIncrementalBlockIndexerCache,
    q_idx: torch.Tensor,                               # [1, 1, d_idx]
    workspace: StaticHierarchicalWorkspace,
    k_norm_weight: torch.Tensor | None = None,
    cos_h: torch.Tensor | None = None,
    sin_h: torch.Tensor | None = None,
    sink_tokens: int = 4,
    recent_tokens: int = 16,
    use_triton: bool = True,
    sparse_splitkv_splits: int = 0,
    shared_leader_in: dict[str, torch.Tensor] | None = None,
    shared_leader_out: dict[str, torch.Tensor] | None = None,
    sharing_mode: str = "none",
    execution_architecture: str = "B0_hierarchical_r1",
    profiler: OperationLatencyProfiler | None = None,
    ledger: KernelInvocationLedger | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """K1..K5 Zero-Sync Lexicographically-Exact Single-Pass Hierarchical Decode (ZERO host sync, ZERO double dequant!)."""
    _b, hq, _tq, d = q.shape
    spec = active_static.specs[int(l_idx)]
    hkv = int(spec.num_kv_heads)
    n_rep = hq // hkv
    r = inc_cache.block_size
    n_blk = (tk + r - 1) // r
    k_eff = min(int(k_budget), tk)

    # Full-retention path (k_budget >= tk)
    if k_eff >= tk:
        all_pos = torch.arange(tk, device=q.device, dtype=torch.long)
        if spec.kind == "shared_projection_kv":
            assert k_norm_weight is not None and cos_h is not None and sin_h is not None
            p_all = active_static.gather_shared_p(l_idx, all_pos).float()
            rms = torch.rsqrt(p_all.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            v_sel = (p_all * rms).to(q.dtype)
            k_sel = apply_proportional_rope(
                p_all * rms * k_norm_weight.float().view(1, 1, 1, d),
                cos_h[:tk].view(1, 1, tk, d // 2),
                sin_h[:tk].view(1, 1, tk, d // 2),
            ).to(q.dtype)
            if ledger is not None:
                ledger.pytorch_kv_reconstruct_fallback_calls += 1
        else:
            k_sel, v_sel = active_static.gather_kv(l_idx, all_pos)
            k_sel, v_sel = k_sel.to(q.dtype), v_sel.to(q.dtype)
            if ledger is not None:
                ledger.pytorch_dual_kv_gather_calls += 1
        out = F.scaled_dot_product_attention(q, k_sel, v_sel, scale=float(scaling), enable_gqa=(n_rep > 1))
        if ledger is not None:
            ledger.pytorch_sdpa_sparse_attn_calls += 1
        return out, all_pos

    prof = profiler or OperationLatencyProfiler(enabled=False)
    sink_n = min(int(sink_tokens), tk)
    rec_start = max(0, tk - int(recent_tokens))

    if shared_leader_in is not None and sharing_mode == "shared_final_tokens":
        sel_pos = shared_leader_in["sel_pos"]
        k_sel, v_sel, _ = _reconstruct_candidates_and_r1(
            q=q, l_idx=l_idx, cand_pos=sel_pos, active_static=active_static, workspace=workspace,
            k_norm_weight=k_norm_weight, cos_h=cos_h, sin_h=sin_h, scaling=scaling,
            rerank_mode="none", use_triton=use_triton, ledger=ledger,
        )
        if int(sparse_splitkv_splits) > 1:
            out = native_sparse_splitkv_attention(q, k_sel, v_sel, scaling=float(scaling), p_splits=int(sparse_splitkv_splits))
        elif q.is_cuda and d > 256 and n_rep > 1:
            out = F.scaled_dot_product_attention(q.view(1, hkv, n_rep, d), k_sel, v_sel, scale=float(scaling)).view(1, hq, 1, d)
        else:
            out = F.scaled_dot_product_attention(q, k_sel, v_sel, scale=float(scaling), enable_gqa=(n_rep > 1))
        if ledger is not None:
            ledger.pytorch_sdpa_sparse_attn_calls += 1
        return out, sel_pos

    if shared_leader_in is not None and sharing_mode == "shared_candidates_local_r1":
        cand_pos = shared_leader_in["cand_pos"]
        valid_slot = shared_leader_in["valid_slot"]
        cand_blk_sc = shared_leader_in["cand_blk_sc"]
        c_fixed = int(cand_pos.numel())
    else:
        with prof.stage("block_scoring"):
            blk_sc = score_int8_block_indexer_fast(inc_cache, l_idx, q_idx, use_triton=use_triton, ledger=ledger)
            blk_sc = blk_sc.clone()
            blk_sc[n_blk - 1] = 1e9  # Protect self-block causally (exact K0 parity)

        with prof.stage("candidate_topk_and_pos"):
            c_mult = 1.0 if rerank_mode == "none" else max(1.0, float(candidate_multiplier))
            c_target = min(tk, max(k_eff, int(round(c_mult * k_eff))))
            c_blocks = min(n_blk, max(1, (c_target + r - 1) // r))
            # Request AC §6.4 deterministic Stage-1 tie-breaking (eliminates CUDA non-deterministic topk on tied INT8 block scores!)
            blk_ids_all = torch.arange(n_blk, device=q.device, dtype=torch.long)
            blk_valid_all = torch.ones((n_blk,), device=q.device, dtype=torch.bool)
            blk_self_all = blk_ids_all == (n_blk - 1)
            top_cb = lexicographic_topk_indices(blk_sc, blk_ids_all, blk_valid_all, blk_self_all, k=c_blocks)  # [c_blocks]
            top_cb_sc = blk_sc[top_cb]  # [c_blocks]
            coarse_raw = (top_cb.unsqueeze(-1) * r + workspace.offsets_r[:r].unsqueeze(0)).reshape(-1)
            coarse_blk_sc = top_cb_sc.unsqueeze(-1).expand(c_blocks, r).reshape(-1)

            coarse_valid = (coarse_raw < tk) & (coarse_raw >= sink_n) & (coarse_raw < rec_start)
            sink_pos = workspace.sink_offsets[:sink_n] if sink_n <= workspace.sink_offsets.numel() else torch.arange(sink_n, device=q.device, dtype=torch.long)
            sink_valid = torch.ones((sink_n,), device=q.device, dtype=torch.bool)
            rec_n = tk - rec_start
            rec_pos = rec_start + (workspace.recent_offsets[:rec_n] if rec_n <= workspace.recent_offsets.numel() else torch.arange(rec_n, device=q.device, dtype=torch.long))
            rec_valid = rec_pos >= sink_n

            raw_pos = torch.cat([coarse_raw, sink_pos, rec_pos], dim=0)
            valid_slot = torch.cat([coarse_valid, sink_valid, rec_valid], dim=0)
            cand_pos = raw_pos.clamp(min=0, max=tk - 1)
            cand_blk_sc = torch.cat([coarse_blk_sc, torch.zeros((sink_n + rec_n,), device=q.device, dtype=torch.float32)], dim=0)
            c_fixed = int(cand_pos.numel())

    if execution_architecture in ("B1_direct_candidate_attn", "B2_direct_block_sparse", "B3_fused_selected_block_triton"):
        if shared_leader_out is not None:
            shared_leader_out["cand_pos"] = cand_pos
            shared_leader_out["valid_slot"] = valid_slot
            shared_leader_out["cand_blk_sc"] = cand_blk_sc
            shared_leader_out["sel_pos"] = cand_pos
        if execution_architecture == "B3_fused_selected_block_triton" and spec.kind == "shared_projection_kv":
            from hhsa.kernels.fused_direct_block_attention import fused_kivi_int8_selected_splitkv_attention
            scache_obj = active_static.get_shared_proj_cache(l_idx)
            assert k_norm_weight is not None and cos_h is not None and sin_h is not None
            out, used_trit = fused_kivi_int8_selected_splitkv_attention(
                q=q, scache_obj=scache_obj, cand_pos=cand_pos, valid_slot=valid_slot,
                k_norm_weight=k_norm_weight, cos_h=cos_h, sin_h=sin_h, scaling=float(scaling),
                p_splits=max(16, int(sparse_splitkv_splits) or 32),
                o_part_buf=workspace.b3_o_part, lse_part_buf=workspace.b3_lse_part, use_triton=use_triton,
            )
            if ledger is not None:
                if used_trit:
                    ledger.triton_b3_fused_selected_block_attn_calls += 1
                else:
                    ledger.pytorch_sdpa_sparse_attn_calls += 1
            return out, cand_pos
        # B1/B2 direct candidate attention: ZERO R1, ZERO final_topk, ZERO secondary KV gather!
        k_buf, v_buf, _ = _reconstruct_candidates_and_r1(
            q=q, l_idx=l_idx, cand_pos=cand_pos, active_static=active_static, workspace=workspace,
            k_norm_weight=k_norm_weight, cos_h=cos_h, sin_h=sin_h, scaling=scaling,
            rerank_mode="none", use_triton=use_triton, ledger=ledger,
        )
        sv = valid_slot.view(1, 1, 1, -1)
        if int(sparse_splitkv_splits) > 1:
            out = native_sparse_splitkv_attention(q, k_buf, v_buf, scaling=float(scaling), p_splits=int(sparse_splitkv_splits), sel_valid=sv)
        elif q.is_cuda and d > 256 and n_rep > 1:
            out = F.scaled_dot_product_attention(q.view(1, hkv, n_rep, d), k_buf, v_buf, attn_mask=sv, scale=float(scaling)).view(1, hq, 1, d)
        else:
            out = F.scaled_dot_product_attention(q, k_buf, v_buf, attn_mask=sv, scale=float(scaling), enable_gqa=(n_rep > 1))
        if ledger is not None:
            ledger.pytorch_sdpa_sparse_attn_calls += 1
        return out, cand_pos

    with prof.stage("kv_gather_dequant_norm_rope_r1"):
        k_buf, v_buf, r1_buf = _reconstruct_candidates_and_r1(
            q=q, l_idx=l_idx, cand_pos=cand_pos, active_static=active_static, workspace=workspace,
            k_norm_weight=k_norm_weight, cos_h=cos_h, sin_h=sin_h, scaling=scaling,
            rerank_mode=rerank_mode, use_triton=use_triton, ledger=ledger,
        )

    with prof.stage("final_topk"):
        prot_slot = ((cand_pos < sink_n) | (cand_pos >= rec_start)) & valid_slot
        # P0-2A: Use EXACT 3-level int64 lexicographic ordering for BOTH H3 (R1 scores) AND Flat (coarse block scores)!
        sel_scores = cand_blk_sc if rerank_mode == "none" else r1_buf
        sel_local = lexicographic_topk_indices(sel_scores, cand_pos, valid_slot, prot_slot, k=min(k_eff, c_fixed))
        if ledger is not None:
            ledger.pytorch_lexicographic_topk_calls += 1
        sel_pos = cand_pos[sel_local]

    with prof.stage("sparse_attention"):
        k_sel = k_buf[:, :, sel_local, :]
        v_sel = v_buf[:, :, sel_local, :]
        if int(sparse_splitkv_splits) > 1:
            out = native_sparse_splitkv_attention(
                q, k_sel, v_sel, scaling=float(scaling), p_splits=int(sparse_splitkv_splits),
            )
        elif q.is_cuda and d > 256 and n_rep > 1:
            # Zero-copy pack_gqa avoids PyTorch CUDA `enable_gqa=True` D>256 MATH fallback!
            out = F.scaled_dot_product_attention(
                q.view(1, hkv, n_rep, d), k_sel, v_sel, scale=float(scaling),
            ).view(1, hq, 1, d)
        else:
            out = F.scaled_dot_product_attention(q, k_sel, v_sel, scale=float(scaling), enable_gqa=(n_rep > 1))
        if ledger is not None:
            ledger.pytorch_sdpa_sparse_attn_calls += 1
    if shared_leader_out is not None:
        shared_leader_out["cand_pos"] = cand_pos
        shared_leader_out["valid_slot"] = valid_slot
        shared_leader_out["cand_blk_sc"] = cand_blk_sc
        shared_leader_out["sel_pos"] = sel_pos
    return out, sel_pos


def zero_sync_graph_safe_hierarchical_decode(
    *,
    q: torch.Tensor,                                   # [1, Hq, 1, D]
    l_idx: int,
    device_pos: torch.Tensor,                          # [1] int64 LIVE GPU position of incoming query (= tk - 1)!
    bucket_max_blocks: int,                            # FIXED static bucket capacity B_cap (NOT frozen active n_blk!)
    k_budget: int,
    candidate_multiplier: float,
    rerank_mode: Literal["none", "R1_compressed_kv_qk"],
    scaling: float,
    active_static: UniversalStaticCache,
    inc_cache: UniversalIncrementalBlockIndexerCache,
    q_idx: torch.Tensor,                               # [1, 1, d_idx]
    workspace: StaticHierarchicalWorkspace,
    k_norm_weight: torch.Tensor | None = None,
    cos_h: torch.Tensor | None = None,
    sin_h: torch.Tensor | None = None,
    sink_tokens: int = 4,
    recent_tokens: int = 16,
    use_triton: bool = True,
    sparse_splitkv_splits: int = 0,
    shared_leader_in: dict[str, torch.Tensor] | None = None,
    shared_leader_out: dict[str, torch.Tensor] | None = None,
    sharing_mode: str = "none",
    execution_architecture: str = "B0_hierarchical_r1",
    routing_engine: str = "R0_ref",
    fused_routing_ws: Any | None = None,
    mtsa_skip_routing: bool = False,
    follower_private_ratio: float = 0.0,
    diag_forced_include_blocks: tuple[int, ...] = (),
    diag_forced_exclude_blocks: tuple[int, ...] = (),
    diag_forced_layers: tuple[int, ...] = (),
    ledger: KernelInvocationLedger | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase D1 + Request AD Track B True Whole-Model CUDA-Graph-Safe Single-Token Decode.

    ZERO frozen Python `tk`, ZERO frozen active block count, ZERO frozen ring offsets, ZERO host `.item()`.
    Supports CSA2 cross-layer sharing inside the captured CUDA Graph:
      - Leader writes `(cand_pos, valid_slot, cand_blk_sc, sel_pos, sel_valid)` into `shared_leader_out`.
      - Follower with `sharing_mode="shared_candidates_local_r1"` (`L3`) skips Stage-1 Indexer/Top-C completely.
      - Follower with `sharing_mode="shared_final_tokens"` (`L1`) skips Stage-1 AND R1/final Top-K completely!
    """
    _b, hq, _tq, d = q.shape
    spec = active_static.specs[int(l_idx)]
    hkv = int(spec.num_kv_heads)
    n_rep = hq // hkv
    r = inc_cache.block_size
    b_cap = min(int(bucket_max_blocks), inc_cache.max_blocks, int(workspace.block_scores_buf.numel()))

    tk_dev = device_pos + 1  # [1] int64 live sequence length!
    sink_n = int(sink_tokens)
    rec_n = int(recent_tokens)
    rec_start_dev = (tk_dev - rec_n).clamp_min(0)  # [1] int64
    k_eff = int(k_budget)

    # =========================================================================
    # REQUEST AI TRACK A — DIAGNOSTIC LOWER-BOUND CONTROLS (Attribution ONLY!)
    # =========================================================================
    if execution_architecture == "diag_A1_global_attn_bypass":
        assert workspace.diag_out_buf is not None
        return workspace.diag_out_buf, workspace.diag_top_cb_buf[:1] if workspace.diag_top_cb_buf is not None else device_pos

    if execution_architecture == "diag_A3_prereconstructed_kv_attn":
        c_t = max(k_eff, int(round(max(1.0, float(candidate_multiplier)) * k_eff)))
        k_pre = workspace.k_cand[:, :, :c_t, :]
        v_pre = workspace.v_cand[:, :, :c_t, :]
        if int(sparse_splitkv_splits) > 1:
            out_a3 = native_sparse_splitkv_attention(q, k_pre, v_pre, scaling=float(scaling), p_splits=int(sparse_splitkv_splits))
        elif q.is_cuda and d > 256 and n_rep > 1:
            out_a3 = F.scaled_dot_product_attention(q.view(1, hkv, n_rep, d), k_pre, v_pre, scale=float(scaling)).view(1, hq, 1, d)
        else:
            out_a3 = F.scaled_dot_product_attention(q, k_pre, v_pre, scale=float(scaling), enable_gqa=(n_rep > 1))
        if ledger is not None:
            ledger.pytorch_sdpa_sparse_attn_calls += 1
        return out_a3, workspace.diag_top_cb_buf[:c_t] if workspace.diag_top_cb_buf is not None else device_pos

    # =========================================================================
    # REQUEST AI/AK TRACKS B, E & F — GENUINE BLOCK-ID DIRECT EXECUTION (`B2b`, `B3b`, `diag_A2`)
    # Supports `shared_projection_kv` (Gemma 4), `quantized_dual_kv` (Qwen3-8B INT8), AND `standard_dual_kv` (BF16)!
    # ZERO `coarse_raw`, ZERO `cand_pos` expansion, ZERO `k/v_buf` writes, ZERO `R1`!
    # =========================================================================
    if execution_architecture in ("B2b_genuine_block_id_direct", "B3b_tensorcore_block_id_triton", "diag_A2_precomputed_selection") and spec.kind in ("shared_projection_kv", "quantized_dual_kv", "standard_dual_kv"):
        from hhsa.kernels.fused_direct_block_attention import (
            fused_b3b_tensorcore_block_id_splitkv_attention,
            genuine_block_id_gather_no_r1,
        )
        from hhsa.kernels.triton_gqa_dual_kv_decode import fused_b3b_dual_kv_block_id_splitkv_attention

        c_mult_b = max(1.0, float(candidate_multiplier))
        c_target_b = max(k_eff, int(round(c_mult_b * k_eff)))
        c_blocks_b = min(b_cap, max(1, (c_target_b + r - 1) // r))
        _apply_diag_here = (not diag_forced_layers) or (int(l_idx) in diag_forced_layers)

        if execution_architecture == "diag_A2_precomputed_selection":
            assert workspace.diag_top_cb_buf is not None
            top_cb = workspace.diag_top_cb_buf[:c_blocks_b]
        elif mtsa_skip_routing and shared_leader_out is not None and "_owned_top_cb" in shared_leader_out:
            # Request AM Track C/D MTSA: GENUINELY SKIPS R5/R5b routing! Guarantees self_blk visibility in ~1.5 us!
            from hhsa.kernels.fused_projection_append import update_reused_top_cb_with_self_block

            top_cb = shared_leader_out["_owned_top_cb"]
            update_reused_top_cb_with_self_block(top_cb, device_pos, block_size=r, use_triton=use_triton)
        elif shared_leader_in is not None and sharing_mode == "shared_candidates_local_r1":
            top_cb = shared_leader_in["top_cb"]
        elif shared_leader_in is not None and sharing_mode == "selective_compact_private_repair" and follower_private_ratio > 0.0:
            # Request AK Track B: Selective Cross-Layer Sharing (`C_total = C_shared + C_private`, exact deduplication!)
            n_priv = max(1, min(c_blocks_b - 1, int(round(float(follower_private_ratio) * c_blocks_b))))
            n_sh = c_blocks_b - n_priv
            b_sh = shared_leader_in["top_cb"][:n_sh]
            raw_blk_sc = score_int8_block_indexer_fast(
                inc_cache, l_idx, q_idx, use_triton=use_triton, num_blocks_override=b_cap,
                out_buf=workspace.block_scores_buf, ledger=ledger,
            )
            self_blk = torch.div(device_pos, r, rounding_mode="floor")
            blk_ids = workspace.block_ids_buf[:b_cap]
            is_future_blk = blk_ids > self_blk
            is_self_blk = blk_ids == self_blk
            blk_sc = torch.where(is_self_blk, torch.full_like(raw_blk_sc, 1e9), torch.where(is_future_blk, torch.full_like(raw_blk_sc, -3.4e38), raw_blk_sc))
            # Exact zero-sync deduplication: mask already-picked shared leader blocks out before private Top-K!
            blk_sc = blk_sc.clone()
            blk_sc.scatter_(0, b_sh.clamp(0, b_cap - 1), -3.4e38)
            b_priv = lexicographic_topk_indices(blk_sc, blk_ids, ~is_future_blk, torch.zeros_like(is_self_blk), k=n_priv)
            top_cb = torch.cat([b_sh, b_priv], dim=0)
        else:
            if routing_engine != "R0_ref" and not (_apply_diag_here and (diag_forced_include_blocks or diag_forced_exclude_blocks)):
                from hhsa.kernels.fused_exact_routing import run_competing_block_router

                top_cb_raw, _used_r = run_competing_block_router(
                    engine=routing_engine, inc_cache=inc_cache, l_idx=l_idx, q_idx=q_idx,
                    device_pos=device_pos, b_cap=b_cap, k_blocks=c_blocks_b, block_size=r,
                    workspace_scores=workspace.block_scores_buf, workspace_blk_ids=workspace.block_ids_buf,
                    fused_ws=fused_routing_ws, use_triton=use_triton, ledger=ledger,
                )
                # Copy into per-layer persistent slot if sharing so subsequent leaders never overwrite shared top_cb!
                if shared_leader_out is not None:
                    per_l = shared_leader_out.get("_owned_top_cb")
                    if per_l is None or per_l.shape != top_cb_raw.shape:
                        per_l = torch.empty_like(top_cb_raw)
                        shared_leader_out["_owned_top_cb"] = per_l
                    per_l.copy_(top_cb_raw)
                    top_cb = per_l
                else:
                    top_cb = top_cb_raw
            else:
                raw_blk_sc = score_int8_block_indexer_fast(
                    inc_cache, l_idx, q_idx, use_triton=use_triton, num_blocks_override=b_cap,
                    out_buf=workspace.block_scores_buf, ledger=ledger,
                )
                self_blk = torch.div(device_pos, r, rounding_mode="floor")
                blk_ids = workspace.block_ids_buf[:b_cap]
                is_future_blk = blk_ids > self_blk
                is_self_blk = blk_ids == self_blk
                blk_sc = torch.where(is_self_blk, torch.full_like(raw_blk_sc, 1e9), torch.where(is_future_blk, torch.full_like(raw_blk_sc, -3.4e38), raw_blk_sc))
                # Request AJ/AK Track D DIAGNOSTIC ONLY: equal-budget force-include/exclude (now layer-scoped!)
                if _apply_diag_here and (diag_forced_include_blocks or diag_forced_exclude_blocks):
                    blk_sc = blk_sc.clone()
                    for fb in diag_forced_include_blocks:
                        if 0 <= int(fb) < b_cap:
                            blk_sc[int(fb)] = 5e8
                    for eb in diag_forced_exclude_blocks:
                        if 0 <= int(eb) < b_cap:
                            blk_sc[int(eb)] = -3.4e38
                top_cb = lexicographic_topk_indices(blk_sc, blk_ids, ~is_future_blk, is_self_blk, k=c_blocks_b)
        if shared_leader_out is not None:
            shared_leader_out["top_cb"] = top_cb

        # Dual-KV GQA Block-ID Sparse Attention (`Qwen/Qwen3-8B`, `Qwen3.5-9B`, etc.): INT8 OR BF16!
        if spec.kind in ("quantized_dual_kv", "standard_dual_kv"):
            p_dual = max(8, int(sparse_splitkv_splits) or 16)
            if spec.kind == "quantized_dual_kv":
                qslot_obj = active_static.get_quantized_dual_slot(l_idx)
                out_dkv, used_dkv = fused_b3b_dual_kv_block_id_splitkv_attention(
                    q=q, top_cb=top_cb, device_pos=device_pos, scaling=float(scaling),
                    block_size=r, sink_tokens=sink_n, recent_tokens=rec_n, p_splits=p_dual,
                    qslot=qslot_obj, o_part_buf=workspace.b3_o_part, lse_part_buf=workspace.b3_lse_part,
                    use_triton=use_triton,
                )
            else:
                owner_d = active_static._resolve_owner(l_idx)
                st_d = active_static._storage[owner_d]
                out_dkv, used_dkv = fused_b3b_dual_kv_block_id_splitkv_attention(
                    q=q, top_cb=top_cb, device_pos=device_pos, scaling=float(scaling),
                    block_size=r, sink_tokens=sink_n, recent_tokens=rec_n, p_splits=p_dual,
                    k_buf=st_d["k"], v_buf=st_d["v"], o_part_buf=workspace.b3_o_part, lse_part_buf=workspace.b3_lse_part,
                    use_triton=use_triton,
                )
            if ledger is not None:
                if used_dkv:
                    ledger.triton_b3b_tensorcore_block_id_attn_calls += 1
                else:
                    ledger.pytorch_sdpa_sparse_attn_calls += 1
            return out_dkv, top_cb

        scache_obj = active_static.get_shared_proj_cache(l_idx)
        assert k_norm_weight is not None and cos_h is not None and sin_h is not None
        if execution_architecture == "B3b_tensorcore_block_id_triton":
            out_b3b, used_tc = fused_b3b_tensorcore_block_id_splitkv_attention(
                q=q, scache_obj=scache_obj, top_cb=top_cb, device_pos=device_pos,
                k_norm_weight=k_norm_weight, cos_h=cos_h, sin_h=sin_h, scaling=float(scaling),
                block_size=r, sink_tokens=sink_n, recent_tokens=rec_n,
                p_splits=max(16, int(sparse_splitkv_splits) or 32),
                o_part_buf=workspace.b3_o_part, lse_part_buf=workspace.b3_lse_part, use_triton=use_triton,
            )
            if ledger is not None:
                if used_tc:
                    ledger.triton_b3b_tensorcore_block_id_attn_calls += 1
                else:
                    ledger.pytorch_sdpa_sparse_attn_calls += 1
            return out_b3b, top_cb

        assert workspace.b2b_valid_buf is not None
        k_buf, v_buf, val_b2b, used_g = genuine_block_id_gather_no_r1(
            scache_obj=scache_obj, top_cb=top_cb, device_pos=device_pos,
            k_norm_weight=k_norm_weight, cos_h=cos_h, sin_h=sin_h,
            block_size=r, sink_tokens=sink_n, recent_tokens=rec_n,
            k_out_buf=workspace.k_cand, v_out_buf=workspace.v_cand, valid_out_buf=workspace.b2b_valid_buf,
            use_triton=use_triton,
        )
        if ledger is not None and used_g:
            ledger.triton_b2b_direct_block_id_gather_calls += 1
        sv_b2b = val_b2b.view(1, 1, 1, -1)
        if int(sparse_splitkv_splits) > 1:
            out_b2b = native_sparse_splitkv_attention(q, k_buf, v_buf, scaling=float(scaling), p_splits=int(sparse_splitkv_splits), sel_valid=sv_b2b)
        elif q.is_cuda and d > 256 and n_rep > 1:
            out_b2b = F.scaled_dot_product_attention(q.view(1, hkv, n_rep, d), k_buf, v_buf, attn_mask=sv_b2b, scale=float(scaling)).view(1, hq, 1, d)
        else:
            out_b2b = F.scaled_dot_product_attention(q, k_buf, v_buf, attn_mask=sv_b2b, scale=float(scaling), enable_gqa=(n_rep > 1))
        if ledger is not None:
            ledger.pytorch_sdpa_sparse_attn_calls += 1
        return out_b2b, top_cb

    # CSA2 L1 Follower fast path: reuse leader's final selected K token positions directly!
    if shared_leader_in is not None and sharing_mode == "shared_final_tokens":
        sel_pos = shared_leader_in["sel_pos"]
        sel_valid = shared_leader_in["sel_valid"]
        k_sel, v_sel, _ = _reconstruct_candidates_and_r1(
            q=q, l_idx=l_idx, cand_pos=sel_pos, active_static=active_static, workspace=workspace,
            k_norm_weight=k_norm_weight, cos_h=cos_h, sin_h=sin_h, scaling=scaling,
            rerank_mode="none", use_triton=use_triton, ledger=ledger,
        )
        if int(sparse_splitkv_splits) > 1:
            out = native_sparse_splitkv_attention(
                q, k_sel, v_sel, scaling=float(scaling), p_splits=int(sparse_splitkv_splits), sel_valid=sel_valid,
            )
        elif q.is_cuda and d > 256 and n_rep > 1:
            out = F.scaled_dot_product_attention(
                q.view(1, hkv, n_rep, d), k_sel, v_sel, attn_mask=sel_valid, scale=float(scaling),
            ).view(1, hq, 1, d)
        else:
            out = F.scaled_dot_product_attention(q, k_sel, v_sel, attn_mask=sel_valid, scale=float(scaling), enable_gqa=(n_rep > 1))
        if ledger is not None:
            ledger.pytorch_sdpa_sparse_attn_calls += 1
        return out, sel_pos

    if shared_leader_in is not None and sharing_mode == "shared_candidates_local_r1":
        # CSA2 L3 Follower: skip Indexer scoring & Stage-1 Top-C completely; read leader's static candidate pool!
        cand_pos = shared_leader_in["cand_pos"]
        valid_slot = shared_leader_in["valid_slot"]
        cand_blk_sc = shared_leader_in["cand_blk_sc"]
        c_fixed = int(cand_pos.numel())
    else:
        # 1. Score ALL b_cap static block slots on GPU (live Triton kernel!), then mask > self_blk to -FLT_MAX on GPU!
        raw_blk_sc = score_int8_block_indexer_fast(
            inc_cache, l_idx, q_idx, use_triton=use_triton, num_blocks_override=b_cap,
            out_buf=workspace.block_scores_buf, ledger=ledger,
        )  # [b_cap]
        self_blk = torch.div(device_pos, r, rounding_mode="floor")  # [1] int64
        blk_ids = workspace.block_ids_buf[:b_cap]
        is_future_blk = blk_ids > self_blk
        is_self_blk = blk_ids == self_blk
        blk_sc = torch.where(is_self_blk, torch.full_like(raw_blk_sc, 1e9), torch.where(is_future_blk, torch.full_like(raw_blk_sc, -3.4e38), raw_blk_sc))
        if diag_forced_include_blocks or diag_forced_exclude_blocks:
            blk_sc = blk_sc.clone()
            for fb in diag_forced_include_blocks:
                if 0 <= int(fb) < b_cap:
                    blk_sc[int(fb)] = 5e8
            for eb in diag_forced_exclude_blocks:
                if 0 <= int(eb) < b_cap:
                    blk_sc[int(eb)] = -3.4e38

        # 2. Fixed-shape candidate Top-K with EXACT deterministic lexicographic tie-breaking (Request AF Track F)!
        c_mult = 1.0 if rerank_mode == "none" else max(1.0, float(candidate_multiplier))
        c_target = max(k_eff, int(round(c_mult * k_eff)))
        c_blocks = min(b_cap, max(1, (c_target + r - 1) // r))
        top_cb = lexicographic_topk_indices(blk_sc, blk_ids, ~is_future_blk, is_self_blk, k=c_blocks)
        top_cb_sc = blk_sc[top_cb]
        coarse_raw = (top_cb.unsqueeze(-1) * r + workspace.offsets_r[:r].unsqueeze(0)).reshape(-1)
        coarse_blk_sc = top_cb_sc.unsqueeze(-1).expand(c_blocks, r).reshape(-1)

        coarse_valid = (coarse_raw < tk_dev) & (coarse_raw >= sink_n) & (coarse_raw < rec_start_dev)
        sink_pos = workspace.sink_offsets[:sink_n]
        sink_valid = sink_pos < tk_dev
        rec_pos = rec_start_dev + workspace.recent_offsets[:rec_n]
        rec_valid = (rec_pos >= sink_n) & (rec_pos < tk_dev)

        raw_pos = torch.cat([coarse_raw, sink_pos, rec_pos], dim=0)
        valid_slot = torch.cat([coarse_valid, sink_valid, rec_valid], dim=0)
        cand_pos = torch.minimum(raw_pos.clamp_min(0), device_pos)  # clamp to live device_pos (zero out-of-bounds read!)
        cand_blk_sc = torch.cat([coarse_blk_sc, torch.zeros((sink_n + rec_n,), device=q.device, dtype=torch.float32)], dim=0)
        c_fixed = int(cand_pos.numel())

    # Request AH/AI Track B: B1 (unused-R1 ref) vs B1b (TRUE no-R1!) / B2 / B3 (CUDA-Graph-safe!)
    if execution_architecture in ("B1_direct_candidate_attn", "B1b_true_no_r1_direct_candidate", "B2_direct_block_sparse", "B3_fused_selected_block_triton"):
        sv = valid_slot.view(1, 1, 1, -1)
        if shared_leader_out is not None:
            shared_leader_out["cand_pos"] = cand_pos
            shared_leader_out["valid_slot"] = valid_slot
            shared_leader_out["cand_blk_sc"] = cand_blk_sc
            shared_leader_out["sel_pos"] = cand_pos
            shared_leader_out["sel_valid"] = sv
        if execution_architecture == "B3_fused_selected_block_triton" and spec.kind == "shared_projection_kv":
            from hhsa.kernels.fused_direct_block_attention import fused_kivi_int8_selected_splitkv_attention
            scache_obj = active_static.get_shared_proj_cache(l_idx)
            assert k_norm_weight is not None and cos_h is not None and sin_h is not None
            out, used_trit = fused_kivi_int8_selected_splitkv_attention(
                q=q, scache_obj=scache_obj, cand_pos=cand_pos, valid_slot=valid_slot,
                k_norm_weight=k_norm_weight, cos_h=cos_h, sin_h=sin_h, scaling=float(scaling),
                p_splits=max(16, int(sparse_splitkv_splits) or 32),
                o_part_buf=workspace.b3_o_part, lse_part_buf=workspace.b3_lse_part, use_triton=use_triton,
            )
            if ledger is not None:
                if used_trit:
                    ledger.triton_b3_fused_selected_block_attn_calls += 1
                else:
                    ledger.pytorch_sdpa_sparse_attn_calls += 1
            return out, cand_pos
        # P0-2.1: Preserve original B1 as immutable ref (`compute_r1=True`); B1b truly eliminates R1 (`compute_r1=False`)!
        do_r1_flag = (execution_architecture != "B1b_true_no_r1_direct_candidate")
        k_buf, v_buf, _ = _reconstruct_candidates_and_r1(
            q=q, l_idx=l_idx, cand_pos=cand_pos, active_static=active_static, workspace=workspace,
            k_norm_weight=k_norm_weight, cos_h=cos_h, sin_h=sin_h, scaling=scaling,
            rerank_mode="none", use_triton=use_triton, ledger=ledger, compute_r1=do_r1_flag,
        )
        if int(sparse_splitkv_splits) > 1:
            out = native_sparse_splitkv_attention(q, k_buf, v_buf, scaling=float(scaling), p_splits=int(sparse_splitkv_splits), sel_valid=sv)
        elif q.is_cuda and d > 256 and n_rep > 1:
            out = F.scaled_dot_product_attention(q.view(1, hkv, n_rep, d), k_buf, v_buf, attn_mask=sv, scale=float(scaling)).view(1, hq, 1, d)
        else:
            out = F.scaled_dot_product_attention(q, k_buf, v_buf, attn_mask=sv, scale=float(scaling), enable_gqa=(n_rep > 1))
        if ledger is not None:
            ledger.pytorch_sdpa_sparse_attn_calls += 1
        return out, cand_pos

    # 3. Single-pass candidate KV reconstruction & R1 scoring (reads live quant_len_buf on GPU!)
    k_buf, v_buf, r1_buf = _reconstruct_candidates_and_r1(
        q=q, l_idx=l_idx, cand_pos=cand_pos, active_static=active_static, workspace=workspace,
        k_norm_weight=k_norm_weight, cos_h=cos_h, sin_h=sin_h, scaling=scaling,
        rerank_mode=rerank_mode, use_triton=use_triton, ledger=ledger,
    )

    # 4. Exact 3-level int64 lexicographic Top-K (fixed output shape [k_eff], zero host sync!)
    prot_slot = ((cand_pos < sink_n) | (cand_pos >= rec_start_dev)) & valid_slot
    sel_scores = cand_blk_sc if rerank_mode == "none" else r1_buf
    sel_local = lexicographic_topk_indices(sel_scores, cand_pos, valid_slot, prot_slot, k=min(k_eff, c_fixed))
    if ledger is not None:
        ledger.pytorch_lexicographic_topk_calls += 1
    sel_pos = cand_pos[sel_local]

    # 5. Sparse Attention over selected K_eff slots (masking any invalid slots if tk < k_eff)
    k_sel = k_buf[:, :, sel_local, :]
    v_sel = v_buf[:, :, sel_local, :]
    if ledger is not None:
        ledger.secondary_kv_gather_calls += 1
    sel_valid = valid_slot[sel_local].view(1, 1, 1, -1)

    if shared_leader_out is not None:
        shared_leader_out["cand_pos"] = cand_pos
        shared_leader_out["valid_slot"] = valid_slot
        shared_leader_out["cand_blk_sc"] = cand_blk_sc
        shared_leader_out["sel_pos"] = sel_pos
        shared_leader_out["sel_valid"] = sel_valid
    if int(sparse_splitkv_splits) > 1:
        out = native_sparse_splitkv_attention(
            q, k_sel, v_sel, scaling=float(scaling), p_splits=int(sparse_splitkv_splits), sel_valid=sel_valid,
        )
    elif q.is_cuda and d > 256 and n_rep > 1:
        # Zero-copy pack_gqa + additive mask avoids D>256 enable_gqa MATH fallback!
        out = F.scaled_dot_product_attention(
            q.view(1, hkv, n_rep, d), k_sel, v_sel, attn_mask=sel_valid, scale=float(scaling),
        ).view(1, hq, 1, d)
    else:
        out = F.scaled_dot_product_attention(q, k_sel, v_sel, attn_mask=sel_valid, scale=float(scaling), enable_gqa=(n_rep > 1))
    if ledger is not None:
        ledger.pytorch_sdpa_sparse_attn_calls += 1
    return out, sel_pos


class StaticCUDAGraphDecodeWrapper:
    """Phase C2/D1 Static-Buffer CUDA Graph Capture & Replay Wrapper (fail-explicit, zero silent fallback!)."""

    def __init__(self, fn: Any, sample_inputs: tuple[torch.Tensor, ...]) -> None:
        self.fn = fn
        self.static_inputs: tuple[torch.Tensor, ...] = tuple(t.detach().clone() for t in sample_inputs)
        self.static_output: torch.Tensor | None = None
        self.graph: Any = None
        self.cuda_graph_captured: bool = False
        self.capture_error: str | None = None
        self._is_cuda = bool(len(self.static_inputs) > 0 and self.static_inputs[0].is_cuda)

    def capture(self, *, warmup_iters: int = 3, raise_on_failure: bool = True) -> bool:
        if not self._is_cuda:
            with torch.inference_mode():
                out = self.fn(*self.static_inputs)
            self.static_output = out.detach().clone()
            self.cuda_graph_captured = False
            self.capture_error = "CPU_DEVICE_NO_CUDA_GRAPH"
            return False
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.inference_mode():
                for _ in range(max(1, int(warmup_iters))):
                    _ = self.fn(*self.static_inputs)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.inference_mode():
                self.static_output = self.fn(*self.static_inputs)
            self.graph = g
            self.cuda_graph_captured = True
            self.capture_error = None
            return True
        except Exception as exc:
            self.cuda_graph_captured = False
            self.capture_error = f"{type(exc).__name__}: {exc}"
            if raise_on_failure:
                raise
            return False

    def replay(self, *inputs: torch.Tensor) -> torch.Tensor:
        if len(inputs) != len(self.static_inputs):
            raise ValueError(f"Expected {len(self.static_inputs)} inputs, got {len(inputs)}")
        for dst, src in zip(self.static_inputs, inputs):
            if tuple(dst.shape) != tuple(src.shape):
                raise ValueError(f"StaticCUDAGraphDecodeWrapper shape mismatch: expected {tuple(dst.shape)}, got {tuple(src.shape)}")
            dst.copy_(src)
        if self.cuda_graph_captured and self.graph is not None:
            self.graph.replay()
            assert self.static_output is not None
            return self.static_output
        if self._is_cuda:
            raise RuntimeError(f"FAIL-CLOSED K6: CUDA Graph not captured (capture_error={self.capture_error!r}); silent eager fallback forbidden!")
        with torch.inference_mode():
            out = self.fn(*self.static_inputs)
        assert self.static_output is not None
        self.static_output.copy_(out)
        return self.static_output
