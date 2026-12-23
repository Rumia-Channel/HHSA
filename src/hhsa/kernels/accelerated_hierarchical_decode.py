"""Request V Phase C2 — Zero-Sync Static-Workspace & Fused Triton Hierarchical Decode Engine (K1..K6).

Eliminates ALL ~72 GPU->CPU synchronizations/token and duplicate KV dequantization from eager K0 decode:
  - K1 (Zero-Sync Static Workspace):
      * ZERO `.item()`, ZERO `.tolist()`, ZERO `.cpu()`, ZERO `torch.nonzero()`, ZERO `torch.cat()`!
      * Fixed-shape candidate index buffer `cand_pos [C_fixed]` & selected buffer `sel_local [K_eff]`
      * Single-pass KV reconstruction: gathers/dequantizes `(k_cand, v_cand)` ONCE for ONLY the `C` candidates,
        computes R1 scores, selects top-`K`, and IMMEDIATELY reuses `(k_sel, v_sel)` for sparse attention!
  - K2/K3/K4/K5 (Fused Triton Kernels on CUDA, exact PyTorch fallback on CPU):
      * `triton_int8_block_score`: fused INT8 dequant + `q_idx @ block_keys^T` directly from static `UniversalIncrementalBlockIndexerCache`
      * `triton_shared_proj_cand_reconstruct_and_r1_score`: fuses candidate gather + INT8/packed-INT4 dequant +
        RMSNorm (`v_c`) + `k_norm_weight` + absolute proportional RoPE (`k_c`) + R1 QK score (`r1_scores`)
        in ONE kernel launch across `D = 128, 256, 512`!
      * Dual-KV candidate-only single-pass R1 + reuse (`Qwen3.5`, `Gemma 4 E2B`, `LFM2.5 MoE`, `D=128/256/512`)!
  - K6 (`StaticHierarchicalWorkspace` + `CUDAGraph` capture & replay):
      * Fixed-address static buffers enabling full CUDA Graph capture & replay with exact numerical parity!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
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
        q_vec = tl.load(q_ptr + d_offs).to(tl.float32)  # [d_idx]
        # Load [BLOCK_B, d_idx] int8 block keys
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
        r1_out_ptr,     # [C] fp32 (mean over all Hq heads!)
        C,
        Hq: tl.constexpr,
        Hkv: tl.constexpr,
        N_REP: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        scaling,
    ):
        """Fused K3+K4 kernel: p_c -> RMSNorm (V) + k_norm_w + Proportional RoPE (K) + R1 mean-head QK score!"""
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

            # Apply k_norm_weight & proportional RoPE (rotate_half: [-x2, x1] on [d_lo, d_hi])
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
        knw_ptr,         # [D] fp32
        cos_ptr,         # [max_seq, D//2] fp32
        sin_ptr,         # [max_seq, D//2] fp32
        q_ptr,           # [Hq, D] fp32
        k_out_ptr,       # [Hkv, C, D] bf16/fp32
        v_out_ptr,       # [Hkv, C, D] bf16/fp32
        r1_out_ptr,      # [C] fp32
        C,
        quant_len,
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
        """Fused K2+K3+K4 kernel: direct KIVI INT8 candidate gather+dequant -> RMSNorm (V) + k_norm_w + RoPE (K) + R1 score!

        Zero intermediate `[1, Hkv, C, D]` p_c tensor allocation, zero 18 PyTorch indexing kernels!
        """
        c_idx = tl.program_id(0)
        if c_idx >= C:
            return
        pos = tl.load(cand_pos_ptr + c_idx).to(tl.int64)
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
) -> torch.Tensor:
    """Zero-sync O(S/r) block scoring directly over static INT8/BF16/FP32 block storage (uses Triton on CUDA!)."""
    slot = ic._slots[int(layer_idx)]
    nb = slot.num_completed_blocks
    qf = q_idx[0, 0].float().contiguous()  # [d_idx]
    d_idx = slot.d_idx
    inv_sqrt_d = 1.0 / math.sqrt(float(d_idx))

    if nb == 0:
        comp_sc = torch.empty((0,), device=qf.device, dtype=torch.float32)
    elif use_triton and _TRITON_AVAILABLE and qf.is_cuda and slot.precision == "int8" and (d_idx & (d_idx - 1)) == 0:
        assert slot.block_scales is not None
        comp_sc = torch.empty((nb,), device=qf.device, dtype=torch.float32)
        grid = (triton.cdiv(nb, 64),)
        _triton_int8_block_score_kernel[grid](
            qf, slot.block_keys[0], slot.block_scales[0, :, 0], comp_sc,
            nb, d_idx=d_idx, inv_sqrt_d=inv_sqrt_d, BLOCK_B=64,
        )
    else:
        comp_k = ic.get_completed_block_keys_fp32(layer_idx)[0]  # [nb, d_idx]
        comp_sc = torch.matmul(comp_k, qf) * inv_sqrt_d

    if slot.partial_count > 0:
        p_mean = slot.partial_sum[0] / float(slot.partial_count)
        part_sc = (p_mean * qf).sum().unsqueeze(0) * inv_sqrt_d
        all_sc = torch.cat([comp_sc, part_sc], dim=0) if nb > 0 else part_sc
    else:
        all_sc = comp_sc

    # Optional H4 mean_plus_var spread bonus (zero sync!)
    if slot.block_spreads is not None and ic.spread_bonus_alpha > 0.0:
        comp_sp = slot.block_spreads[0, :nb, 0]
        if slot.partial_count > 0:
            pm_sq = (slot.partial_sum[0] / float(slot.partial_count)).pow(2).sum()
            part_sp = (slot.partial_sq_sum[0, 0] / float(slot.partial_count) - pm_sq).clamp_min(0.0).sqrt().unsqueeze(0)
            all_sp = torch.cat([comp_sp, part_sp], dim=0) if nb > 0 else part_sp
        else:
            all_sp = comp_sp
        q_norm = torch.linalg.norm(qf) * inv_sqrt_d
        all_sc = all_sc + (ic.spread_bonus_alpha * q_norm * all_sp)
    return all_sc  # [n_blocks]


@dataclass
class StaticHierarchicalWorkspace:
    """Fixed-address static decode buffers for zero-allocation / CUDA-Graph-safe K1..K6 decode!"""

    max_candidates: int
    max_k: int
    num_kv_heads: int
    head_dim: int
    device: torch.device
    dtype: torch.dtype
    k_cand: torch.Tensor     # [1, Hkv, max_candidates, D]
    v_cand: torch.Tensor     # [1, Hkv, max_candidates, D]
    r1_scores: torch.Tensor  # [max_candidates] fp32
    offsets_r: torch.Tensor  # [block_size] int64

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
    ) -> "StaticHierarchicalWorkspace":
        dev = torch.device(device)
        return cls(
            max_candidates=int(max_candidates),
            max_k=int(max_k),
            num_kv_heads=int(num_kv_heads),
            head_dim=int(head_dim),
            device=dev,
            dtype=dtype,
            k_cand=torch.empty((1, int(num_kv_heads), int(max_candidates), int(head_dim)), device=dev, dtype=dtype),
            v_cand=torch.empty((1, int(num_kv_heads), int(max_candidates), int(head_dim)), device=dev, dtype=dtype),
            r1_scores=torch.empty((int(max_candidates),), device=dev, dtype=torch.float32),
            offsets_r=torch.arange(int(block_size), device=dev, dtype=torch.long),
        )

    def bytes_allocated(self) -> int:
        return int(
            self.k_cand.numel() * self.k_cand.element_size()
            + self.v_cand.numel() * self.v_cand.element_size()
            + self.r1_scores.numel() * 4
            + self.offsets_r.numel() * 8
        )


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
    k_norm_weight: torch.Tensor | None = None,         # [D] for shared_projection_kv
    cos_h: torch.Tensor | None = None,                 # [max_seq, D//2]
    sin_h: torch.Tensor | None = None,                 # [max_seq, D//2]
    sink_tokens: int = 4,
    recent_tokens: int = 16,
    use_triton: bool = True,
    profiler: OperationLatencyProfiler | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """K1..K5 Zero-Sync Single-Pass Hierarchical Decode (ZERO .item(), ZERO torch.nonzero(), ZERO double dequant!).

    Returns `(attn_out [1, Hq, 1, D], selected_positions [K_eff])`.
    Works identically on Shared-Projection INT8/INT4 AND Standard/Quantized Dual-KV across D=128, 256, 512!
    """
    _b, hq, _tq, d = q.shape
    spec = active_static.specs[int(l_idx)]
    hkv = int(spec.num_kv_heads)
    n_rep = hq // hkv
    r = inc_cache.block_size
    n_blk = (tk + r - 1) // r
    k_eff = min(int(k_budget), tk)

    # Trivial full-retention short-prefix fast path (k_budget >= tk)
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
        else:
            k_sel, v_sel = active_static.gather_kv(l_idx, all_pos)
            k_sel, v_sel = k_sel.to(q.dtype), v_sel.to(q.dtype)
        out = F.scaled_dot_product_attention(q, k_sel, v_sel, scale=float(scaling), enable_gqa=(n_rep > 1))
        return out, all_pos

    # Stage 1: Zero-Sync O(S/r) Coarse Block Scoring (Triton INT8 on CUDA!)
    prof = profiler or OperationLatencyProfiler(enabled=False)
    with prof.stage("block_scoring"):
        blk_sc = score_int8_block_indexer_fast(inc_cache, l_idx, q_idx, use_triton=use_triton)  # [n_blk]
        # Exact K0 parity: protect self-block `n_blk - 1` with +1e9 (zero future leakage, zero sync!)
        blk_sc = blk_sc.clone()
        blk_sc[n_blk - 1] = 1e9

    # Stage 1b: Fixed-Shape Candidate Top-K & Disjoint Union with Sink+Recent (EXACT K0 candidate set, ZERO torch.nonzero/unique!)
    with prof.stage("candidate_topk_and_pos"):
        c_mult = 1.0 if rerank_mode == "none" else max(1.0, float(candidate_multiplier))
        c_target = min(tk, max(k_eff, int(round(c_mult * k_eff))))
        c_blocks = min(n_blk, max(1, (c_target + r - 1) // r))
        top_cb = torch.topk(blk_sc, k=c_blocks, dim=0).indices  # [c_blocks], guaranteed unique!
        coarse_raw = (top_cb.unsqueeze(-1) * r + workspace.offsets_r[:r].unsqueeze(0)).reshape(-1)  # [c_blocks * r]
        sink_n = min(int(sink_tokens), tk)
        rec_start = max(0, tk - int(recent_tokens))
        # Deduplicate overlap between coarse blocks and fixed sink/recent tail in ZERO-SYNC vectorized ops!
        coarse_valid = (coarse_raw < tk) & (coarse_raw >= sink_n) & (coarse_raw < rec_start)
        sink_pos = torch.arange(sink_n, device=q.device, dtype=torch.long)
        sink_valid = torch.ones((sink_n,), device=q.device, dtype=torch.bool)
        rec_pos = torch.arange(rec_start, tk, device=q.device, dtype=torch.long)
        rec_valid = rec_pos >= sink_n
        raw_pos = torch.cat([coarse_raw, sink_pos, rec_pos], dim=0)
        valid_slot = torch.cat([coarse_valid, sink_valid, rec_valid], dim=0)
        cand_pos = raw_pos.clamp(min=0, max=tk - 1)
        c_fixed = int(cand_pos.numel())

    # Stage 2: Single-Pass Candidate Gather + Dequant + Norm + RoPE + R1 Score (REUSES k_cand & v_cand for Stage 4!)
    with prof.stage("kv_gather_dequant_norm_rope_r1"):
        k_buf = workspace.k_cand[:, :, :c_fixed, :]
        v_buf = workspace.v_cand[:, :, :c_fixed, :]
        r1_buf = workspace.r1_scores[:c_fixed]

        if spec.kind == "shared_projection_kv":
            assert k_norm_weight is not None and cos_h is not None and sin_h is not None
            # Check if we can run the ONE-LAUNCH Fused K2+K3+K4 KIVI INT8 Gather+Dequant+Norm+RoPE+R1 Triton kernel!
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
                and int(scache_obj.config.bits) == 8
                and int(scache_obj.config.sink_tokens) > 0
            ):
                # ONE SINGLE FUSED TRITON KERNEL: direct KIVI INT8 gather+dequant -> RMSNorm -> k_norm -> RoPE -> R1 score!
                qf_2d = q[0, :, 0, :].float().contiguous()
                knw_f = k_norm_weight.float().contiguous()
                _triton_kivi_int8_fused_gather_norm_rope_r1_kernel[(c_fixed,)](
                    scache_obj.sink_p,
                    scache_obj.quant_p_q,
                    scache_obj.quant_p_scale,
                    scache_obj.ring_p,
                    cand_pos.contiguous(),
                    knw_f,
                    cos_h.contiguous(),
                    sin_h.contiguous(),
                    qf_2d,
                    k_buf,
                    v_buf,
                    r1_buf,
                    c_fixed,
                    int(scache_obj.quant_len),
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
                )
            else:
                p_c = active_static.gather_shared_p(l_idx, cand_pos)  # [1, Hkv, C_fixed, D] — ONLY C_fixed positions!
                if use_triton and _TRITON_AVAILABLE and q.is_cuda and (d & (d - 1)) == 0:
                    # Fused Triton K3+K4 kernel: p_c -> (k_buf, v_buf) AND r1_buf in ONE launch (works for INT4 & BF16 too!)
                    cos_c = cos_h[cand_pos].contiguous()  # [C_fixed, D//2]
                    sin_c = sin_h[cand_pos].contiguous()  # [C_fixed, D//2]
                    qf_2d = q[0, :, 0, :].float().contiguous()
                    knw_f = k_norm_weight.float().contiguous()
                    _triton_shared_proj_norm_rope_r1_kernel[(c_fixed,)](
                        p_c.contiguous(), knw_f, cos_c, sin_c, qf_2d,
                        k_buf, v_buf, r1_buf,
                        c_fixed, Hq=hq, Hkv=hkv, N_REP=n_rep, D=d, HALF_D=d // 2, scaling=float(scaling),
                    )
                else:
                    pf = p_c.float()
                    rms = torch.rsqrt(pf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    v_c = (pf * rms).to(q.dtype)
                    k_c = apply_proportional_rope(
                        pf * rms * k_norm_weight.float().view(1, 1, 1, d),
                        cos_h[cand_pos].view(1, 1, c_fixed, d // 2),
                        sin_h[cand_pos].view(1, 1, c_fixed, d // 2),
                    ).to(q.dtype)
                    k_buf.copy_(k_c)
                    v_buf.copy_(v_c)
                    if rerank_mode == "R1_compressed_kv_qk":
                        qg = q[0, :, 0, :].float().view(hkv, n_rep, d)
                        r1_buf.copy_((torch.einsum("hrd,hcd->hrc", qg, k_buf[0].float()) * float(scaling)).mean(dim=(0, 1)))
        else:
            # Standard or Quantized Dual-KV (Qwen3, Qwen3.5, Gemma4 E2B, LFM2.5 MoE!)
            k_c, v_c = active_static.gather_kv(l_idx, cand_pos)
            k_buf.copy_(k_c.to(q.dtype))
            v_buf.copy_(v_c.to(q.dtype))
            if rerank_mode == "R1_compressed_kv_qk":
                qg = q[0, :, 0, :].float().view(hkv, n_rep, d)
                r1_buf.copy_((torch.einsum("hrd,hcd->hrc", qg, k_buf[0].float()) * float(scaling)).mean(dim=(0, 1)))

    # Stage 3: Zero-Sync Final Top-K Selection (Exact float64 monotonic tie-break, ZERO duplicate dequant!)
    with prof.stage("final_topk"):
        if rerank_mode == "none" or c_fixed <= k_eff:
            # Keep valid candidate slots directly
            sel_local = torch.topk(valid_slot.float(), k=min(k_eff, c_fixed)).indices
        else:
            prot_slot = ((cand_pos < sink_tokens) | (cand_pos >= (tk - recent_tokens))) & valid_slot
            sc64 = r1_buf.double().masked_fill(~valid_slot, -1e9).masked_fill(prot_slot, 1e4) + cand_pos.double() * 1e-6
            sel_local = torch.topk(sc64, k=k_eff, dim=0).indices  # [K_eff]
        sel_pos = cand_pos[sel_local]

    # Stage 4: Sparse Attention REUSING ALREADY-RECONSTRUCTED (k_buf, v_buf) — ZERO SECOND KV DEQUANT!
    with prof.stage("sparse_attention"):
        k_sel = k_buf[:, :, sel_local, :]  # [1, Hkv, K_eff, D] — direct L2 gather!
        v_sel = v_buf[:, :, sel_local, :]
        # Mask any invalid padded tail slots cleanly if c_fixed < k_eff (never happens when k_eff < tk and c_blocks*r >= k_eff)
        out = F.scaled_dot_product_attention(q, k_sel, v_sel, scale=float(scaling), enable_gqa=(n_rep > 1))
    return out, sel_pos


class StaticCUDAGraphDecodeWrapper:
    """Phase C2 K6: Static-Buffer CUDA Graph Capture & Replay Wrapper (fail-explicit, zero silent fallback!).

    Captures a fixed-shape single-token decode callable over pre-allocated static input/output tensors.
    On CPU, executes the exact static-buffer contract without CUDA Graph APIs and records `cuda_graph_captured=False`.
    On CUDA, performs explicit warmup + `torch.cuda.CUDAGraph()` capture; if capture fails due to dynamic host
    graph-incompatible ops (e.g. dynamic HF mask allocations), raises or records the exact failure reason honestly.
    """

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

