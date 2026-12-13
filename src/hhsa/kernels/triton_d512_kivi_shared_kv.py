"""Step 3 (Phase 8C): D=512 Sparse Decode + KIVI + Gemma 4 Shared-Projection KV Fused Kernel.

Design highlights:
  - **D=512 Split-D Register Tiling (`2 x 256`)**:
    Splits `D=512` cleanly into `lo = [0, 256)` and `hi = [256, 512)`, aligning directly
    with Gemma 4 Proportional RoPE (`partial_rotary_factor=0.5` -> `rotary_dim=256`)
    while preventing register spilling on Hopper/Ada SMs.
  - **Gemma 4 `attention_k_eq_v=true` Shared-Projection + KIVI**:
    Stores ONLY ONE projection buffer `p = k_proj(x)` (sink BF16 + KIVI per-channel
    INT8/INT4 quantized prefix + BF16 residual ring buffer) — cutting KV cache storage
    by 50% on top of KIVI quantization.
  - **Fused On-the-Fly Reconstruction on `K_sel` Only**:
    Inside the Sparse Decode kernel, only selected `K_sel` token slots are loaded,
    dequantized from KIVI if needed, and reconstructed in registers:
      * `rms_inv = rsqrt(mean(p^2) + eps)` over full `D=512`
      * `K = ProportionalRoPE(p * rms_inv * k_norm_weight, pos, rotary_dim)`
      * `V = p * rms_inv` (`v_norm_no_scale`)
    Never materializes dense `[L, D]` K or V tensors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - CPU-only environments
    TRITON_AVAILABLE = False


__all__ = [
    "TRITON_AVAILABLE",
    "KiviSharedKVConfig",
    "KiviSharedProjectionKVCache",
    "apply_proportional_rope",
    "build_proportional_rope_cos_sin",
    "d512_kivi_shared_kv_sparse_decode",
]


@dataclass(frozen=True)
class KiviSharedKVConfig:
    """Configuration for Gemma 4 D=512 KIVI Shared-Projection KV Cache."""

    head_dim: int = 512
    rotary_dim: int = 256  # Gemma 4 proportional RoPE (partial_rotary_factor=0.5 for D=512)
    h_kv: int = 2  # MQA=1 or GQA=2
    sink_tokens: int = 16
    recent_window: int = 64
    group_size: int = 32
    bits: int = 8  # 8 (INT8) or 4 (INT4 symmetric/asymmetric per-channel)
    norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0


def build_proportional_rope_cos_sin(
    max_seq_len: int,
    rotary_dim: int,
    *,
    theta: float = 1_000_000.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `[max_seq_len, rotary_dim // 2]` cos/sin tables for Proportional RoPE."""
    half_r = int(rotary_dim) // 2
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, half_r, device=device, dtype=torch.float32) / half_r))
    pos = torch.arange(int(max_seq_len), device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [max_seq_len, half_r]
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_proportional_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
) -> torch.Tensor:
    """Apply Gemma 4 Proportional RoPE: rotate first `rotary_dim` channels, pass rest untouched.

    Args:
        x: `[..., D]`
        cos: `[..., rotary_dim // 2]` broadcastable to `x[..., :rotary_dim // 2]`
        sin: `[..., rotary_dim // 2]` broadcastable to `x[..., :rotary_dim // 2]`
        rotary_dim: Even integer `<= D`.
    """
    r = int(rotary_dim)
    if r == 0:
        return x
    half = r // 2
    x_rot_1 = x[..., :half]
    x_rot_2 = x[..., half:r]
    x_pass = x[..., r:]
    out_1 = x_rot_1 * cos - x_rot_2 * sin
    out_2 = x_rot_1 * sin + x_rot_2 * cos
    if x_pass.shape[-1] == 0:
        return torch.cat([out_1, out_2], dim=-1)
    return torch.cat([out_1, out_2, x_pass], dim=-1)


class KiviSharedProjectionKVCache:
    """Single-buffer KIVI-quantized Shared-Projection KV Cache (`attention_k_eq_v=true`).

    Stores `p = k_proj(x)` once across:
      - `sink_p`: `[B, H_kv, S, D]` exact
      - `quant_p_q`: `[B, H_kv, max_groups, G, D]` int8 (range `[-qmax, qmax]`)
      - `quant_p_scale`: `[B, H_kv, max_groups, D]` float32 (per-channel scale over group G)
      - `ring_p`: `[B, H_kv, R_cap, D]` exact residual window
    """

    def __init__(
        self,
        *,
        batch_size: int,
        max_seq_len: int,
        config: KiviSharedKVConfig | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.config = config or KiviSharedKVConfig()
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.device = torch.device(device)
        self.dtype = dtype

        c = self.config
        self.qmax = (1 << (int(c.bits) - 1)) - 1  # 127 for INT8, 7 for INT4
        n_ring_blocks = (c.recent_window + c.group_size - 1) // c.group_size + 1
        self.ring_cap = max(c.group_size, n_ring_blocks * c.group_size)
        self.max_groups = max(1, (self.max_seq_len + c.group_size - 1) // c.group_size)

        self.sink_p = torch.zeros(
            (self.batch_size, c.h_kv, c.sink_tokens, c.head_dim), dtype=dtype, device=self.device
        )
        self.quant_p_q = torch.zeros(
            (self.batch_size, c.h_kv, self.max_groups, c.group_size, c.head_dim),
            dtype=torch.int8,
            device=self.device,
        )
        self.quant_p_scale = torch.ones(
            (self.batch_size, c.h_kv, self.max_groups, c.head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self.ring_p = torch.zeros(
            (self.batch_size, c.h_kv, self.ring_cap, c.head_dim), dtype=dtype, device=self.device
        )

        # Device-resident state cursors for CUDA Graph compatibility
        self.total_len_buf = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.quant_len_buf = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.total_len: int = 0
        self.quant_len: int = 0

    def prefill_from_shared_proj(self, p: torch.Tensor) -> None:
        """Populate sink, KIVI-quantized prefix, and residual ring buffer from `p [B, H_kv, L, D]`."""
        c = self.config
        seq_len = int(p.shape[2])
        if seq_len > self.max_seq_len:
            raise ValueError(f"seq_len={seq_len} exceeds max_seq_len={self.max_seq_len}")

        s_end = min(seq_len, c.sink_tokens)
        if s_end > 0:
            self.sink_p[:, :, :s_end, :].copy_(p[:, :, :s_end, :].to(self.dtype))

        rem = max(0, seq_len - c.sink_tokens)
        quant_tokens = max(0, ((rem - c.recent_window) // c.group_size) * c.group_size)
        n_groups = quant_tokens // c.group_size

        if n_groups > 0:
            q_slice = p[:, :, c.sink_tokens : c.sink_tokens + quant_tokens, :].to(torch.float32)
            q_slice = q_slice.view(self.batch_size, c.h_kv, n_groups, c.group_size, c.head_dim)
            # KIVI per-channel quantization across group dimension G
            amax = q_slice.abs().amax(dim=3)  # [B, H_kv, n_groups, D]
            scale = (amax / float(self.qmax)).clamp_min(1e-8)
            q_int = torch.round(q_slice / scale.unsqueeze(3)).clamp(-self.qmax, self.qmax).to(torch.int8)
            self.quant_p_q[:, :, :n_groups, :, :].copy_(q_int)
            self.quant_p_scale[:, :, :n_groups, :].copy_(scale)

        res_start = c.sink_tokens + quant_tokens
        for pos in range(res_start, seq_len):
            ring_idx = (pos - c.sink_tokens) % self.ring_cap
            self.ring_p[:, :, ring_idx, :].copy_(p[:, :, pos, :].to(self.dtype))

        self.total_len = seq_len
        self.quant_len = quant_tokens
        self.total_len_buf.fill_(seq_len)
        self.quant_len_buf.fill_(quant_tokens)

    def gather_dequantized_p(self, slot_ids: torch.Tensor) -> torch.Tensor:
        """Gather & KIVI-dequantize `p` strictly for selected `slot_ids [K_sel]` (never full L)."""
        c = self.config
        slots = slot_ids.to(torch.int64).to(self.device)
        k_sel = int(slots.numel())
        valid = (slots >= 0) & (slots < self.total_len)
        safe = torch.where(valid, slots, torch.zeros_like(slots))

        is_sink = safe < c.sink_tokens
        rel = (safe - c.sink_tokens).clamp_min(0)
        is_quant = (~is_sink) & (rel < self.quant_len)

        # Gather from all 3 regions strictly on K_sel indices (O(K_sel * D), never O(L * D))
        sink_idx = safe.clamp(max=max(0, c.sink_tokens - 1))
        p_sink = self.sink_p[:, :, sink_idx, :].to(torch.float32)

        grp_idx = (rel // c.group_size).clamp(max=self.max_groups - 1)
        in_grp = rel % c.group_size
        # [B, H_kv, K_sel, D]
        q_vals = self.quant_p_q[:, :, grp_idx, in_grp, :].to(torch.float32)
        q_scales = self.quant_p_scale[:, :, grp_idx, :]
        p_quant = q_vals * q_scales

        ring_idx = rel % self.ring_cap
        p_ring = self.ring_p[:, :, ring_idx, :].to(torch.float32)

        p_sel = torch.where(
            is_sink.view(1, 1, k_sel, 1),
            p_sink,
            torch.where(is_quant.view(1, 1, k_sel, 1), p_quant, p_ring),
        )
        return torch.where(valid.view(1, 1, k_sel, 1), p_sel, torch.zeros_like(p_sel))

    def memory_bytes(self) -> dict[str, int]:
        """Compare Shared-Projection KIVI footprint vs standard separate K+V BF16."""
        c = self.config
        el_bytes = 2  # BF16 reference
        std_kv_bf16 = 2 * self.batch_size * c.h_kv * self.total_len * c.head_dim * el_bytes
        shared_bf16 = self.batch_size * c.h_kv * self.total_len * c.head_dim * el_bytes
        sink_bytes = self.batch_size * c.h_kv * min(self.total_len, c.sink_tokens) * c.head_dim * el_bytes
        quant_elem_bytes = 1.0 if c.bits == 8 else 0.5
        n_groups = self.quant_len // c.group_size
        quant_bytes = int(
            self.batch_size * c.h_kv * self.quant_len * c.head_dim * quant_elem_bytes
            + self.batch_size * c.h_kv * n_groups * c.head_dim * 2  # fp16 scales
        )
        res_tokens = max(0, self.total_len - min(self.total_len, c.sink_tokens) - self.quant_len)
        res_bytes = self.batch_size * c.h_kv * res_tokens * c.head_dim * el_bytes
        kivi_shared = sink_bytes + quant_bytes + res_bytes
        return {
            "standard_separate_kv_bf16_bytes": int(std_kv_bf16),
            "shared_proj_bf16_bytes": int(shared_bf16),
            "shared_proj_kivi_bytes": int(kivi_shared),
            "compression_ratio_vs_std_bf16": round(std_kv_bf16 / max(1, kivi_shared), 3),
        }


if TRITON_AVAILABLE:

    @triton.jit
    def _triton_d512_kivi_shared_kv_decode_kernel(
        q_ptr,  # [H_q, 512] fp32/bf16
        sink_p_ptr,  # [H_kv, S, 512]
        quant_q_ptr,  # [H_kv, max_groups, G, 512] int8
        quant_s_ptr,  # [H_kv, max_groups, 512] fp32
        ring_p_ptr,  # [H_kv, R_cap, 512]
        k_norm_w_ptr,  # [512] fp32
        cos_ptr,  # [max_seq, 128] fp32 (rotary_dim=256 -> half=128)
        sin_ptr,  # [max_seq, 128] fp32
        slot_ids_ptr,  # [K_sel] int32
        total_len_ptr,  # [1] int64
        quant_len_ptr,  # [1] int64
        out_ptr,  # [H_q, 512] fp32
        stride_qh: tl.constexpr,
        stride_sh: tl.constexpr,
        stride_st: tl.constexpr,
        stride_qgh: tl.constexpr,
        stride_qgg: tl.constexpr,
        stride_qgt: tl.constexpr,
        stride_qsh: tl.constexpr,
        stride_qsg: tl.constexpr,
        stride_rh: tl.constexpr,
        stride_rt: tl.constexpr,
        stride_cos: tl.constexpr,
        H_Q_PER_KV: tl.constexpr,
        SINK_TOKENS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        RING_CAP: tl.constexpr,
        K_SEL: tl.constexpr,
        NORM_EPS: tl.constexpr,
        SCALE: tl.constexpr,
        HALF_D: tl.constexpr,  # 256
        ROT_HALF: tl.constexpr,  # 128 (for rotary_dim=256)
    ):
        """Fused D=512 Split-D (2x256) KIVI + Shared-Projection KV + Proportional RoPE Decode."""
        hq_id = tl.program_id(0)
        hkv_id = hq_id // H_Q_PER_KV

        total_len = tl.load(total_len_ptr)
        quant_len = tl.load(quant_len_ptr)

        offs_h = tl.arange(0, HALF_D)
        offs_r = tl.arange(0, ROT_HALF)

        # Load Q split into lo=[0..256) and hi=[256..512)
        q_lo = tl.load(q_ptr + hq_id * stride_qh + offs_h).to(tl.float32)
        q_hi = tl.load(q_ptr + hq_id * stride_qh + HALF_D + offs_h).to(tl.float32)

        knw_lo = tl.load(k_norm_w_ptr + offs_h).to(tl.float32)
        knw_hi = tl.load(k_norm_w_ptr + HALF_D + offs_h).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc_lo = tl.zeros((HALF_D,), dtype=tl.float32)
        acc_hi = tl.zeros((HALF_D,), dtype=tl.float32)

        for idx in range(0, K_SEL):
            slot = tl.load(slot_ids_ptr + idx).to(tl.int64)
            if (slot >= 0) & (slot < total_len):
                # Load & KIVI-dequantize shared projection p in 2x256 register halves
                if slot < SINK_TOKENS:
                    base = hkv_id * stride_sh + slot * stride_st
                    p_lo = tl.load(sink_p_ptr + base + offs_h).to(tl.float32)
                    p_hi = tl.load(sink_p_ptr + base + HALF_D + offs_h).to(tl.float32)
                else:
                    rel = slot - SINK_TOKENS
                    if rel < quant_len:
                        g_id = rel // GROUP_SIZE
                        g_off = rel - g_id * GROUP_SIZE
                        q_base = hkv_id * stride_qgh + g_id * stride_qgg + g_off * stride_qgt
                        s_base = hkv_id * stride_qsh + g_id * stride_qsg
                        p_lo = tl.load(quant_q_ptr + q_base + offs_h).to(tl.float32) * tl.load(
                            quant_s_ptr + s_base + offs_h
                        )
                        p_hi = tl.load(quant_q_ptr + q_base + HALF_D + offs_h).to(tl.float32) * tl.load(
                            quant_s_ptr + s_base + HALF_D + offs_h
                        )
                    else:
                        r_idx = rel % RING_CAP
                        r_base = hkv_id * stride_rh + r_idx * stride_rt
                        p_lo = tl.load(ring_p_ptr + r_base + offs_h).to(tl.float32)
                        p_hi = tl.load(ring_p_ptr + r_base + HALF_D + offs_h).to(tl.float32)

                # Full D=512 RMSNorm across both halves
                ss = (tl.sum(p_lo * p_lo) + tl.sum(p_hi * p_hi)) / 512.0
                rms_inv = 1.0 / tl.sqrt(ss + NORM_EPS)

                # V = v_norm_no_scale(p)
                v_lo = p_lo * rms_inv
                v_hi = p_hi * rms_inv

                # K_pre = k_norm(p)
                k_lo_pre = v_lo * knw_lo
                k_hi = v_hi * knw_hi

                # Proportional RoPE on lo=[0..256): split [0..128) and [128..256)
                cos_v = tl.load(cos_ptr + slot * stride_cos + offs_r)
                sin_v = tl.load(sin_ptr + slot * stride_cos + offs_r)
                q1 = tl.load(q_ptr + hq_id * stride_qh + offs_r).to(tl.float32)
                q2 = tl.load(q_ptr + hq_id * stride_qh + ROT_HALF + offs_r).to(tl.float32)

                score = tl.sum(q_hi * k_hi)
                # Load rotary halves [0..128) and [128..256) (L1-resident from p_lo load)
                if slot < SINK_TOKENS:
                    base = hkv_id * stride_sh + slot * stride_st
                    p1 = tl.load(sink_p_ptr + base + offs_r).to(tl.float32)
                    p2 = tl.load(sink_p_ptr + base + ROT_HALF + offs_r).to(tl.float32)
                else:
                    rel = slot - SINK_TOKENS
                    if rel < quant_len:
                        g_id = rel // GROUP_SIZE
                        g_off = rel - g_id * GROUP_SIZE
                        q_base = hkv_id * stride_qgh + g_id * stride_qgg + g_off * stride_qgt
                        s_base = hkv_id * stride_qsh + g_id * stride_qsg
                        p1 = tl.load(quant_q_ptr + q_base + offs_r).to(tl.float32) * tl.load(
                            quant_s_ptr + s_base + offs_r
                        )
                        p2 = tl.load(quant_q_ptr + q_base + ROT_HALF + offs_r).to(tl.float32) * tl.load(
                            quant_s_ptr + s_base + ROT_HALF + offs_r
                        )
                    else:
                        r_idx = rel % RING_CAP
                        r_base = hkv_id * stride_rh + r_idx * stride_rt
                        p1 = tl.load(ring_p_ptr + r_base + offs_r).to(tl.float32)
                        p2 = tl.load(ring_p_ptr + r_base + ROT_HALF + offs_r).to(tl.float32)

                knw1 = tl.load(k_norm_w_ptr + offs_r).to(tl.float32)
                knw2 = tl.load(k_norm_w_ptr + ROT_HALF + offs_r).to(tl.float32)
                k1_r = (p1 * rms_inv * knw1) * cos_v - (p2 * rms_inv * knw2) * sin_v
                k2_r = (p1 * rms_inv * knw1) * sin_v + (p2 * rms_inv * knw2) * cos_v
                score = (score + tl.sum(q1 * k1_r) + tl.sum(q2 * k2_r)) * SCALE

                m_new = tl.maximum(m_i, score)
                alpha = tl.exp(m_i - m_new)
                p_w = tl.exp(score - m_new)
                l_i = l_i * alpha + p_w
                acc_lo = acc_lo * alpha + p_w * v_lo
                acc_hi = acc_hi * alpha + p_w * v_hi
                m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        tl.store(out_ptr + hq_id * stride_qh + offs_h, acc_lo * inv_l)
        tl.store(out_ptr + hq_id * stride_qh + HALF_D + offs_h, acc_hi * inv_l)


def d512_kivi_shared_kv_sparse_decode(
    q: torch.Tensor,  # [B, H_q, 1, D] (already Q-normed + Proportional-RoPEd)
    cache: KiviSharedProjectionKVCache,
    slot_ids: torch.Tensor,  # [K_sel] int32
    k_norm_weight: torch.Tensor,  # [D]
    cos_table: torch.Tensor,  # [max_seq, rotary_dim // 2]
    sin_table: torch.Tensor,  # [max_seq, rotary_dim // 2]
    *,
    use_triton: bool = True,
) -> torch.Tensor:
    """Execute D=512 Sparse Decode with KIVI + Gemma 4 Shared-Projection KV + Proportional RoPE.

    Returns:
        `[B, H_q, 1, D]` float32 attention output.
    """
    b, h_q, q_len, d = q.shape
    c = cache.config
    assert q_len == 1, "Decode expects q_len == 1"
    assert d == c.head_dim, f"Expected D={c.head_dim}, got {d}"
    assert h_q % c.h_kv == 0, f"H_q={h_q} must be divisible by H_kv={c.h_kv}"
    h_q_per_kv = h_q // c.h_kv
    scale = 1.0 / math.sqrt(float(d))

    if (
        use_triton
        and TRITON_AVAILABLE
        and q.is_cuda
        and b == 1
        and d == 512
        and c.rotary_dim == 256
    ):
        q_2d = q.squeeze(0).squeeze(1).contiguous()
        out_2d = torch.empty((h_q, d), dtype=torch.float32, device=q.device)
        k_sel = int(slot_ids.numel())
        _triton_d512_kivi_shared_kv_decode_kernel[(h_q,)](
            q_2d,
            cache.sink_p.squeeze(0),
            cache.quant_p_q.squeeze(0),
            cache.quant_p_scale.squeeze(0),
            cache.ring_p.squeeze(0),
            k_norm_weight.to(torch.float32).contiguous(),
            cos_table.to(torch.float32).contiguous(),
            sin_table.to(torch.float32).contiguous(),
            slot_ids.to(torch.int32).contiguous(),
            cache.total_len_buf,
            cache.quant_len_buf,
            out_2d,
            stride_qh=q_2d.stride(0),
            stride_sh=cache.sink_p.stride(1),
            stride_st=cache.sink_p.stride(2),
            stride_qgh=cache.quant_p_q.stride(1),
            stride_qgg=cache.quant_p_q.stride(2),
            stride_qgt=cache.quant_p_q.stride(3),
            stride_qsh=cache.quant_p_scale.stride(1),
            stride_qsg=cache.quant_p_scale.stride(2),
            stride_rh=cache.ring_p.stride(1),
            stride_rt=cache.ring_p.stride(2),
            stride_cos=cos_table.stride(0),
            H_Q_PER_KV=h_q_per_kv,
            SINK_TOKENS=c.sink_tokens,
            GROUP_SIZE=c.group_size,
            RING_CAP=cache.ring_cap,
            K_SEL=k_sel,
            NORM_EPS=c.norm_eps,
            SCALE=scale,
            HALF_D=256,
            ROT_HALF=128,
        )
        return out_2d.view(1, h_q, 1, d)

    # Exact PyTorch reference: gather & dequantize ONLY K_sel slots, then fuse K/V reconstruction
    slots = slot_ids.to(torch.int64).to(q.device)
    valid = (slots >= 0) & (slots < cache.total_len)
    safe_slots = torch.where(valid, slots, torch.zeros_like(slots))

    p_sel = cache.gather_dequantized_p(slots)  # [B, H_kv, K_sel, D]
    rms_inv = torch.rsqrt(p_sel.pow(2).mean(dim=-1, keepdim=True) + c.norm_eps)
    v_sel = p_sel * rms_inv  # Gemma 4 v_norm_no_scale
    k_pre = v_sel * k_norm_weight.to(torch.float32).view(1, 1, 1, d)

    cos_sel = cos_table[safe_slots].to(torch.float32).view(1, 1, -1, c.rotary_dim // 2)
    sin_sel = sin_table[safe_slots].to(torch.float32).view(1, 1, -1, c.rotary_dim // 2)
    k_sel = apply_proportional_rope(k_pre, cos_sel, sin_sel, c.rotary_dim)

    # Expand GQA/MQA along H_kv -> H_q strictly on K_sel tokens
    k_exp = k_sel.repeat_interleave(h_q_per_kv, dim=1)  # [B, H_q, K_sel, D]
    v_exp = v_sel.repeat_interleave(h_q_per_kv, dim=1)  # [B, H_q, K_sel, D]

    scores = torch.matmul(q.to(torch.float32), k_exp.transpose(-2, -1)) * scale  # [B, H_q, 1, K_sel]
    scores = scores.masked_fill(~valid.view(1, 1, 1, -1), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
    return torch.matmul(probs, v_exp)
