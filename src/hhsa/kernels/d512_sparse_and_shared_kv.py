"""Phase 8C Step 4: D=512 Sparse Attention Decode & Gemma 4 Shared-Projection KV Cache.

Supports:
  - Head dims {64, 128, 256, 512}, MQA (H_kv=1, Gemma 4 12B) & GQA (H_kv=2, Gemma 4 26B A4B)
  - SharedProjectionKVCache for `attention_k_eq_v=true` models: stores only the shared `k_proj`
    projection `p` once (BF16 or per-token INT8) and reconstructs `K = RoPE(k_norm(p))` and
    `V = v_norm_no_scale(p)` strictly on the selected `K_sel` tokens on the fly.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from hhsa.core.indexer import apply_rope_from_positions, rms_normalize_no_weight
from hhsa.core.int8_indexer import quantize_symmetric_int8

SUPPORTED_HEAD_DIMS: frozenset[int] = frozenset({64, 128, 256, 512})


@torch.no_grad()
def d512_sparse_decode_attention(
    q: torch.Tensor,  # [B, Hq, 1, D]
    k_cache: torch.Tensor,  # [B, Hkv, T_max, D]
    v_cache: torch.Tensor,  # [B, Hkv, T_max, D]
    selected_slots: torch.Tensor,  # [B, 1, K] int32/int64, -1 for padding
    *,
    scaling: float | None = None,
) -> torch.Tensor:
    """Exact FP32-accumulated sparse decode supporting D in {64, 128, 256, 512}, MQA & GQA."""
    b, hq, tq, d = q.shape
    if tq != 1:
        raise ValueError(f"Expected single-token decode query (tq=1), got tq={tq}")
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"Unsupported head_dim={d}; supported={sorted(SUPPORTED_HEAD_DIMS)}")
    hkv = int(k_cache.shape[1])
    if hq % hkv != 0:
        raise ValueError(f"hq ({hq}) must be divisible by hkv ({hkv})")
    scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(d))

    slots = selected_slots.view(b, -1).to(torch.long)  # [B, K]
    valid = slots >= 0
    safe_slots = slots.clamp(min=0)
    k_len = int(slots.shape[1])

    idx_exp = safe_slots.view(b, 1, k_len, 1).expand(b, hkv, k_len, d)
    k_sel = torch.gather(k_cache, dim=2, index=idx_exp)  # [B, Hkv, K, D]
    v_sel = torch.gather(v_cache, dim=2, index=idx_exp)  # [B, Hkv, K, D]

    n_rep = hq // hkv
    if n_rep > 1:
        k_sel = k_sel.repeat_interleave(n_rep, dim=1)
        v_sel = v_sel.repeat_interleave(n_rep, dim=1)

    q_f32 = q.to(torch.float32)  # [B, Hq, 1, D]
    scores = torch.matmul(q_f32, k_sel.to(torch.float32).transpose(-2, -1)) * scale  # [B, Hq, 1, K]
    scores = scores.masked_fill(~valid.view(b, 1, 1, k_len), float("-inf"))
    # Handle all-masked rows safely
    all_masked = ~valid.any(dim=-1).view(b, 1, 1, 1)
    probs = torch.where(all_masked, torch.zeros_like(scores), F.softmax(scores, dim=-1))
    out = torch.matmul(probs, v_sel.to(torch.float32))  # [B, Hq, 1, D]
    return out.to(q.dtype)


class SharedProjectionKVCache:
    """Single-buffer KV cache for Gemma 4 `attention_k_eq_v=true` Global layers.

    Stores the shared linear projection `p = k_proj(hidden_states)` ONCE per token
    (in BF16/FP32 or per-token symmetric INT8), and reconstructs:
      - `K_sel = apply_rope_from_positions(k_norm(p_sel), sel_pos, rope_theta, rotary_dim)`
      - `V_sel = rms_normalize_no_weight(p_sel, rms_norm_eps)`
    strictly for the `K_sel` sparse selected tokens during decode.
    """

    def __init__(
        self,
        *,
        max_cache_len: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float = 1_000_000.0,
        partial_rotary_factor: float = 0.25,
        rms_norm_eps: float = 1e-6,
        quantize_int8: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        if head_dim not in SUPPORTED_HEAD_DIMS:
            raise ValueError(f"Unsupported head_dim={head_dim}")
        self.max_cache_len = int(max_cache_len)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rope_theta = float(rope_theta)
        self.rotary_dim = int(round(self.head_dim * float(partial_rotary_factor)))
        self.rms_norm_eps = float(rms_norm_eps)
        self.quantize_int8 = bool(quantize_int8)
        self.dtype = dtype
        self.device = device

        if self.quantize_int8:
            self._p_int8 = torch.zeros(
                (1, self.num_kv_heads, self.max_cache_len, self.head_dim),
                dtype=torch.int8,
                device=device,
            )
            self._p_scales = torch.ones(
                (1, self.num_kv_heads, self.max_cache_len, 1),
                dtype=torch.float32,
                device=device,
            )
            self._p_float: torch.Tensor | None = None
        else:
            self._p_float = torch.zeros(
                (1, self.num_kv_heads, self.max_cache_len, self.head_dim),
                dtype=dtype,
                device=device,
            )
            self._p_int8 = None
            self._p_scales = None

    @torch.no_grad()
    def write_positions(self, p_shared: torch.Tensor, positions: torch.Tensor) -> None:
        """Store shared projection `p_shared [1, Hkv, T, D]` at `positions [T]`."""
        pos = positions.reshape(-1).to(torch.long)
        if self.quantize_int8:
            assert self._p_int8 is not None and self._p_scales is not None
            qp, sc = quantize_symmetric_int8(p_shared)
            self._p_int8.index_copy_(2, pos, qp)
            self._p_scales.index_copy_(2, pos, sc.to(torch.float32))
        else:
            assert self._p_float is not None
            self._p_float.index_copy_(2, pos, p_shared.to(self.dtype))

    @torch.no_grad()
    def gather_reconstruct_kv(
        self,
        selected_slots: torch.Tensor,  # [1, 1, K] int32/int64
        *,
        k_norm: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct `(K_sel, V_sel)` of shape `[1, Hkv, K, D]` strictly on `selected_slots`."""
        slots = selected_slots.view(1, -1).to(torch.long)  # [1, K]
        k_len = int(slots.shape[1])
        safe_slots = slots.clamp(min=0)
        idx_exp = safe_slots.view(1, 1, k_len, 1).expand(1, self.num_kv_heads, k_len, self.head_dim)

        if self.quantize_int8:
            assert self._p_int8 is not None and self._p_scales is not None
            p_q = torch.gather(self._p_int8, dim=2, index=idx_exp).to(torch.float32)
            sc_idx = safe_slots.view(1, 1, k_len, 1).expand(1, self.num_kv_heads, k_len, 1)
            p_sc = torch.gather(self._p_scales, dim=2, index=sc_idx)
            p_sel = (p_q * p_sc).to(self.dtype)
        else:
            assert self._p_float is not None
            p_sel = torch.gather(self._p_float, dim=2, index=idx_exp)

        # Key path: learnable k_norm + Proportional Partial RoPE at exact token positions
        k_normed = k_norm(p_sel)
        k_sel = apply_rope_from_positions(
            k_normed,
            safe_slots,
            self.rope_theta,
            rotary_dim=self.rotary_dim,
        )
        # Value path: scale-free RMSNorm, NO RoPE (matches transformers modeling_gemma4.py)
        v_sel = rms_normalize_no_weight(p_sel.to(torch.float32), eps=self.rms_norm_eps).to(self.dtype)
        return k_sel, v_sel

    @torch.no_grad()
    def sparse_decode(
        self,
        q: torch.Tensor,  # [1, Hq, 1, D]
        selected_slots: torch.Tensor,  # [1, 1, K]
        *,
        k_norm: nn.Module,
        scaling: float | None = None,
    ) -> torch.Tensor:
        """On-the-fly K/V reconstruction + sparse decode strictly over `selected_slots`."""
        b, hq, tq, d = q.shape
        if b != 1 or tq != 1 or d != self.head_dim:
            raise ValueError(f"Expected q [1, Hq, 1, {self.head_dim}], got {tuple(q.shape)}")
        k_sel, v_sel = self.gather_reconstruct_kv(selected_slots, k_norm=k_norm)
        scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(d))
        slots = selected_slots.view(1, -1).to(torch.long)
        valid = slots >= 0
        k_len = int(slots.shape[1])

        n_rep = hq // self.num_kv_heads
        if n_rep > 1:
            k_sel = k_sel.repeat_interleave(n_rep, dim=1)
            v_sel = v_sel.repeat_interleave(n_rep, dim=1)

        scores = torch.matmul(q.to(torch.float32), k_sel.to(torch.float32).transpose(-2, -1)) * scale
        scores = scores.masked_fill(~valid.view(1, 1, 1, k_len), float("-inf"))
        all_masked = ~valid.any(dim=-1).view(1, 1, 1, 1)
        probs = torch.where(all_masked, torch.zeros_like(scores), F.softmax(scores, dim=-1))
        return torch.matmul(probs, v_sel.to(torch.float32)).to(q.dtype)

    def allocated_bytes(self) -> int:
        if self.quantize_int8:
            assert self._p_int8 is not None and self._p_scales is not None
            return (
                self._p_int8.numel() * self._p_int8.element_size()
                + self._p_scales.numel() * self._p_scales.element_size()
            )
        assert self._p_float is not None
        return self._p_float.numel() * self._p_float.element_size()

    def memory_comparison_vs_dual_bf16(self) -> dict[str, Any]:
        dual_bf16 = 2 * self.max_cache_len * self.num_kv_heads * self.head_dim * 2
        ours = self.allocated_bytes()
        return {
            "dual_bf16_bytes": int(dual_bf16),
            "shared_proj_bytes": int(ours),
            "quantize_int8": self.quantize_int8,
            "memory_reduction_pct": round((1.0 - ours / max(1, dual_bf16)) * 100.0, 2),
        }
