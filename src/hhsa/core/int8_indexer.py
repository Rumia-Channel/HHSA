"""Phase 8C Step 3: INT8 Indexer (PTQ + Indexer-only QAT STE + INT8xINT8->INT32 Scoring).

Provides:
  - Fixed-shape per-block symmetric INT8 Indexer Key Cache (`int8` keys + `fp32` per-block scale)
  - Dynamic symmetric INT8 Query quantization + exact INT32 accumulation scoring
  - Straight-Through Estimator (STE) fake-quantization for frozen-backbone Indexer-only QAT
  - PTQ vs BF16 Top-K / Top-C Recall & exact memory savings diagnostic.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F


def quantize_symmetric_int8(x: torch.Tensor, *, eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-vector INT8 quantization along the last dimension (`[-127, 127]`)."""
    x_f32 = x.to(torch.float32)
    max_abs = x_f32.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(x_f32 / scale), -127.0, 127.0).to(torch.int8)
    return q, scale


def fake_quantize_int8_ste(x: torch.Tensor, *, eps: float = 1e-8) -> torch.Tensor:
    """Straight-Through Estimator (STE) symmetric INT8 fake-quantization for Indexer-only QAT."""
    x_f32 = x.to(torch.float32)
    max_abs = x_f32.abs().amax(dim=-1, keepdim=True).clamp(min=eps).detach()
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(x_f32 / scale), -127.0, 127.0)
    deq = q * scale
    # STE: forward uses quantized value, backward passes identity gradient
    return (x_f32 + (deq - x_f32).detach()).to(x.dtype)


class StaticInt8IndexerKVCache:
    """Fixed-shape, CUDA-Graph-friendly per-block INT8 Indexer Key Cache."""

    def __init__(
        self,
        *,
        active_layers: Sequence[int],
        max_blocks: int,
        num_k_heads: int,
        head_dim: int,
        device: torch.device,
        scale_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.active_layers = tuple(int(x) for x in active_layers)
        self.max_blocks = int(max_blocks)
        self.num_k_heads = int(num_k_heads)
        self.head_dim = int(head_dim)
        self.device = device
        self.scale_dtype = scale_dtype

        self._q_keys: dict[int, torch.Tensor] = {}
        self._scales: dict[int, torch.Tensor] = {}
        for lid in self.active_layers:
            self._q_keys[lid] = torch.zeros(
                (1, self.num_k_heads, self.max_blocks, self.head_dim),
                dtype=torch.int8,
                device=device,
            )
            self._scales[lid] = torch.ones(
                (1, self.num_k_heads, self.max_blocks, 1),
                dtype=scale_dtype,
                device=device,
            )

    def reset(self) -> None:
        for lid in self.active_layers:
            self._q_keys[lid].zero_()
            self._scales[lid].fill_(1.0)

    def q_keys(self, layer_idx: int) -> torch.Tensor:
        return self._q_keys[int(layer_idx)]

    def scales(self, layer_idx: int) -> torch.Tensor:
        return self._scales[int(layer_idx)]

    @torch.no_grad()
    def prefill_from_float_blocks(self, layer_idx: int, float_block_keys: torch.Tensor, num_blocks: int) -> None:
        """Quantize `[1, Hk, >=num_blocks, D]` float/BF16 block keys into INT8 + per-block scale."""
        lid = int(layer_idx)
        n = int(num_blocks)
        if n <= 0:
            return
        qk, sc = quantize_symmetric_int8(float_block_keys[:, :, :n, :])
        self._q_keys[lid][:, :, :n, :].copy_(qk)
        self._scales[lid][:, :, :n, :].copy_(sc.to(self.scale_dtype))

    @torch.no_grad()
    def decode_update_inplace(self, layer_idx: int, new_block_key: torch.Tensor, blk_idx: torch.Tensor) -> None:
        """Branchless, zero-host-sync in-place INT8 update for block index `blk_idx [1]`."""
        lid = int(layer_idx)
        qk, sc = quantize_symmetric_int8(new_block_key)
        idx = blk_idx.reshape(1).to(torch.long)
        self._q_keys[lid].index_copy_(2, idx, qk)
        self._scales[lid].index_copy_(2, idx, sc.to(self.scale_dtype))

    def allocated_bytes(self) -> int:
        total = 0
        for lid in self.active_layers:
            qk = self._q_keys[lid]
            sc = self._scales[lid]
            total += qk.numel() * qk.element_size() + sc.numel() * sc.element_size()
        return total


@torch.no_grad()
def int8_indexer_score_blocks(
    q_idx: torch.Tensor,  # [1, Hq, 1, D] float/bf16
    k_int8: torch.Tensor,  # [1, Hk, N, D] int8
    k_scales: torch.Tensor,  # [1, Hk, N, 1] float32/bf16
    w_idx: torch.Tensor,  # [1, Hq, 1] or [1, 1, Hq]
) -> torch.Tensor:
    """Compute INT8xINT8 -> INT32 dot-product Indexer scores `[N]` with scale restoration."""
    q_i8, q_scale = quantize_symmetric_int8(q_idx[0, :, 0, :])  # [Hq, D], [Hq, 1]
    hq, d = q_i8.shape
    hk = int(k_int8.shape[1])
    if hk == 1:
        # Exact INT32 accumulation (equivalent to Tensor Core INT8->INT32 GEMM)
        dots_i32 = torch.matmul(q_i8.to(torch.int32), k_int8[0, 0].to(torch.int32).transpose(0, 1))  # [Hq, N]
        scale_mat = q_scale.to(torch.float32) * k_scales[0, 0].to(torch.float32).transpose(0, 1)  # [Hq, N]
    else:
        rep = max(1, hq // hk)
        k_exp = k_int8[0].repeat_interleave(rep, dim=0).to(torch.int32)  # [Hq, N, D]
        ks_exp = k_scales[0].repeat_interleave(rep, dim=0).to(torch.float32).squeeze(-1)  # [Hq, N]
        dots_i32 = torch.einsum("hd,hnd->hn", q_i8.to(torch.int32), k_exp)
        scale_mat = q_scale.to(torch.float32) * ks_exp
    dots_f32 = dots_i32.to(torch.float32) * scale_mat
    w = w_idx.reshape(hq, 1).to(torch.float32)
    return (F.relu(dots_f32) * w).sum(dim=0)


@torch.no_grad()
def evaluate_int8_ptq_vs_bf16(
    q_idx: torch.Tensor,
    bf16_block_keys: torch.Tensor,
    w_idx: torch.Tensor,
    *,
    k_sel: int,
    c_sel: int,
) -> dict[str, Any]:
    """Compare INT8 PTQ Indexer scoring against BF16 reference on Top-K/Top-C recall & cache bytes."""
    n_blks = int(bf16_block_keys.shape[2])
    hk = int(bf16_block_keys.shape[1])
    d = int(bf16_block_keys.shape[3])

    # BF16 reference scores
    q_f = q_idx[0, :, 0, :].to(torch.float32)
    k_f = bf16_block_keys[0, 0].to(torch.float32)
    hq = int(q_f.shape[0])
    w_f = w_idx.reshape(hq, 1).to(torch.float32)
    ref_scores = (F.relu(torch.matmul(q_f, k_f.transpose(0, 1))) * w_f).sum(dim=0)

    # INT8 PTQ scores
    cache = StaticInt8IndexerKVCache(
        active_layers=(0,),
        max_blocks=n_blks,
        num_k_heads=hk,
        head_dim=d,
        device=bf16_block_keys.device,
    )
    cache.prefill_from_float_blocks(0, bf16_block_keys, n_blks)
    i8_scores = int8_indexer_score_blocks(q_idx, cache.q_keys(0), cache.scales(0), w_idx)

    k_eff = min(int(k_sel), n_blks)
    c_eff = min(int(c_sel), n_blks)
    ref_topc = torch.topk(ref_scores, k=c_eff, largest=True, sorted=True).indices
    i8_topc = torch.topk(i8_scores, k=c_eff, largest=True, sorted=True).indices
    ref_topk = ref_topc[:k_eff]
    i8_topk = i8_topc[:k_eff]

    topk_rec = float(torch.isin(ref_topk, i8_topk).float().mean().item())
    topc_rec = float(torch.isin(ref_topc, i8_topc).float().mean().item())
    bf16_bytes = n_blks * hk * d * 2  # BF16 = 2 bytes/elem
    int8_bytes = cache.allocated_bytes()
    return {
        "num_blocks": n_blks,
        "topk_recall_vs_bf16": round(topk_rec, 6),
        "topc_recall_vs_bf16": round(topc_rec, 6),
        "mean_abs_score_diff": round(float((ref_scores - i8_scores).abs().mean().item()), 6),
        "bf16_cache_bytes": int(bf16_bytes),
        "int8_cache_bytes": int(int8_bytes),
        "memory_reduction_pct": round((1.0 - int8_bytes / max(1, bf16_bytes)) * 100.0, 2),
    }
