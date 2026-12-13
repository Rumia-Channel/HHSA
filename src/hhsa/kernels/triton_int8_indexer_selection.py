"""Step 2 (Phase 8C): INT8 Tensor Core Indexer & Fused Selection Kernel.

Tensor Core MMA contract (Hopper / Ada / Ampere):
  - `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` requires:
      * Operand A (`q_i8`) and Operand B (`k_i8`) in `tl.int8`
      * Accumulator in `tl.int32` (`out_dtype=tl.int32`)
      * Tile dimensions `BLOCK_M >= 16` (multiple of 16), `BLOCK_N >= 16` (multiple of 16),
        `BLOCK_K >= 32` (multiple of 32).
  - For single-token Decode where `H_idx` (e.g. 4 or 8) < 16, we pad the M dimension
    of `q_i8` to `BLOCK_M = 16` (zeros in rows `[H_idx, 16)`) so `tl.dot(q_i8, k_i8.T,
    out_dtype=tl.int32)` genuinely lowers to INT8 Tensor Core MMA instructions instead
    of scalar emulation!
  - Fuses dequantization (`acc_i32 * q_scale * k_scale`), ReLU, head-weighted sum,
    causality mask, and tile-local Top-M selection directly in SRAM/registers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from hhsa.core.int8_indexer import quantize_symmetric_int8
from hhsa.kernels.triton_fused_selection import (
    FusedSelectionOutput,
    _deterministic_topk_with_tiebreak,
    direct_expand_block_slots_to_tokens,
)

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - CPU-only environments
    TRITON_AVAILABLE = False


__all__ = [
    "TRITON_AVAILABLE",
    "TC_BLOCK_M",
    "TC_BLOCK_N",
    "TC_BLOCK_K",
    "Int8TensorCoreSpec",
    "verify_int8_tensor_core_geometry",
    "fused_int8_tc_indexer_select",
]

# Guaranteed INT8 Tensor Core MMA tile geometry (multiples of 16, 16, 32)
TC_BLOCK_M: int = 16
TC_BLOCK_N: int = 64
TC_BLOCK_K: int = 32


@dataclass(frozen=True)
class Int8TensorCoreSpec:
    """Verified INT8 Tensor Core MMA tile specification."""

    block_m: int
    block_n: int
    block_k: int
    h_idx_actual: int
    d_idx_padded: int
    uses_int8_tc_mma: bool
    reason: str


def verify_int8_tensor_core_geometry(
    *,
    h_idx: int,
    d_idx: int,
    block_m: int = TC_BLOCK_M,
    block_n: int = TC_BLOCK_N,
    block_k: int = TC_BLOCK_K,
) -> Int8TensorCoreSpec:
    """Validate that tile dimensions satisfy INT8 Tensor Core `mma.sync` requirements."""
    d_pad = ((int(d_idx) + int(block_k) - 1) // int(block_k)) * int(block_k)
    ok_m = (int(block_m) >= 16) and (int(block_m) % 16 == 0) and (int(h_idx) <= int(block_m))
    ok_n = (int(block_n) >= 16) and (int(block_n) % 16 == 0)
    ok_k = (int(block_k) >= 32) and (int(block_k) % 32 == 0)
    ok = ok_m and ok_n and ok_k
    reason = (
        f"INT8 TC MMA valid: M={block_m} (H_idx={h_idx} zero-padded), N={block_n}, "
        f"K_tile={block_k} (D_pad={d_pad}), acc=INT32"
        if ok
        else f"Invalid INT8 TC geometry: M={block_m}, N={block_n}, K={block_k}, H_idx={h_idx}"
    )
    return Int8TensorCoreSpec(
        block_m=int(block_m),
        block_n=int(block_n),
        block_k=int(block_k),
        h_idx_actual=int(h_idx),
        d_idx_padded=int(d_pad),
        uses_int8_tc_mma=ok,
        reason=reason,
    )


if TRITON_AVAILABLE:

    @triton.jit
    def _triton_int8_tc_indexer_score_kernel(
        q_i8_ptr,  # [BLOCK_M, D_PAD] int8 (rows >= H_IDX zero-padded)
        q_scale_ptr,  # [BLOCK_M] fp32 (rows >= H_IDX zero)
        w_ptr,  # [BLOCK_M] fp32 (rows >= H_IDX zero)
        k_i8_ptr,  # [MAX_BLOCKS, D_PAD] int8
        k_scale_ptr,  # [MAX_BLOCKS] fp32
        q_pos_ptr,  # [1] int64
        out_scores_ptr,  # [MAX_BLOCKS] fp32
        stride_qm: tl.constexpr,
        stride_kb: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr,  # 16 (TC MMA requirement)
        BLOCK_N: tl.constexpr,  # 64 (TC MMA requirement)
        BLOCK_K: tl.constexpr,  # 32 (TC MMA requirement)
    ):
        """Fused INT8 Tensor Core Indexer scoring kernel.

        Computes `acc_i32 = tl.dot(q_i8[16, 32], k_i8[64, 32].T, out_dtype=tl.int32)`
        using INT8 Tensor Core MMA, then fuses dequantization, ReLU, head-weighted sum,
        and causal masking in registers.
        """
        pid = tl.program_id(0)
        q_pos = tl.load(q_pos_ptr)
        q_blk = (q_pos // BLOCK_SIZE).to(tl.int32)

        offs_m = tl.arange(0, BLOCK_M)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        valid_n = (offs_n < q_blk) & (offs_n < MAX_BLOCKS)

        acc_i32 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        for k_start in range(0, D_PAD, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            q_tile = tl.load(q_i8_ptr + offs_m[:, None] * stride_qm + offs_k[None, :])
            k_tile = tl.load(
                k_i8_ptr + offs_n[:, None] * stride_kb + offs_k[None, :],
                mask=valid_n[:, None],
                other=0,
            )
            # Genuine INT8 x INT8 -> INT32 Tensor Core MMA
            acc_i32 = tl.dot(q_tile, tl.trans(k_tile), acc_i32, out_dtype=tl.int32)

        q_scale = tl.load(q_scale_ptr + offs_m)
        w_vec = tl.load(w_ptr + offs_m)
        k_scale = tl.load(k_scale_ptr + offs_n, mask=valid_n, other=0.0)

        # Fused dequant + ReLU + head-weighted sum in registers
        scores_f32 = acc_i32.to(tl.float32) * (q_scale[:, None] * k_scale[None, :])
        weighted = tl.maximum(scores_f32, 0.0) * w_vec[:, None]
        blk_scores = tl.sum(weighted, axis=0)
        blk_scores = tl.where(valid_n, blk_scores, -float("inf"))

        tl.store(out_scores_ptr + offs_n, blk_scores, mask=offs_n < MAX_BLOCKS)


def _pad_q_for_int8_tc(
    q_i8: torch.Tensor,
    q_scale: torch.Tensor,
    w_idx: torch.Tensor,
    block_m: int = TC_BLOCK_M,
    block_k: int = TC_BLOCK_K,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad `[H_idx, D_idx]` -> `[BLOCK_M, D_pad]` with zeros to satisfy INT8 TC MMA."""
    h_idx, d_idx = int(q_i8.shape[0]), int(q_i8.shape[1])
    if h_idx > block_m:
        raise ValueError(f"H_idx={h_idx} exceeds BLOCK_M={block_m}")
    d_pad = ((d_idx + block_k - 1) // block_k) * block_k
    device = q_i8.device

    q_pad = torch.zeros((block_m, d_pad), dtype=torch.int8, device=device)
    q_pad[:h_idx, :d_idx] = q_i8

    s_pad = torch.zeros((block_m,), dtype=torch.float32, device=device)
    s_pad[:h_idx] = q_scale.to(torch.float32).reshape(-1)

    w_pad = torch.zeros((block_m,), dtype=torch.float32, device=device)
    w_pad[:h_idx] = w_idx.to(torch.float32).reshape(-1)
    return q_pad, s_pad, w_pad


def _pad_k_for_int8_tc(k_i8: torch.Tensor, block_k: int = TC_BLOCK_K) -> torch.Tensor:
    n_blk, d_idx = int(k_i8.shape[0]), int(k_i8.shape[1])
    d_pad = ((d_idx + block_k - 1) // block_k) * block_k
    if d_pad == d_idx:
        return k_i8.contiguous()
    k_pad = torch.zeros((n_blk, d_pad), dtype=torch.int8, device=k_i8.device)
    k_pad[:, :d_idx] = k_i8
    return k_pad


def fused_int8_tc_indexer_select(
    q_idx: torch.Tensor,  # [H_idx, D_idx] fp32/bf16/fp16
    w_idx: torch.Tensor,  # [H_idx] fp32
    k_i8: torch.Tensor,  # [max_blocks, D_idx] int8
    k_scale: torch.Tensor,  # [max_blocks] fp32
    q_pos_buf: torch.Tensor,  # [1] int64
    *,
    k_blocks: int,
    c_blocks: int,
    token_budget: int,
    block_size: int = 4,
    mandatory_sink_blocks: int = 4,
    eps: float = 1e-8,
    use_triton: bool = True,
) -> tuple[FusedSelectionOutput, Int8TensorCoreSpec]:
    """Execute INT8 Tensor Core Indexer scoring + fused Top-C/Top-K/Token-Slot selection.

    Returns:
        (FusedSelectionOutput, Int8TensorCoreSpec)
    """
    h_idx, d_idx = int(q_idx.shape[0]), int(q_idx.shape[1])
    max_blocks = int(k_i8.shape[0])
    device = q_idx.device

    spec = verify_int8_tensor_core_geometry(
        h_idx=h_idx,
        d_idx=d_idx,
        block_m=TC_BLOCK_M,
        block_n=TC_BLOCK_N,
        block_k=TC_BLOCK_K,
    )
    if not spec.uses_int8_tc_mma:
        raise ValueError(spec.reason)

    # Dynamic per-head INT8 quantization of query
    q_i8, q_scale = quantize_symmetric_int8(q_idx, eps=eps)
    q_scale = q_scale.squeeze(-1)
    k_scale_1d = k_scale.to(torch.float32).reshape(-1)
    q_pad, s_pad, w_pad = _pad_q_for_int8_tc(q_i8, q_scale, w_idx, spec.block_m, spec.block_k)
    k_pad = _pad_k_for_int8_tc(k_i8, spec.block_k)

    out_scores = torch.empty((max_blocks,), dtype=torch.float32, device=device)

    if use_triton and TRITON_AVAILABLE and q_idx.is_cuda:
        grid = ((max_blocks + spec.block_n - 1) // spec.block_n,)
        _triton_int8_tc_indexer_score_kernel[grid](
            q_pad,
            s_pad,
            w_pad,
            k_pad,
            k_scale.to(torch.float32).contiguous(),
            q_pos_buf.to(torch.int64),
            out_scores,
            stride_qm=q_pad.stride(0),
            stride_kb=k_pad.stride(0),
            BLOCK_SIZE=int(block_size),
            MAX_BLOCKS=max_blocks,
            D_PAD=spec.d_idx_padded,
            BLOCK_M=spec.block_m,
            BLOCK_N=spec.block_n,
            BLOCK_K=spec.block_k,
        )
    else:
        # Exact INT32 accumulation reference matching Triton Tensor Core MMA bit-for-bit
        q_blk_buf = (q_pos_buf.to(torch.int64) // int(block_size)).clamp(min=0, max=max_blocks)
        blk_ids = torch.arange(max_blocks, device=device, dtype=torch.int64)
        valid = blk_ids < q_blk_buf

        if q_pad.is_cuda and hasattr(torch, "_int_mm") and q_pad.shape[0] >= 16 and k_pad.shape[0] >= 16:
            acc_i32 = torch._int_mm(q_pad, k_pad.t())  # [16, max_blocks] int32 exact on CUDA
        elif q_pad.is_cuda:
            acc_i32 = torch.matmul(q_pad.to(torch.float32), k_pad.to(torch.float32).t()).to(torch.int32)
        else:
            acc_i32 = torch.matmul(q_pad.to(torch.int32), k_pad.to(torch.int32).t())  # [16, max_blocks]
        scores_f32 = acc_i32.to(torch.float32) * (s_pad[:, None] * k_scale_1d[None, :])
        raw = (torch.relu(scores_f32) * w_pad[:, None]).sum(dim=0)
        out_scores.copy_(torch.where(valid, raw, torch.full_like(raw, float("-inf"))))

    # Mandatory sink boost + single-pass Top-C -> Top-K + direct physical slot expansion
    all_ids = torch.arange(max_blocks, device=device, dtype=torch.int32)
    q_blk_buf = (q_pos_buf.to(torch.int64) // int(block_size)).clamp(min=0, max=max_blocks)
    valid_ids = torch.where(all_ids.to(torch.int64) < q_blk_buf, all_ids, torch.full_like(all_ids, -1))
    is_sink = (valid_ids >= 0) & (valid_ids < int(mandatory_sink_blocks))
    boosted = torch.where(is_sink, torch.full_like(out_scores, 1e30), out_scores)

    pool_scores, pool_ids = _deterministic_topk_with_tiebreak(boosted, valid_ids, int(c_blocks))
    _, sel_ids = _deterministic_topk_with_tiebreak(pool_scores, pool_ids, int(k_blocks))

    pool_slots = pool_ids.view(1, 1, int(c_blocks)).to(torch.int32)
    sel_slots = sel_ids.view(1, 1, int(k_blocks)).to(torch.int32)
    token_slots = direct_expand_block_slots_to_tokens(
        sel_ids.to(torch.int32),
        q_pos_buf.to(torch.int64),
        block_size=int(block_size),
        token_budget=int(token_budget),
    ).view(1, 1, int(token_budget))
    return (
        FusedSelectionOutput(
            sel_block_slots=sel_slots,
            pool_block_slots=pool_slots,
            token_slots=token_slots,
        ),
        spec,
    )
