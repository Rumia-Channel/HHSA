"""Step 2 (Phase 8C): INT8 Tensor Core Indexer & Common Fused Selection Kernel.

Tensor Core MMA contract (Hopper / Ada / Ampere):
  - `mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32` requires:
      * Operand A (`q_i8`) and Operand B (`k_i8`) in `tl.int8`
      * Accumulator in `tl.int32` (`out_dtype=tl.int32`)
      * Tile dimensions `BLOCK_M >= 16` (multiple of 16), `BLOCK_N >= 16` (multiple of 16),
        `BLOCK_K >= 32` (multiple of 32).
  - `StaticPrePaddedInt8KeyCache` pre-pads K to `D_pad` once at prefill/append time and holds
    fixed-address Q/selection staging buffers so Decode incurs zero runtime padding or allocation.
  - Fused `_triton_int8_tc_score_and_pack_kernel` fuses INT8 TC MMA + dequant + ReLU +
    head-weighted sum + causal mask + mandatory sink boost + monotonic int64 packing in one pass,
    then delegates to `common_fused_selection_from_packed` (shared with Super-Block search) with
    an explicit distinction between `selection_mode="exact"` and `"approx_hierarchical"`.
  - `audit_int8_indexer_parity` individually audits raw INT32 dot products, FP32 dequantization,
    causal masking, sink protection, and tie-breaking without assuming a single root cause.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from hhsa.core.int8_indexer import quantize_symmetric_int8
from hhsa.kernels.triton_fused_selection import (
    CommonSelectionWorkspace,
    FusedSelectionOutput,
    SelectionMode,
    _SINK_BOOST_PACKED,
    allocate_common_selection_workspace,
    common_fused_selection_from_packed,
    pack_scores_and_ids,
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
    "StaticPrePaddedInt8KeyCache",
    "verify_int8_tensor_core_geometry",
    "exact_int32_matmul_ref",
    "fused_int8_tc_indexer_select",
    "audit_int8_indexer_parity",
]

# Guaranteed INT8 Tensor Core MMA tile geometry (multiples of 16, 16, 32)
TC_BLOCK_M: int = 16
TC_BLOCK_N: int = 64
TC_BLOCK_K: int = 32


@dataclass(frozen=True)
class Int8TensorCoreSpec:
    """Verified INT8 Tensor Core MMA tile specification + runtime dispatch record."""

    block_m: int
    block_n: int
    block_k: int
    h_idx_actual: int
    d_idx_padded: int
    uses_int8_tc_mma: bool
    reason: str
    used_triton_kernel: bool = False
    fallback_reason: str | None = None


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


def exact_int32_matmul_ref(q_i8_pad: torch.Tensor, k_i8_pad: torch.Tensor) -> torch.Tensor:
    """Mathematically exact INT8 x INT8 -> INT32 matrix multiply on both CPU and CUDA.

    On CPU uses native `int32` matmul. On CUDA uses `float64` (53-bit exact integer mantissa,
    immune to TF32 and exact for `|sum| <= 127*127*D < 2^53`) then casts to `int32`.
    """
    if q_i8_pad.is_cuda:
        return torch.matmul(q_i8_pad.to(torch.float64), k_i8_pad.to(torch.float64).t()).to(torch.int32)
    return torch.matmul(q_i8_pad.to(torch.int32), k_i8_pad.to(torch.int32).t())


class StaticPrePaddedInt8KeyCache:
    """Static pre-padded INT8 Indexer Key Cache + fixed-address Q/Selection staging buffers.

    Eliminates per-step K/Q padding allocations so INT8 TC Indexer runs inside CUDA Graph.
    """

    def __init__(
        self,
        *,
        max_blocks: int,
        h_idx: int,
        d_idx: int,
        token_budget: int,
        tile_size: int = 128,
        tile_m_local: int = 16,
        block_m: int = TC_BLOCK_M,
        block_k: int = TC_BLOCK_K,
        device: torch.device | str = "cpu",
    ) -> None:
        self.spec = verify_int8_tensor_core_geometry(
            h_idx=h_idx, d_idx=d_idx, block_m=block_m, block_n=TC_BLOCK_N, block_k=block_k
        )
        if not self.spec.uses_int8_tc_mma:
            raise ValueError(self.spec.reason)

        self.max_blocks = int(max_blocks)
        self.h_idx = int(h_idx)
        self.d_idx = int(d_idx)
        self.d_pad = self.spec.d_idx_padded
        self.device = torch.device(device)

        # Static pre-padded INT8 K cache (zero-padded in [d_idx:d_pad] once)
        self.k_i8_pad = torch.zeros((self.max_blocks, self.d_pad), dtype=torch.int8, device=self.device)
        self.k_scale = torch.ones((self.max_blocks,), dtype=torch.float32, device=self.device)

        # Static Q staging buffers (zero-padded in rows [h_idx:block_m] and cols [d_idx:d_pad])
        self.q_i8_pad = torch.zeros((self.spec.block_m, self.d_pad), dtype=torch.int8, device=self.device)
        self.q_scale_pad = torch.zeros((self.spec.block_m,), dtype=torch.float32, device=self.device)
        self.w_pad = torch.zeros((self.spec.block_m,), dtype=torch.float32, device=self.device)

        # Shared selection workspace (packed_buf + tile_packed_buf + token_slots_buf)
        self.workspace: CommonSelectionWorkspace = allocate_common_selection_workspace(
            max_candidates=self.max_blocks,
            token_budget=int(token_budget),
            tile_size=int(tile_size),
            tile_m_local=int(tile_m_local),
            device=self.device,
        )

    @torch.no_grad()
    def prefill_from_float(self, k_float: torch.Tensor, *, eps: float = 1e-8) -> None:
        """Quantize `[N, d_idx]` float/BF16 keys directly into static pre-padded INT8 cache."""
        n = int(k_float.shape[0])
        if n > self.max_blocks:
            raise ValueError(f"n={n} exceeds max_blocks={self.max_blocks}")
        k_i8, k_sc = quantize_symmetric_int8(k_float, eps=eps)
        self.prefill_from_quantized(k_i8, k_sc.squeeze(-1))

    @torch.no_grad()
    def prefill_from_quantized(self, k_i8: torch.Tensor, k_scale: torch.Tensor) -> None:
        """Copy pre-quantized `[N, d_idx]` INT8 keys + `[N]` scales into static padded buffer."""
        n = int(k_i8.shape[0])
        if n > self.max_blocks:
            raise ValueError(f"n={n} exceeds max_blocks={self.max_blocks}")
        self.k_i8_pad[:n, : self.d_idx].copy_(k_i8.to(torch.int8))
        if self.d_pad > self.d_idx:
            self.k_i8_pad[:n, self.d_idx :].zero_()
        self.k_scale[:n].copy_(k_scale.to(torch.float32).reshape(-1))

    @torch.no_grad()
    def reset(self) -> None:
        """Zero static INT8 cache and staging buffers in-place (preserving fixed data_ptr)."""
        self.k_i8_pad.zero_()
        self.k_scale.fill_(1.0)
        self.q_i8_pad.zero_()
        self.q_scale_pad.zero_()
        self.w_pad.zero_()

    @torch.no_grad()
    def update_slot_from_float_inplace(
        self,
        k_blk_buf: torch.Tensor,
        q_pos_buf: torch.Tensor,
        *,
        block_size: int = 4,
        eps: float = 1e-8,
    ) -> None:
        """Branchless, CUDA-Graph-safe O(1) quantization of slot `q_pos // block_size`.

        `k_blk_buf` has shape `[1, 1, max_blocks, d_idx]` (or `[max_blocks, d_idx]`).
        Writes strictly to `blk_idx = q_pos // block_size`, which is causally ineligible
        until the block completes (`(q_pos + 1) % block_size == 0`) and finalized by
        `StaticIndexerKVCache.decode_update_inplace` right before this call.
        """
        buf_2d = k_blk_buf.view(-1, self.d_idx)
        blk_idx = torch.div(
            q_pos_buf.reshape(1).to(torch.long), int(block_size), rounding_mode="floor"
        ).clamp(0, self.max_blocks - 1)
        row = buf_2d.index_select(0, blk_idx).to(torch.float32)  # [1, d_idx]
        amax = row.abs().amax(dim=-1, keepdim=True)
        sc = amax.clamp_min(float(eps)) / 127.0
        qi8 = torch.round(row / sc).clamp(-127.0, 127.0).to(torch.int8)
        self.k_i8_pad[:, : self.d_idx].index_copy_(0, blk_idx, qi8)
        self.k_scale.index_copy_(0, blk_idx, sc.view(1))

    @torch.no_grad()
    def update_slot_from_block_inplace(
        self,
        k_block: torch.Tensor,
        q_pos_buf: torch.Tensor,
        *,
        block_size: int = 4,
        eps: float = 1e-8,
    ) -> None:
        """Quantize currently returned `[1,Hkv,1,D]` block(s); no BF16 cache required.

        First KV head per slot is quantized in INT8 layouts whose key head count is
        one; multi-KV INT8 currently uses `update_slot_from_float_inplace` full
        source. This API exists for conditional no-BF16 Indexer paths and keeps
        all indexing branchless + CUDA-Graph-safe.
        """
        rows = k_block.view(-1, self.d_idx).to(torch.float32)
        if rows.numel() == 0: return
        row = rows[:1] if rows.shape[0] != self.max_blocks else rows.index_select(
            0,
            torch.div(q_pos_buf.reshape(1).to(torch.long), int(block_size), rounding_mode="floor").clamp(0, self.max_blocks - 1),
        )
        amax = row.abs().amax(dim=-1, keepdim=True); sc = amax.clamp_min(float(eps)) / 127.0
        qi8 = torch.round(row / sc).clamp(-127.0, 127.0).to(torch.int8)
        blk_idx = torch.div(q_pos_buf.reshape(1).to(torch.long), int(block_size), rounding_mode="floor").clamp(0, self.max_blocks - 1)
        self.k_i8_pad[:, : self.d_idx].index_copy_(0, blk_idx, qi8); self.k_scale.index_copy_(0, blk_idx, sc.view(1))

    @torch.no_grad()
    def stage_query_inplace(
        self, q_idx: torch.Tensor, w_idx: torch.Tensor, *, eps: float = 1e-8
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize `[H_idx, D_idx]` Q in-place into static padded buffers (0 dynamic alloc)."""
        q_i8, q_s = quantize_symmetric_int8(q_idx, eps=eps)
        self.q_i8_pad[: self.h_idx, : self.d_idx].copy_(q_i8)
        self.q_scale_pad[: self.h_idx].copy_(q_s.squeeze(-1).to(torch.float32))
        self.w_pad[: self.h_idx].copy_(w_idx.to(torch.float32).reshape(-1))
        return self.q_i8_pad, self.q_scale_pad, self.w_pad

    def data_ptrs(self) -> dict[str, int]:
        ptrs = {
            "k_i8_pad": int(self.k_i8_pad.data_ptr()),
            "k_scale": int(self.k_scale.data_ptr()),
            "q_i8_pad": int(self.q_i8_pad.data_ptr()),
            "q_scale_pad": int(self.q_scale_pad.data_ptr()),
            "w_pad": int(self.w_pad.data_ptr()),
        }
        ptrs.update(self.workspace.data_ptrs())
        return ptrs

    def bytes(self) -> int:
        own = (
            self.k_i8_pad.numel() * self.k_i8_pad.element_size()
            + self.k_scale.numel() * self.k_scale.element_size()
            + self.q_i8_pad.numel() * self.q_i8_pad.element_size()
            + self.q_scale_pad.numel() * self.q_scale_pad.element_size()
            + self.w_pad.numel() * self.w_pad.element_size()
        )
        return int(own + self.workspace.bytes())


if TRITON_AVAILABLE:

    @triton.jit
    def _triton_int8_tc_raw_i32_kernel(
        q_i8_ptr,  # [BLOCK_M, D_PAD] int8
        k_i8_ptr,  # [MAX_BLOCKS, D_PAD] int8
        out_i32_ptr,  # [BLOCK_M, MAX_BLOCKS] int32
        stride_qm: tl.constexpr,
        stride_kb: tl.constexpr,
        stride_om: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Diagnostic kernel: emits raw INT32 MMA accumulator `q_i8 @ k_i8.T` for exact audit."""
        pid = tl.program_id(0)
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        in_n = offs_n < MAX_BLOCKS

        acc_i32 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        for k_start in range(0, D_PAD, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            q_tile = tl.load(q_i8_ptr + offs_m[:, None] * stride_qm + offs_k[None, :])
            k_tile = tl.load(
                k_i8_ptr + offs_n[:, None] * stride_kb + offs_k[None, :],
                mask=in_n[:, None],
                other=0,
            )
            acc_i32 = tl.dot(q_tile, tl.trans(k_tile), acc_i32, out_dtype=tl.int32)

        tl.store(
            out_i32_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            acc_i32,
            mask=in_n[None, :],
        )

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
        """Fused INT8 Tensor Core Indexer scoring kernel emitting float32 block scores."""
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
            acc_i32 = tl.dot(q_tile, tl.trans(k_tile), acc_i32, out_dtype=tl.int32)

        q_scale = tl.load(q_scale_ptr + offs_m)
        w_vec = tl.load(w_ptr + offs_m)
        k_scale = tl.load(k_scale_ptr + offs_n, mask=valid_n, other=0.0)

        scores_f32 = acc_i32.to(tl.float32) * (q_scale[:, None] * k_scale[None, :])
        weighted = tl.maximum(scores_f32, 0.0) * w_vec[:, None]
        blk_scores = tl.sum(weighted, axis=0)
        blk_scores = tl.where(valid_n, blk_scores, -float("inf"))

        tl.store(out_scores_ptr + offs_n, blk_scores, mask=offs_n < MAX_BLOCKS)

    @triton.jit
    def _triton_int8_tc_score_and_pack_kernel(
        q_i8_ptr,  # [BLOCK_M, D_PAD] int8
        q_scale_ptr,  # [BLOCK_M] fp32
        w_ptr,  # [BLOCK_M] fp32
        k_i8_ptr,  # [MAX_BLOCKS, D_PAD] int8 (pre-padded static cache)
        k_scale_ptr,  # [MAX_BLOCKS] fp32
        q_pos_ptr,  # [1] int64
        out_packed_ptr,  # [MAX_BLOCKS] int64
        stride_qm: tl.constexpr,
        stride_kb: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
        MANDATORY_SINK_BLOCKS: tl.constexpr,
        D_PAD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused INT8 TC MMA + dequant + ReLU + head-sum + causal mask + sink boost + int64 pack."""
        pid = tl.program_id(0)
        q_pos = tl.load(q_pos_ptr)
        q_blk = (q_pos // BLOCK_SIZE).to(tl.int64)

        offs_m = tl.arange(0, BLOCK_M)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        in_bounds = offs_n < MAX_BLOCKS
        valid_n = in_bounds & (offs_n < q_blk)

        acc_i32 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        for k_start in range(0, D_PAD, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            q_tile = tl.load(q_i8_ptr + offs_m[:, None] * stride_qm + offs_k[None, :])
            k_tile = tl.load(
                k_i8_ptr + offs_n[:, None] * stride_kb + offs_k[None, :],
                mask=valid_n[:, None],
                other=0,
            )
            acc_i32 = tl.dot(q_tile, tl.trans(k_tile), acc_i32, out_dtype=tl.int32)

        q_scale = tl.load(q_scale_ptr + offs_m)
        w_vec = tl.load(w_ptr + offs_m)
        k_scale = tl.load(k_scale_ptr + offs_n, mask=valid_n, other=0.0)

        scores_f32 = acc_i32.to(tl.float32) * (q_scale[:, None] * k_scale[None, :])
        weighted = tl.maximum(scores_f32, 0.0) * w_vec[:, None]
        blk_scores = tl.sum(weighted, axis=0)

        clean = tl.where(valid_n & (blk_scores == blk_scores), blk_scores, -float("inf"))
        bits = clean.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
        sign = (bits >> 31) & 1
        ordered = tl.where(sign == 0, bits ^ 0x80000000, (~bits) & 0xFFFFFFFF)
        inv_id = tl.where(valid_n, 0x7FFFFFFF - offs_n, 0)
        packed = ((ordered - 0x80000000) << 31) | inv_id

        if MANDATORY_SINK_BLOCKS > 0:
            is_sink = valid_n & (offs_n < MANDATORY_SINK_BLOCKS)
            sink_packed = (tl.cast(0x7F800000, tl.int64) << 31) | inv_id
            packed = tl.where(is_sink, sink_packed, packed)

        tl.store(out_packed_ptr + offs_n, packed, mask=in_bounds)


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
    k_i8: torch.Tensor | None,  # [max_blocks, D_idx] int8 (optional if pre_padded_cache provided)
    k_scale: torch.Tensor | None,  # [max_blocks] fp32 (optional if pre_padded_cache provided)
    q_pos_buf: torch.Tensor,  # [1] int64
    *,
    k_blocks: int,
    c_blocks: int,
    token_budget: int,
    block_size: int = 4,
    mandatory_sink_blocks: int = 4,
    selection_mode: SelectionMode = "exact",
    tile_size: int = 128,
    tile_m_local: int = 16,
    pre_padded_cache: StaticPrePaddedInt8KeyCache | None = None,
    workspace: CommonSelectionWorkspace | None = None,
    eps: float = 1e-8,
    use_triton: bool = True,
    topk_mode: str = "torch_topk",
    radix_workspace: Any = None,
) -> tuple[FusedSelectionOutput, Int8TensorCoreSpec]:
    """Execute INT8 TC Indexer scoring + common fused Top-C/Top-K/Token-Slot selection.

    Explicitly separates:
      - `selection_mode="exact"`: Global exact Top-C -> Top-K selection.
      - `selection_mode="approx_hierarchical"`: Tile-local Top-M + hierarchical merge.
    When `pre_padded_cache` is provided, performs ZERO dynamic K/Q padding allocations.
    """
    device = q_idx.device
    if pre_padded_cache is not None:
        spec = pre_padded_cache.spec
        max_blocks = pre_padded_cache.max_blocks
        q_pad, s_pad, w_pad = pre_padded_cache.stage_query_inplace(q_idx, w_idx, eps=eps)
        k_pad = pre_padded_cache.k_i8_pad
        k_scale_1d = pre_padded_cache.k_scale
        ws = workspace if workspace is not None else pre_padded_cache.workspace
    else:
        if k_i8 is None or k_scale is None:
            raise ValueError("k_i8 and k_scale must be provided when pre_padded_cache is None")
        h_idx, d_idx = int(q_idx.shape[0]), int(q_idx.shape[1])
        max_blocks = int(k_i8.shape[0])
        spec = verify_int8_tensor_core_geometry(
            h_idx=h_idx, d_idx=d_idx, block_m=TC_BLOCK_M, block_n=TC_BLOCK_N, block_k=TC_BLOCK_K
        )
        if not spec.uses_int8_tc_mma:
            raise ValueError(spec.reason)
        q_i8, q_scale = quantize_symmetric_int8(q_idx, eps=eps)
        q_pad, s_pad, w_pad = _pad_q_for_int8_tc(q_i8, q_scale.squeeze(-1), w_idx, spec.block_m, spec.block_k)
        k_pad = _pad_k_for_int8_tc(k_i8, spec.block_k)
        k_scale_1d = k_scale.to(torch.float32).reshape(-1).contiguous()
        ws = workspace

    packed_buf = (
        ws.packed_buf[:max_blocks]
        if (ws is not None and int(ws.packed_buf.numel()) >= max_blocks)
        else torch.empty((max_blocks,), dtype=torch.int64, device=device)
    )

    if use_triton and TRITON_AVAILABLE and q_idx.is_cuda:
        used_triton_kernel = True
        fallback_reason = None
        grid = ((max_blocks + spec.block_n - 1) // spec.block_n,)
        _triton_int8_tc_score_and_pack_kernel[grid](
            q_pad,
            s_pad,
            w_pad,
            k_pad,
            k_scale_1d,
            q_pos_buf.to(torch.int64),
            packed_buf,
            stride_qm=q_pad.stride(0),
            stride_kb=k_pad.stride(0),
            BLOCK_SIZE=int(block_size),
            MAX_BLOCKS=max_blocks,
            MANDATORY_SINK_BLOCKS=int(mandatory_sink_blocks),
            D_PAD=spec.d_idx_padded,
            BLOCK_M=spec.block_m,
            BLOCK_N=spec.block_n,
            BLOCK_K=spec.block_k,
        )
    else:
        used_triton_kernel = False
        fallback_reason = (
            "use_triton=False"
            if not use_triton
            else ("triton_unavailable" if not TRITON_AVAILABLE else "non_cuda_device")
        )
        q_blk_buf = (q_pos_buf.to(torch.int64) // int(block_size)).clamp(min=0, max=max_blocks)
        blk_ids = torch.arange(max_blocks, device=device, dtype=torch.int64)
        valid = blk_ids < q_blk_buf

        acc_i32 = exact_int32_matmul_ref(q_pad, k_pad)  # [BLOCK_M, max_blocks] exact int32
        scores_f32 = acc_i32.to(torch.float32) * (s_pad[:, None] * k_scale_1d[None, :])
        raw = (torch.relu(scores_f32) * w_pad[:, None]).sum(dim=0)
        causal_scores = torch.where(valid, raw, torch.full_like(raw, float("-inf")))
        valid_ids = torch.where(valid, blk_ids.to(torch.int32), torch.full((max_blocks,), -1, dtype=torch.int32, device=device))
        pack_scores_and_ids(
            causal_scores,
            valid_ids,
            mandatory_sink_blocks=int(mandatory_sink_blocks),
            out_packed=packed_buf,
        )

    if str(topk_mode) != "torch_topk":
        from hhsa.kernels.triton_exact_topk import r26_select_from_packed

        tok_buf = (
            ws.token_slots_buf[: int(token_budget)]
            if (ws is not None and int(ws.token_slots_buf.numel()) >= int(token_budget))
            else None
        )
        out = r26_select_from_packed(
            packed_buf,
            q_pos_buf.to(torch.int64),
            k_blks=int(k_blocks),
            c_blks=int(c_blocks),
            token_budget=int(token_budget),
            block_size=int(block_size),
            topk_mode=topk_mode,  # type: ignore[arg-type]
            radix_workspace=radix_workspace,
            token_buf=tok_buf,
        )
    else:
        out = common_fused_selection_from_packed(
            packed_buf,
            q_pos_buf.to(torch.int64),
            k_blks=int(k_blocks),
            c_blks=int(c_blocks),
            token_budget=int(token_budget),
            block_size=int(block_size),
            selection_mode=selection_mode,
            tile_size=int(tile_size),
            tile_m_local=int(tile_m_local),
            mandatory_sink_blocks=int(mandatory_sink_blocks),
            workspace=ws,
            use_triton=use_triton,
        )
    runtime_spec = Int8TensorCoreSpec(
        block_m=spec.block_m,
        block_n=spec.block_n,
        block_k=spec.block_k,
        h_idx_actual=spec.h_idx_actual,
        d_idx_padded=spec.d_idx_padded,
        uses_int8_tc_mma=spec.uses_int8_tc_mma,
        reason=spec.reason,
        used_triton_kernel=used_triton_kernel,
        fallback_reason=fallback_reason,
    )
    return out, runtime_spec


@torch.no_grad()
def audit_int8_indexer_parity(
    q_idx: torch.Tensor,
    w_idx: torch.Tensor,
    k_i8: torch.Tensor,
    k_scale: torch.Tensor,
    q_pos_buf: torch.Tensor,
    *,
    k_blocks: int,
    c_blocks: int,
    token_budget: int,
    block_size: int = 4,
    mandatory_sink_blocks: int = 4,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Stage-by-stage forensic audit of INT8 Indexer parity without pre-assuming root cause.

    Individually audits:
      1. Raw INT32 dot product: Triton INT8 TC MMA vs Exact INT32 reference (and separately
         vs default FP32 matmul to empirically test whether TF32 contributed).
      2. Dequantization + ReLU + head-sum FP32 scores: max abs diff & ULP diff.
      3. Causal mask agreement: exact count of finite vs -inf mismatches.
      4. Sink protection: verifies all valid sink blocks occupy ranks 0..sink_n-1 with 0 dupes.
      5. Tie-break & Top-K/Top-C boundary: counts exact score ties, boundary margin, and
         classifies any Top-K mismatches as raw_i32_diff vs fp32_dequant_diff vs tie_break_diff.
    """
    device = q_idx.device
    h_idx, d_idx = int(q_idx.shape[0]), int(q_idx.shape[1])
    max_blocks = int(k_i8.shape[0])
    spec = verify_int8_tensor_core_geometry(h_idx=h_idx, d_idx=d_idx)

    q_i8, q_s = quantize_symmetric_int8(q_idx, eps=eps)
    q_pad, s_pad, w_pad = _pad_q_for_int8_tc(q_i8, q_s.squeeze(-1), w_idx, spec.block_m, spec.block_k)
    k_pad = _pad_k_for_int8_tc(k_i8, spec.block_k)
    k_scale_1d = k_scale.to(torch.float32).reshape(-1).contiguous()

    # 1) Exact INT32 reference raw dot product
    ref_raw_i32 = exact_int32_matmul_ref(q_pad, k_pad)  # [BLOCK_M, max_blocks]

    # Also measure default FP32 matmul vs exact INT32 (empirical TF32 check without assuming)
    fp32_mm_i32 = torch.matmul(q_pad.to(torch.float32), k_pad.to(torch.float32).t()).to(torch.int32)
    fp32_mm_diff = (fp32_mm_i32[:h_idx] - ref_raw_i32[:h_idx]).abs()

    # Triton raw INT32 & Triton FP32 scores (on CUDA) or exact CPU reference
    triton_ran = bool(TRITON_AVAILABLE and q_idx.is_cuda)
    if triton_ran:
        grid = ((max_blocks + spec.block_n - 1) // spec.block_n,)
        tri_raw_i32 = torch.empty((spec.block_m, max_blocks), dtype=torch.int32, device=device)
        _triton_int8_tc_raw_i32_kernel[grid](
            q_pad,
            k_pad,
            tri_raw_i32,
            stride_qm=q_pad.stride(0),
            stride_kb=k_pad.stride(0),
            stride_om=tri_raw_i32.stride(0),
            MAX_BLOCKS=max_blocks,
            D_PAD=spec.d_idx_padded,
            BLOCK_M=spec.block_m,
            BLOCK_N=spec.block_n,
            BLOCK_K=spec.block_k,
        )
        tri_scores = torch.empty((max_blocks,), dtype=torch.float32, device=device)
        _triton_int8_tc_indexer_score_kernel[grid](
            q_pad,
            s_pad,
            w_pad,
            k_pad,
            k_scale_1d,
            q_pos_buf.to(torch.int64),
            tri_scores,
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
        tri_raw_i32 = ref_raw_i32.clone()
        q_blk_val = (q_pos_buf.to(torch.int64) // int(block_size)).clamp(min=0, max=max_blocks)
        blk_ids = torch.arange(max_blocks, device=device, dtype=torch.int64)
        valid_c = blk_ids < q_blk_val
        s_tmp = tri_raw_i32.to(torch.float32) * (s_pad[:, None] * k_scale_1d[None, :])
        tri_scores = torch.where(valid_c, (torch.relu(s_tmp) * w_pad[:, None]).sum(dim=0), torch.full((max_blocks,), float("-inf"), device=device))

    raw_i32_diff = (tri_raw_i32[:h_idx] - ref_raw_i32[:h_idx]).abs()

    # 2) Exact INT32 -> FP32 dequantization + ReLU + head-weighted sum + causal mask
    q_blk_val = (q_pos_buf.to(torch.int64) // int(block_size)).clamp(min=0, max=max_blocks)
    blk_ids = torch.arange(max_blocks, device=device, dtype=torch.int64)
    valid_mask = blk_ids < q_blk_val
    ref_s_mat = ref_raw_i32.to(torch.float32) * (s_pad[:, None] * k_scale_1d[None, :])
    ref_raw_scores = (torch.relu(ref_s_mat) * w_pad[:, None]).sum(dim=0)
    ref_scores = torch.where(valid_mask, ref_raw_scores, torch.full_like(ref_raw_scores, float("-inf")))

    # 3) Causal mask audit
    tri_finite = torch.isfinite(tri_scores)
    ref_finite = torch.isfinite(ref_scores)
    mask_mismatch_count = int((tri_finite != ref_finite).sum().item())

    # FP32 dequant diff on mutually finite entries
    both_fin = tri_finite & ref_finite
    if both_fin.any():
        abs_diff_f32 = (tri_scores[both_fin] - ref_scores[both_fin]).abs()
        max_abs_diff_f32 = float(abs_diff_f32.max().item())
        num_nonzero_f32_diff = int((abs_diff_f32 > 0.0).sum().item())
        tri_bits = tri_scores[both_fin].view(torch.int32).to(torch.int64)
        ref_bits = ref_scores[both_fin].view(torch.int32).to(torch.int64)
        max_ulp_diff = int((tri_bits - ref_bits).abs().max().item())
    else:
        max_abs_diff_f32 = 0.0
        num_nonzero_f32_diff = 0
        max_ulp_diff = 0

    # 4) Full selection comparison (Exact mode) + Sink protection + Tie-break audit
    out_tri, _ = fused_int8_tc_indexer_select(
        q_idx, w_idx, k_i8, k_scale, q_pos_buf,
        k_blocks=k_blocks, c_blocks=c_blocks, token_budget=token_budget,
        block_size=block_size, mandatory_sink_blocks=mandatory_sink_blocks,
        selection_mode="exact", eps=eps, use_triton=triton_ran,
    )
    out_ref, _ = fused_int8_tc_indexer_select(
        q_idx, w_idx, k_i8, k_scale, q_pos_buf,
        k_blocks=k_blocks, c_blocks=c_blocks, token_budget=token_budget,
        block_size=block_size, mandatory_sink_blocks=mandatory_sink_blocks,
        selection_mode="exact", eps=eps, use_triton=False,
    )

    tri_sel = out_tri.sel_block_slots.flatten()
    ref_sel = out_ref.sel_block_slots.flatten()
    tri_pool = out_tri.pool_block_slots.flatten()
    ref_pool = out_ref.pool_block_slots.flatten()

    n_valid_blocks = int(valid_mask.sum().item())
    expected_sinks = list(range(min(int(mandatory_sink_blocks), n_valid_blocks, int(k_blocks))))
    tri_sinks_ok = (tri_sel[: len(expected_sinks)].tolist() == expected_sinks) and (
        len(set(tri_sel[tri_sel >= 0].tolist())) == int((tri_sel >= 0).sum().item())
    )
    ref_sinks_ok = (ref_sel[: len(expected_sinks)].tolist() == expected_sinks) and (
        len(set(ref_sel[ref_sel >= 0].tolist())) == int((ref_sel >= 0).sum().item())
    )

    # 5) Tie-break & mismatch root-cause classification
    valid_ref_scores = ref_scores[ref_finite]
    unique_count = int(torch.unique(valid_ref_scores).numel())
    num_ties_in_valid = int(valid_ref_scores.numel()) - unique_count

    mismatch_positions = torch.nonzero(tri_sel != ref_sel, as_tuple=False).flatten()
    num_rank_mismatches = int(mismatch_positions.numel())
    mismatch_breakdown = {"raw_i32_diff": 0, "fp32_dequant_diff": 0, "tie_break_only": 0}
    for pos_t in mismatch_positions[:64]:
        p = int(pos_t.item())
        tid = int(tri_sel[p].item())
        rid = int(ref_sel[p].item())
        if tid >= 0 and rid >= 0:
            i32_d = int(raw_i32_diff[:, tid].max().item()) + int(raw_i32_diff[:, rid].max().item())
            if i32_d > 0:
                mismatch_breakdown["raw_i32_diff"] += 1
            elif float((tri_scores[tid] - ref_scores[tid]).abs().item()) > 0.0 or float((tri_scores[rid] - ref_scores[rid]).abs().item()) > 0.0:
                mismatch_breakdown["fp32_dequant_diff"] += 1
            else:
                mismatch_breakdown["tie_break_only"] += 1

    topk_set_overlap = len(set(tri_sel.tolist()) & set(ref_sel.tolist())) / max(1, int(k_blocks))
    topc_set_overlap = len(set(tri_pool.tolist()) & set(ref_pool.tolist())) / max(1, int(c_blocks))

    return {
        "triton_executed": triton_ran,
        "raw_i32_audit": {
            "triton_vs_exact_i32_max_abs_diff": int(raw_i32_diff.max().item()),
            "triton_vs_exact_i32_mismatched_entries": int((raw_i32_diff > 0).sum().item()),
            "cuda_default_fp32_matmul_vs_exact_i32_max_abs_diff": int(fp32_mm_diff.max().item()),
            "cuda_default_fp32_matmul_vs_exact_i32_mismatched_entries": int((fp32_mm_diff > 0).sum().item()),
        },
        "dequant_f32_audit": {
            "max_abs_diff_f32": round(max_abs_diff_f32, 8),
            "max_ulp_diff": max_ulp_diff,
            "num_nonzero_f32_diff": num_nonzero_f32_diff,
        },
        "causal_mask_audit": {
            "valid_block_count": n_valid_blocks,
            "mask_mismatch_count": mask_mismatch_count,
        },
        "sink_protection_audit": {
            "expected_sinks": expected_sinks,
            "triton_sinks_preserved_no_dupes": tri_sinks_ok,
            "ref_sinks_preserved_no_dupes": ref_sinks_ok,
        },
        "tie_break_and_selection_audit": {
            "num_score_ties_in_valid": num_ties_in_valid,
            "exact_topk_match": bool(torch.equal(tri_sel, ref_sel)),
            "exact_topc_match": bool(torch.equal(tri_pool, ref_pool)),
            "topk_set_overlap": round(topk_set_overlap, 6),
            "topc_set_overlap": round(topc_set_overlap, 6),
            "num_rank_mismatches": num_rank_mismatches,
            "mismatch_breakdown": mismatch_breakdown,
        },
    }
