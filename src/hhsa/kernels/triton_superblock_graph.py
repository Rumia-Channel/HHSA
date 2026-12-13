"""Step 1 (Phase 8C GPU Runtime): CUDA-Graph-safe Adaptive K/C + Super-Block 2-Stage Search.

Key guarantee:
  - Dynamic fallback from Super-Block 2-stage search to exact Full Scan happens
    100% on-device with ZERO host-device synchronization (no `.item()`, no Python
    `if tensor:` branches, no `.nonzero()`).
  - On CUDA, the Triton predicated scoring kernel uses a fixed static grid and
    checks the device-resident `fallback_flag_buf[0]` inside the kernel:
      * `fallback_flag == 0` (2-stage): CTAs beyond `num_twostage_tiles` exit
        immediately (real compute & HBM-read skip for unselected super-blocks).
      * `fallback_flag != 0` (Full Scan): all active micro-block tiles are scored.
  - Integrates seamlessly with model-agnostic `AdaptiveBudgetPolicy` and fixed-shape
    `StaticCandidateBuffer` for CUDA Graph capture/replay.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from hhsa.core.layer_adaptive_budget import AdaptiveBudgetPolicy, ResolvedAdaptiveBudgets
from hhsa.core.superblock_search import StaticSuperBlockCache, SuperBlockConfig
from hhsa.kernels.triton_fused_selection import (
    CommonSelectionWorkspace,
    SelectionMode,
    _NEG_INF_PACKED,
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
    "SuperBlockGraphOutput",
    "SuperBlockStaticGraphRuntime",
    "compute_device_fallback_flag",
    "predicated_superblock_or_fullscan_select",
]


@dataclass(frozen=True)
class SuperBlockGraphOutput:
    """Fixed-shape, zero-host-sync output for CUDA Graph capture/replay."""

    sel_block_slots: torch.Tensor  # [1, 1, K_blks] int32
    pool_block_slots: torch.Tensor  # [1, 1, C_blks] int32
    token_slots: torch.Tensor  # [1, 1, K_tokens] int32
    fallback_flag: torch.Tensor  # [1] int32 (0 = two-stage, 1 = full-scan)
    coarse_confidence: torch.Tensor  # [1] float32


if TRITON_AVAILABLE:

    @triton.jit
    def _triton_predicated_microblock_score_kernel(
        q_ptr,  # [H_idx, D_idx] fp16/bf16/fp32
        w_ptr,  # [H_idx] fp32
        k_blk_ptr,  # [max_blocks, D_idx] fp16/bf16/fp32
        selected_sb_ptr,  # [M_sb] int32
        fallback_flag_ptr,  # [1] int32 (0=two-stage, 1=fullscan)
        q_pos_ptr,  # [1] int64
        out_scores_ptr,  # [max_blocks] fp32
        out_ids_ptr,  # [max_blocks] int32
        stride_qh: tl.constexpr,
        stride_kb: tl.constexpr,
        H_IDX: tl.constexpr,
        D_IDX: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUPER_BLOCK_BLOCKS: tl.constexpr,
        M_SB: tl.constexpr,
        TILE_N: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
    ):
        """Predicated micro-block scorer with ZERO host sync.

        Launched with fixed grid `(cdiv(MAX_BLOCKS, TILE_N),)`.
        - When `fallback_flag == 0`: only the first `cdiv(M_SB * SUPER_BLOCK_BLOCKS, TILE_N)`
          CTAs execute; all remaining CTAs write `-inf` / `-1` (or exit if out of active
          staging range), actually skipping unselected super-blocks in hardware.
        - When `fallback_flag != 0`: scores all valid causal blocks `[0, q_blk)`.
        """
        pid = tl.program_id(0)
        fallback = tl.load(fallback_flag_ptr)
        q_pos = tl.load(q_pos_ptr)
        q_blk = (q_pos // BLOCK_SIZE).to(tl.int32)

        offs_t = pid * TILE_N + tl.arange(0, TILE_N)
        in_out = offs_t < MAX_BLOCKS

        if fallback == 0:
            twostage_cap = M_SB * SUPER_BLOCK_BLOCKS
            if pid * TILE_N >= twostage_cap:
                # Hardware early-exit for unused tiles in two-stage mode;
                # mark staging slots invalid without touching k_blk_ptr.
                tl.store(out_scores_ptr + offs_t, -float("inf"), mask=in_out)
                tl.store(out_ids_ptr + offs_t, -1, mask=in_out)
                return

            in_ts = offs_t < twostage_cap
            sb_slot = offs_t // SUPER_BLOCK_BLOCKS
            sb_rem = offs_t - sb_slot * SUPER_BLOCK_BLOCKS
            sb_id = tl.load(selected_sb_ptr + sb_slot, mask=in_ts, other=-1)
            blk_ids = tl.where(sb_id >= 0, sb_id * SUPER_BLOCK_BLOCKS + sb_rem, -1)
        else:
            blk_ids = tl.where(offs_t < q_blk, offs_t, -1)

        valid = (blk_ids >= 0) & (blk_ids < q_blk) & in_out
        safe_blk = tl.where(valid, blk_ids, 0)

        offs_d = tl.arange(0, D_IDX)
        k_tile = tl.load(
            k_blk_ptr + safe_blk[:, None] * stride_kb + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)

        acc = tl.zeros((TILE_N,), dtype=tl.float32)
        for h in range(0, H_IDX):
            qh = tl.load(q_ptr + h * stride_qh + offs_d).to(tl.float32)
            wh = tl.load(w_ptr + h).to(tl.float32)
            dot = tl.sum(k_tile * qh[None, :], axis=1)
            acc += wh * tl.maximum(dot, 0.0)

        scores = tl.where(valid, acc, -float("inf"))
        ids = tl.where(valid, blk_ids, -1)
        tl.store(out_scores_ptr + offs_t, scores, mask=in_out)
        tl.store(out_ids_ptr + offs_t, ids, mask=in_out)

    @triton.jit
    def _triton_predicated_microblock_score_and_pack_kernel(
        q_ptr,  # [H_idx, D_idx] fp16/bf16/fp32
        w_ptr,  # [H_idx] fp32
        k_blk_ptr,  # [max_blocks, D_idx] fp16/bf16/fp32
        selected_sb_ptr,  # [M_sb] int32
        fallback_flag_ptr,  # [1] int32 (0=two-stage, 1=fullscan)
        q_pos_ptr,  # [1] int64
        out_packed_ptr,  # [max_blocks] int64
        stride_qh: tl.constexpr,
        stride_kb: tl.constexpr,
        H_IDX: tl.constexpr,
        D_IDX: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUPER_BLOCK_BLOCKS: tl.constexpr,
        M_SB: tl.constexpr,
        MANDATORY_SINK_BLOCKS: tl.constexpr,
        TILE_N: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
        NEG_INF_PACKED: tl.constexpr,
    ):
        """Fused predicated micro-block scorer + int64 packer feeding the common Selection Kernel."""
        pid = tl.program_id(0)
        fallback = tl.load(fallback_flag_ptr)
        q_pos = tl.load(q_pos_ptr)
        q_blk = (q_pos // BLOCK_SIZE).to(tl.int64)

        offs_t = pid * TILE_N + tl.arange(0, TILE_N).to(tl.int64)
        in_out = offs_t < MAX_BLOCKS

        if fallback == 0:
            twostage_cap = M_SB * SUPER_BLOCK_BLOCKS
            if pid * TILE_N >= twostage_cap:
                tl.store(out_packed_ptr + offs_t, NEG_INF_PACKED, mask=in_out)
                return

            in_ts = offs_t < twostage_cap
            sb_slot = offs_t // SUPER_BLOCK_BLOCKS
            sb_rem = offs_t - sb_slot * SUPER_BLOCK_BLOCKS
            sb_id = tl.load(selected_sb_ptr + sb_slot, mask=in_ts, other=-1).to(tl.int64)
            blk_ids = tl.where(sb_id >= 0, sb_id * SUPER_BLOCK_BLOCKS + sb_rem, -1)
        else:
            blk_ids = tl.where(offs_t < q_blk, offs_t, -1)

        valid = (blk_ids >= 0) & (blk_ids < q_blk) & in_out
        safe_blk = tl.where(valid, blk_ids, 0)

        offs_d = tl.arange(0, D_IDX)
        k_tile = tl.load(
            k_blk_ptr + safe_blk[:, None] * stride_kb + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)

        acc = tl.zeros((TILE_N,), dtype=tl.float32)
        for h in range(0, H_IDX):
            qh = tl.load(q_ptr + h * stride_qh + offs_d).to(tl.float32)
            wh = tl.load(w_ptr + h).to(tl.float32)
            dot = tl.sum(k_tile * qh[None, :], axis=1)
            acc += wh * tl.maximum(dot, 0.0)

        clean = tl.where(valid & (acc == acc), acc, -float("inf"))
        bits = clean.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
        sign = (bits >> 31) & 1
        ordered = tl.where(sign == 0, bits ^ 0x80000000, (~bits) & 0xFFFFFFFF)
        inv_id = tl.where(valid, 0x7FFFFFFF - blk_ids, 0)
        packed = ((ordered - 0x80000000) << 31) | inv_id

        if MANDATORY_SINK_BLOCKS > 0:
            is_sink = valid & (blk_ids < MANDATORY_SINK_BLOCKS)
            sink_packed = (tl.cast(0x7F800000, tl.int64) << 31) | inv_id
            packed = tl.where(is_sink, sink_packed, packed)

        tl.store(out_packed_ptr + offs_t, packed, mask=in_out)


def compute_device_fallback_flag(
    coarse_scores: torch.Tensor,
    n_blocks_buf: torch.Tensor,
    n_sbs_buf: torch.Tensor,
    *,
    m_sb: int,
    min_blocks_for_twostage: int,
    confidence_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute top-M super-block IDs, coarse confidence, and fallback flag purely on device.

    ZERO `.item()`, ZERO Python `if` on tensor values, 100% CUDA-Graph capturable.

    Args:
        coarse_scores: `[max_sbs]` float32 scores (`-inf` for invalid super-blocks).
        n_blocks_buf: `[1]` int32/int64 tensor holding active causal block count.
        n_sbs_buf: `[1]` int32/int64 tensor holding active super-block count.
        m_sb: Number of coarse super-blocks to select.
        min_blocks_for_twostage: Minimum causal blocks to enable 2-stage search.
        confidence_threshold: Minimum normalized mean-separation confidence.

    Returns:
        (selected_sb_ids `[m_sb]` int32, fallback_flag `[1]` int32, confidence `[1]` float32)
    """
    device = coarse_scores.device
    max_sbs = int(coarse_scores.numel())
    k_sb = min(int(m_sb), max_sbs)

    # Mask out super-blocks beyond n_sbs_buf on device
    sb_idx = torch.arange(max_sbs, device=device, dtype=torch.int64)
    valid_sb = sb_idx < n_sbs_buf.to(torch.int64)
    masked_coarse = torch.where(
        valid_sb,
        coarse_scores.to(torch.float32),
        torch.full_like(coarse_scores, float("-inf"), dtype=torch.float32),
    )

    # Sort descending purely on device (fixed shape max_sbs)
    sorted_vals, sorted_ids = torch.sort(masked_coarse, descending=True)

    # Selected top-M super-blocks (padded with -1 if invalid)
    top_ids = sorted_ids[:k_sb].to(torch.int32)
    top_valid = torch.isfinite(sorted_vals[:k_sb])
    selected_sb_ids = torch.where(top_valid, top_ids, torch.full_like(top_ids, -1))
    if k_sb < m_sb:
        pad = torch.full((m_sb - k_sb,), -1, dtype=torch.int32, device=device)
        selected_sb_ids = torch.cat([selected_sb_ids, pad], dim=0)

    # Branchless normalized mean-separation confidence over valid super-blocks:
    # (mean(top m_sb) - mean(rest valid)) / (span + 1e-6)
    rank = torch.arange(max_sbs, device=device, dtype=torch.int64)
    finite_mask = torch.isfinite(sorted_vals)
    top_mask = finite_mask & (rank < k_sb)
    rest_mask = finite_mask & (rank >= k_sb)

    safe_vals = torch.where(finite_mask, sorted_vals, torch.zeros_like(sorted_vals))
    top_count = top_mask.to(torch.float32).sum().clamp_min(1.0)
    rest_count = rest_mask.to(torch.float32).sum().clamp_min(1.0)
    top_mean = (safe_vals * top_mask.to(torch.float32)).sum() / top_count
    rest_mean = (safe_vals * rest_mask.to(torch.float32)).sum() / rest_count

    max_val = sorted_vals[0]
    # Minimum among finite sorted values
    min_candidates = torch.where(finite_mask, sorted_vals, torch.full_like(sorted_vals, float("inf")))
    min_val = min_candidates.min()
    span = torch.where(
        torch.isfinite(max_val) & torch.isfinite(min_val),
        (max_val - min_val).clamp_min(0.0),
        torch.zeros((), dtype=torch.float32, device=device),
    )

    has_rest = rest_mask.any()
    confidence = torch.where(
        has_rest,
        (top_mean - rest_mean) / (span + 1e-6),
        torch.ones((), dtype=torch.float32, device=device),
    ).reshape(1)

    short_ctx = n_blocks_buf.to(torch.int64) < int(min_blocks_for_twostage)
    few_sbs = n_sbs_buf.to(torch.int64) <= int(m_sb)
    low_conf = confidence < float(confidence_threshold)
    fallback_flag = (short_ctx | few_sbs | low_conf).to(torch.int32).reshape(1)
    return selected_sb_ids, fallback_flag, confidence


def predicated_superblock_or_fullscan_select(
    q_idx: torch.Tensor,  # [H_idx, D_idx]
    w_idx: torch.Tensor,  # [H_idx]
    k_blk_buf: torch.Tensor,  # [max_blocks, D_idx]
    sb_k_buf: torch.Tensor,  # [max_sbs, D_idx]
    q_pos_buf: torch.Tensor,  # [1] int64
    *,
    config: SuperBlockConfig,
    k_blocks: int,
    c_blocks: int,
    token_budget: int,
    block_size: int = 4,
    mandatory_sink_blocks: int = 4,
    selection_mode: SelectionMode = "exact",
    tile_size: int = 128,
    tile_m_local: int = 16,
    selection_workspace: CommonSelectionWorkspace | None = None,
    out_scores_staging: torch.Tensor | None = None,
    out_ids_staging: torch.Tensor | None = None,
    use_triton: bool = True,
) -> SuperBlockGraphOutput:
    """Zero-host-sync predicated 2-stage Super-Block or Full-Scan selection.

    Shares `common_fused_selection_from_packed` with INT8 Tensor Core Indexer so both
    exact and approx_hierarchical (Tile-Local Top-M + Hierarchical Merge + Direct Slot
    Expansion) optimizations apply uniformly with zero host-device synchronization.
    """
    device = q_idx.device
    max_blocks = int(k_blk_buf.shape[0])
    max_sbs = int(sb_k_buf.shape[0])
    h_idx, d_idx = int(q_idx.shape[0]), int(q_idx.shape[1])

    q_blk_buf = (q_pos_buf.to(torch.int64) // int(block_size)).clamp(min=0, max=max_blocks)
    sb_size = int(config.super_block_size)
    n_sbs_buf = ((q_blk_buf + sb_size - 1) // sb_size).clamp(min=0, max=max_sbs)

    # Coarse Super-Block scoring (O(N_blk / sb_size) — tiny fixed shape)
    q_f32 = q_idx.to(torch.float32)
    w_f32 = w_idx.to(torch.float32)
    sb_dots = torch.matmul(q_f32, sb_k_buf.to(torch.float32).t())  # [H_idx, max_sbs]
    coarse_scores = (torch.relu(sb_dots) * w_f32[:, None]).sum(dim=0)  # [max_sbs]

    m_sb = max(
        2,
        int(math.ceil((int(c_blocks) / float(sb_size)) * float(config.coarse_top_m_multiplier))),
    )
    m_sb = min(m_sb, max_sbs)
    selected_sb_ids, fallback_flag, confidence = compute_device_fallback_flag(
        coarse_scores,
        q_blk_buf,
        n_sbs_buf,
        m_sb=m_sb,
        min_blocks_for_twostage=int(config.min_blocks_for_twostage),
        confidence_threshold=float(config.confidence_margin_threshold),
    )

    packed_buf = (
        selection_workspace.packed_buf[:max_blocks]
        if (selection_workspace is not None and int(selection_workspace.packed_buf.numel()) >= max_blocks)
        else torch.empty((max_blocks,), dtype=torch.int64, device=device)
    )

    if use_triton and TRITON_AVAILABLE and q_idx.is_cuda and (d_idx & (d_idx - 1)) == 0:
        tile_n = 64
        grid = ((max_blocks + tile_n - 1) // tile_n,)
        _triton_predicated_microblock_score_and_pack_kernel[grid](
            q_idx,
            w_f32,
            k_blk_buf,
            selected_sb_ids,
            fallback_flag,
            q_pos_buf.to(torch.int64),
            packed_buf,
            stride_qh=q_idx.stride(0),
            stride_kb=k_blk_buf.stride(0),
            H_IDX=h_idx,
            D_IDX=d_idx,
            BLOCK_SIZE=int(block_size),
            SUPER_BLOCK_BLOCKS=sb_size,
            M_SB=m_sb,
            MANDATORY_SINK_BLOCKS=int(mandatory_sink_blocks),
            TILE_N=tile_n,
            MAX_BLOCKS=max_blocks,
            NEG_INF_PACKED=_NEG_INF_PACKED,
        )
    else:
        # Branchless PyTorch reference (zero host sync!) matching Triton kernel semantics
        all_blk_ids = torch.arange(max_blocks, device=device, dtype=torch.int32)
        full_valid = all_blk_ids.to(torch.int64) < q_blk_buf

        ts_cap = min(max_blocks, m_sb * sb_size)
        ts_pos = torch.arange(max_blocks, device=device, dtype=torch.int64)
        in_ts = ts_pos < ts_cap
        sb_slot = (ts_pos // sb_size).clamp_max(m_sb - 1)
        sb_rem = (ts_pos % sb_size).to(torch.int32)
        sb_id = selected_sb_ids[sb_slot]
        ts_blk_ids = torch.where(
            in_ts & (sb_id >= 0),
            sb_id * sb_size + sb_rem,
            torch.full((max_blocks,), -1, dtype=torch.int32, device=device),
        )

        is_fallback = (fallback_flag != 0).expand(max_blocks)
        blk_ids = torch.where(is_fallback, torch.where(full_valid, all_blk_ids, -1), ts_blk_ids)
        valid = (blk_ids >= 0) & (blk_ids.to(torch.int64) < q_blk_buf)
        safe_blk = torch.where(valid, blk_ids.to(torch.int64), torch.zeros_like(blk_ids, dtype=torch.int64))

        gathered_k = k_blk_buf[safe_blk].to(torch.float32)  # [max_blocks, D_idx]
        dots = torch.matmul(q_f32, gathered_k.t())  # [H_idx, max_blocks]
        raw_scores = (torch.relu(dots) * w_f32[:, None]).sum(dim=0)
        cand_scores = torch.where(valid, raw_scores, torch.full_like(raw_scores, float("-inf")))
        cand_ids = torch.where(valid, blk_ids, torch.full_like(blk_ids, -1))
        if out_scores_staging is not None:
            out_scores_staging.copy_(cand_scores)
        if out_ids_staging is not None:
            out_ids_staging.copy_(cand_ids)
        pack_scores_and_ids(
            cand_scores,
            cand_ids,
            mandatory_sink_blocks=int(mandatory_sink_blocks),
            out_packed=packed_buf,
        )

    fused = common_fused_selection_from_packed(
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
        workspace=selection_workspace,
        use_triton=use_triton,
    )
    return SuperBlockGraphOutput(
        sel_block_slots=fused.sel_block_slots,
        pool_block_slots=fused.pool_block_slots,
        token_slots=fused.token_slots,
        fallback_flag=fallback_flag,
        coarse_confidence=confidence,
    )


class SuperBlockStaticGraphRuntime:
    """Integrates model-agnostic Adaptive K/C with CUDA-Graph-safe Super-Block 2-stage search."""

    def __init__(
        self,
        *,
        policy: AdaptiveBudgetPolicy,
        total_layers: int,
        leader_layers: list[int],
        leader_for_layer: dict[int, int],
        max_blocks: int,
        d_idx: int,
        sb_config: SuperBlockConfig | None = None,
        block_size: int = 4,
        max_token_budget: int = 4096,
        tile_size: int = 128,
        tile_m_local: int = 16,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.policy = policy
        self.total_layers = int(total_layers)
        self.leader_layers = sorted(set(int(x) for x in leader_layers))
        self.leader_for_layer = {int(k): int(v) for k, v in leader_for_layer.items()}
        self.max_blocks = int(max_blocks)
        self.d_idx = int(d_idx)
        self.sb_config = sb_config or SuperBlockConfig()
        self.block_size = int(block_size)
        self.tile_size = int(tile_size)
        self.tile_m_local = int(tile_m_local)
        self.device = torch.device(device)
        self.dtype = dtype

        # Pre-allocate fixed-address super-block cache & shared selection workspaces per leader
        self.sb_cache = StaticSuperBlockCache(
            active_layers=self.leader_layers,
            max_micro_blocks=self.max_blocks,
            super_block_size=self.sb_config.super_block_size,
            num_k_heads=1,
            head_dim=self.d_idx,
            dtype=self.dtype,
            device=self.device,
            pooling_mode=self.sb_config.pooling_mode,
        )
        self._scores_staging: dict[int, torch.Tensor] = {
            lid: torch.empty((self.max_blocks,), dtype=torch.float32, device=self.device)
            for lid in self.leader_layers
        }
        self._ids_staging: dict[int, torch.Tensor] = {
            lid: torch.empty((self.max_blocks,), dtype=torch.int32, device=self.device)
            for lid in self.leader_layers
        }
        self._selection_ws: dict[int, CommonSelectionWorkspace] = {
            lid: allocate_common_selection_workspace(
                max_candidates=self.max_blocks,
                token_budget=int(max_token_budget),
                tile_size=self.tile_size,
                tile_m_local=self.tile_m_local,
                device=self.device,
            )
            for lid in self.leader_layers
        }

    def prefill_superblocks(self, leader_layer: int, k_blk_buf: torch.Tensor, n_blocks: int) -> None:
        """Build static super-block keys from 2D `[max_blocks, d_idx]` micro-block keys."""
        self.sb_cache.prefill_from_micro_blocks(
            int(leader_layer), k_blk_buf.unsqueeze(0).unsqueeze(0), int(n_blocks)
        )

    def resolve_budgets(
        self,
        seq_len: int,
        *,
        explicit_k_overrides: dict[int, int] | None = None,
        explicit_c_overrides: dict[int, int] | None = None,
    ) -> ResolvedAdaptiveBudgets:
        all_layers = sorted(set(self.leader_layers) | set(self.leader_for_layer.keys()))
        follower_to_leader = {
            f: l for f, l in self.leader_for_layer.items() if f != l
        }
        return self.policy.resolve(
            full_attention_layers=all_layers,
            follower_to_leader=follower_to_leader,
            seq_len=seq_len,
            block_size=self.block_size,
            explicit_k_overrides=explicit_k_overrides,
            explicit_c_overrides=explicit_c_overrides,
        )

    def select_for_leader(
        self,
        *,
        leader_layer: int,
        resolved: ResolvedAdaptiveBudgets,
        q_idx: torch.Tensor,
        w_idx: torch.Tensor,
        k_blk_buf: torch.Tensor,
        q_pos_buf: torch.Tensor,
        mandatory_sink_blocks: int = 4,
        selection_mode: SelectionMode = "exact",
        use_triton: bool = True,
    ) -> SuperBlockGraphOutput:
        lid = int(leader_layer)
        k_tokens = int(resolved.k_per_layer[lid])
        c_tokens = int(resolved.c_per_leader[lid])
        k_blocks = max(1, k_tokens // self.block_size)
        c_blocks = max(k_blocks, c_tokens // self.block_size)
        sb_k_2d = self.sb_cache.super_keys(lid).squeeze(0).squeeze(0)
        return predicated_superblock_or_fullscan_select(
            q_idx=q_idx,
            w_idx=w_idx,
            k_blk_buf=k_blk_buf,
            sb_k_buf=sb_k_2d,
            q_pos_buf=q_pos_buf,
            config=self.sb_config,
            k_blocks=k_blocks,
            c_blocks=c_blocks,
            token_budget=k_tokens,
            block_size=self.block_size,
            mandatory_sink_blocks=mandatory_sink_blocks,
            selection_mode=selection_mode,
            tile_size=self.tile_size,
            tile_m_local=self.tile_m_local,
            selection_workspace=self._selection_ws[lid],
            out_scores_staging=self._scores_staging[lid],
            out_ids_staging=self._ids_staging[lid],
            use_triton=use_triton,
        )

    def staging_data_ptrs(self, leader_layer: int) -> dict[str, int]:
        lid = int(leader_layer)
        ptrs = {
            "sb_keys": int(self.sb_cache.super_keys(lid).data_ptr()),
            "scores_staging": int(self._scores_staging[lid].data_ptr()),
            "ids_staging": int(self._ids_staging[lid].data_ptr()),
        }
        ptrs.update(self._selection_ws[lid].data_ptrs())
        return ptrs
