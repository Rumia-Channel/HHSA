"""P0-2: Fused Indexer Score + Tile-Local Top-K/Top-C + Global Merge + Direct Physical Slot Expansion.

Design goals (all CUDA-Graph-capturable, zero host-device sync, zero O(Tk) masks/sorts):
  1. Score + Tile-Local Top-M fusion (Triton kernel on CUDA, exact PyTorch reference on CPU):
     - Reads native BF16/FP32 Indexer keys in-register (no full-buffer FP32 cast).
     - Uses GPU-resident ``q_pos`` (shape ``[1]``) to compute ``q_blk = q_pos // block_size``
       on-device so the entire pipeline works inside ``torch.cuda.CUDAGraph``.
     - Each tile of ``TILE_N`` blocks scores its range, masks non-causal blocks (``blk >= q_blk``)
       to ``-inf``, and emits its top ``M_local`` (score, block_id) winners into a fixed-shape
       staging buffer ``[num_tiles, M_local]``.
  2. Deterministic Global Merge with Single-Pass Top-C -> Top-K Reuse:
     - Merges tile winners into fixed-shape ``pool_slots [1, 1, C_blks]`` (int32) and
       ``sel_slots [1, 1, K_blks]`` (int32) in ONE pass — reusing Top-C directly to derive
       Top-K without a second scoring or second full-length Top-K.
     - Enforces exact tie-breaking (higher score wins; exact score tie prefers smaller block_id),
       mandatory sink blocks (``0..mandatory_sink_blocks-1`` guaranteed in pool), and causality.
  3. Direct Physical Slot Expansion (Zero ``argsort``, zero ``nonzero``, fixed shape):
     - Converts ``sel_slots [1, 1, K_blks]`` + GPU-resident ``q_pos`` directly into fixed-shape
       ``token_slots [1, 1, token_budget]`` (int32, padded with ``-1``), appending the exact
       active tail tokens ``[q_blk * r .. q_pos]`` without Python branches or host syncs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE: bool = True
except ImportError:  # pragma: no cover
    TRITON_AVAILABLE = False

SelectionMode = Literal["exact", "approx_hierarchical"]

TILE_N: int = 256
_MAX_HEADS: int = 16
_MAX_HEAD_DIM: int = 256
_MIN_FINITE_PACKED: int = (-0x7F800000) << 31
_NEG_INF_PACKED: int = (-0x7F800001) << 31
_SINK_BOOST_PACKED: int = 0x7F800000 << 31


@dataclass(frozen=True)
class FusedSelectionOutput:
    """Fixed-shape, CUDA-Graph-safe output of P0-2 fused score + selection."""

    sel_block_slots: torch.Tensor  # [1, 1, K_blks] int32, -1 padded
    pool_block_slots: torch.Tensor  # [1, 1, C_blks] int32, -1 padded
    token_slots: torch.Tensor  # [1, 1, token_budget] int32, -1 padded


def _deterministic_topk_with_tiebreak(
    scores: torch.Tensor,
    ids: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-k (score, id) pairs where higher score wins and ties prefer smaller id."""
    n = int(scores.numel())
    if k <= 0:
        return (
            torch.empty((0,), dtype=torch.float32, device=scores.device),
            torch.empty((0,), dtype=torch.int32, device=scores.device),
        )
    if k > n:
        pad = k - n
        scores = torch.cat(
            [scores, torch.full((pad,), float("-inf"), dtype=torch.float32, device=scores.device)]
        )
        ids = torch.cat([ids, torch.full((pad,), -1, dtype=ids.dtype, device=scores.device)])
        n = k

    s_clean = torch.where(torch.isnan(scores), torch.full_like(scores, float("-inf")), scores)
    bits = s_clean.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (bits >> 31) & 1
    ordered_score = torch.where(
        sign == 0,
        bits ^ 0x80000000,
        (~bits) & 0xFFFFFFFF,
    )
    id_i64 = ids.to(torch.int64)
    inv_id = torch.where(id_i64 >= 0, (0x7FFFFFFF - id_i64).clamp(min=1), torch.zeros_like(id_i64))
    packed = ((ordered_score - 0x80000000) << 31) | inv_id
    top_idx = torch.topk(packed, k=k, dim=0, largest=True, sorted=True).indices
    top_scores = scores.index_select(0, top_idx)
    top_ids = ids.index_select(0, top_idx).to(torch.int32)
    valid = torch.isfinite(top_scores) & (top_ids >= 0)
    top_ids = torch.where(valid, top_ids, torch.full_like(top_ids, -1))
    return top_scores, top_ids


if TRITON_AVAILABLE:

    @triton.jit
    def _fused_score_blocks_decode_kernel(
        Q,  # [1, Hq, 1, D]
        K,  # [1, 1, max_blocks, D]
        W,  # [1, Hq, 1] or unused
        Q_POS,  # [1] int64 GPU-resident query position
        OUT_SCORES,  # [max_blocks] FP32
        sqh,
        sqd,
        skn,
        skd,
        swh,
        max_blocks,
        block_size,
        scale,
        HQ: tl.constexpr,
        D: tl.constexpr,
        HAS_W: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Score all blocks up to max_blocks using GPU-resident q_pos (0 host sync)."""
        q_pos = tl.load(Q_POS).to(tl.int64)
        q_blk = q_pos // block_size

        n_offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        in_bounds = n_offs < max_blocks
        causal_valid = in_bounds & (n_offs < q_blk)

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        k_ptr = K + n_offs[:, None] * skn + d_offs[None, :] * skd
        k_tile = tl.load(k_ptr, mask=causal_valid[:, None] & d_mask[None, :], other=0.0)
        k_fp32 = k_tile.to(tl.float32)

        scores = tl.zeros([BLOCK_N], dtype=tl.float32)
        for h in tl.static_range(HQ):
            q_ptr = Q + h * tl.cast(sqh, tl.int64) + d_offs * sqd
            q = tl.load(q_ptr, mask=d_mask, other=0.0).to(tl.float32)
            dot = tl.sum(k_fp32 * q[None, :], axis=1)
            relu_dot = tl.maximum(dot * scale, 0.0, propagate_nan=tl.PropagateNan.ALL)
            if HAS_W:
                w = tl.load(W + h * tl.cast(swh, tl.int64)).to(tl.float32)
                scores += w * relu_dot
            else:
                scores += relu_dot

        out_val = tl.where(causal_valid, scores, float("-inf"))
        tl.store(OUT_SCORES + n_offs, out_val, mask=in_bounds)

    @triton.jit
    def _fused_score_and_pack_decode_kernel(
        Q,
        K,
        W,
        Q_POS,
        OUT_PACKED,
        sqh,
        sqd,
        skn,
        skd,
        swh,
        max_blocks,
        block_size,
        scale,
        HQ: tl.constexpr,
        D: tl.constexpr,
        HAS_W: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        q_pos = tl.load(Q_POS).to(tl.int64)
        q_blk = q_pos // block_size
        n_offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        in_bounds = n_offs < max_blocks
        causal_valid = in_bounds & (n_offs < q_blk)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D
        k_ptr = K + n_offs[:, None] * skn + d_offs[None, :] * skd
        k_tile = tl.load(k_ptr, mask=causal_valid[:, None] & d_mask[None, :], other=0.0)
        k_fp32 = k_tile.to(tl.float32)
        scores = tl.zeros([BLOCK_N], dtype=tl.float32)
        for h in tl.static_range(HQ):
            q_ptr = Q + h * tl.cast(sqh, tl.int64) + d_offs * sqd
            q = tl.load(q_ptr, mask=d_mask, other=0.0).to(tl.float32)
            dot = tl.sum(k_fp32 * q[None, :], axis=1)
            relu_dot = tl.maximum(dot * scale, 0.0, propagate_nan=tl.PropagateNan.ALL)
            if HAS_W:
                w = tl.load(W + h * tl.cast(swh, tl.int64)).to(tl.float32)
                scores += w * relu_dot
            else:
                scores += relu_dot
        clean = tl.where(causal_valid & (scores == scores), scores, float("-inf"))
        bits = clean.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
        sign = (bits >> 31) & 1
        ordered = tl.where(sign == 0, bits ^ 0x80000000, (~bits) & 0xFFFFFFFF)
        inv_id = tl.where(causal_valid, 0x7FFFFFFF - n_offs, 0)
        packed = ((ordered - 0x80000000) << 31) | inv_id
        tl.store(OUT_PACKED + n_offs, packed, mask=in_bounds)

    @triton.jit
    def _fused_score_rel_clamp_and_pack_decode_kernel(
        Q_NEAR,   # [1, Hq, 1, D] rotated at q_pos
        Q_FAR,    # [1, Hq, 1, D] rotated at max_rel_dist
        K_ROT,    # [1, 1, max_blocks, D] rotated at block_start
        K_UNROT,  # [1, 1, max_blocks, D] pre-RoPE (post-pool, post-norm)
        W,
        Q_POS,
        OUT_PACKED,
        sqnh,
        sqnd,
        sqfh,
        sqfd,
        skrn,
        skrd,
        skun,
        skud,
        swh,
        max_blocks,
        block_size,
        max_rel_dist,
        scale,
        HQ: tl.constexpr,
        D: tl.constexpr,
        HAS_W: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused Score+Pack with exact relative-distance RoPE clamp (Δp <= max_rel_dist, CUDA-Graph-safe).

        For near blocks (q_pos - b*r <= max_rel_dist): <R(q_pos)q, R(b*r)k>.
        For far  blocks (q_pos - b*r >  max_rel_dist): <R(max_rel_dist)q, k> == <R(q_pos)q, R(q_pos - max_rel_dist)k>.
        Each block reads ONLY ONE key cache line (K_ROT or K_UNROT).
        """
        q_pos = tl.load(Q_POS).to(tl.int64)
        q_blk = q_pos // block_size
        n_offs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        in_bounds = n_offs < max_blocks
        causal_valid = in_bounds & (n_offs < q_blk)
        blk_starts = n_offs * block_size
        is_far = (q_pos - blk_starts) > max_rel_dist
        near_mask = causal_valid & (~is_far)
        far_mask = causal_valid & is_far

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        k_rot_tile = tl.load(
            K_ROT + n_offs[:, None] * skrn + d_offs[None, :] * skrd,
            mask=near_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        k_unrot_tile = tl.load(
            K_UNROT + n_offs[:, None] * skun + d_offs[None, :] * skud,
            mask=far_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        scores = tl.zeros([BLOCK_N], dtype=tl.float32)
        for h in tl.static_range(HQ):
            q_near = tl.load(Q_NEAR + h * tl.cast(sqnh, tl.int64) + d_offs * sqnd, mask=d_mask, other=0.0).to(tl.float32)
            q_far = tl.load(Q_FAR + h * tl.cast(sqfh, tl.int64) + d_offs * sqfd, mask=d_mask, other=0.0).to(tl.float32)
            dot_near = tl.sum(k_rot_tile * q_near[None, :], axis=1)
            dot_far = tl.sum(k_unrot_tile * q_far[None, :], axis=1)
            dot = tl.where(is_far, dot_far, dot_near)
            relu_dot = tl.maximum(dot * scale, 0.0, propagate_nan=tl.PropagateNan.ALL)
            if HAS_W:
                w = tl.load(W + h * tl.cast(swh, tl.int64)).to(tl.float32)
                scores += w * relu_dot
            else:
                scores += relu_dot

        clean = tl.where(causal_valid & (scores == scores), scores, float("-inf"))
        bits = clean.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
        sign = (bits >> 31) & 1
        ordered = tl.where(sign == 0, bits ^ 0x80000000, (~bits) & 0xFFFFFFFF)
        inv_id = tl.where(causal_valid, 0x7FFFFFFF - n_offs, 0)
        packed = ((ordered - 0x80000000) << 31) | inv_id
        tl.store(OUT_PACKED + n_offs, packed, mask=in_bounds)

    @triton.jit
    def _fused_rerank_pool_and_pack_decode_kernel(
        Q,  # [1, Hq, 1, D]
        K,  # [1, 1, max_blocks, D] (Follower's own Indexer block keys)
        W,  # [1, Hq, 1] or unused
        POOL_SLOTS,  # [C_blks] int32, -1 padded (Leader's Candidate Pool)
        Q_POS,  # [1] int64 GPU-resident query position
        OUT_PACKED,  # [C_blks] int64
        sqh,
        sqd,
        skn,
        skd,
        swh,
        c_blks,
        max_blocks,
        block_size,
        scale,
        mandatory_sink_blocks,
        enforce_sink_in_sel: tl.constexpr,
        HQ: tl.constexpr,
        D: tl.constexpr,
        HAS_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused Candidate Gather + Follower Re-score + Deterministic Pack (CUDA-Graph-safe)."""
        q_pos = tl.load(Q_POS).to(tl.int64)
        q_blk = q_pos // block_size
        c_offs = tl.program_id(0).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
        in_bounds = c_offs < c_blks
        blk_id = tl.load(POOL_SLOTS + c_offs, mask=in_bounds, other=-1).to(tl.int64)
        valid = in_bounds & (blk_id >= 0) & (blk_id < q_blk) & (blk_id < max_blocks)
        safe_blk = tl.where(valid, blk_id, 0)

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D
        k_ptr = K + safe_blk[:, None] * skn + d_offs[None, :] * skd
        k_tile = tl.load(k_ptr, mask=valid[:, None] & d_mask[None, :], other=0.0)
        k_fp32 = k_tile.to(tl.float32)

        scores = tl.zeros([BLOCK_C], dtype=tl.float32)
        for h in tl.static_range(HQ):
            q_ptr = Q + h * tl.cast(sqh, tl.int64) + d_offs * sqd
            q = tl.load(q_ptr, mask=d_mask, other=0.0).to(tl.float32)
            dot = tl.sum(k_fp32 * q[None, :], axis=1)
            relu_dot = tl.maximum(dot * scale, 0.0, propagate_nan=tl.PropagateNan.ALL)
            if HAS_W:
                w = tl.load(W + h * tl.cast(swh, tl.int64)).to(tl.float32)
                scores += w * relu_dot
            else:
                scores += relu_dot

        clean = tl.where(valid & (scores == scores), scores, float("-inf"))
        bits = clean.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
        sign = (bits >> 31) & 1
        ordered = tl.where(sign == 0, bits ^ 0x80000000, (~bits) & 0xFFFFFFFF)
        inv_id = tl.where(valid, 0x7FFFFFFF - blk_id, 0)
        packed = ((ordered - 0x80000000) << 31) | inv_id
        if enforce_sink_in_sel:
            is_sink = valid & (blk_id < mandatory_sink_blocks)
            sink_packed = (tl.cast(0x7F800000, tl.int64) << 31) | inv_id
            packed = tl.where(is_sink, sink_packed, packed)
        tl.store(OUT_PACKED + c_offs, packed, mask=in_bounds)

    @triton.jit
    def _direct_expand_block_slots_kernel(
        SEL_BLOCKS,  # [K_blks] int32, -1 padded
        Q_POS,  # [1] int64 GPU-resident query position
        OUT_TOKENS,  # [token_budget] int32, -1 padded
        k_blks,
        token_budget,
        block_size,
        BLOCK_T: tl.constexpr,
    ):
        """Expand fixed-shape block slots + active tail directly into physical token slots."""
        q_pos = tl.load(Q_POS).to(tl.int32)
        q_blk = q_pos // block_size
        tail_start = q_blk * block_size
        tail_len = q_pos - tail_start + 1
        max_sel_blks = (token_budget - tail_len) // block_size
        eff_k_blks = tl.minimum(k_blks, max_sel_blks)

        t_offs = tl.program_id(0).to(tl.int32) * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_offs < token_budget

        is_tail = t_offs < tail_len
        sel_pos = t_offs - tail_len
        blk_slot_idx = sel_pos // block_size
        in_blk_off = sel_pos - blk_slot_idx * block_size
        is_sel = (~is_tail) & (blk_slot_idx < eff_k_blks)

        blk_id = tl.load(SEL_BLOCKS + blk_slot_idx, mask=is_sel, other=-1)
        sel_valid = is_sel & (blk_id >= 0) & (blk_id < q_blk)

        tok = tl.where(
            is_tail,
            tail_start + t_offs,
            tl.where(sel_valid, blk_id * block_size + in_blk_off, -1),
        )
        tl.store(OUT_TOKENS + t_offs, tok, mask=t_mask)

    @triton.jit
    def _triton_tile_local_topm_packed_kernel(
        PACKED_IN,  # [N] int64 (upper 33 bits ordered score, lower 31 bits inv_id)
        OUT_TILE_PACKED,  # [num_tiles, M_LOCAL] int64
        n_items,
        TILE_SIZE: tl.constexpr,
        M_LOCAL: tl.constexpr,
        NEG_INF_PACKED: tl.constexpr,
    ):
        """Extract top-M_LOCAL packed int64 winners per TILE_SIZE tile in registers (0 host sync).

        Works identically for contiguous INT8 Indexer packed scores and predicated Super-Block
        packed scores because each int64 word embeds both ordered score and block ID.
        """
        pid = tl.program_id(0)
        local_offs = tl.arange(0, TILE_SIZE)
        global_offs = pid * TILE_SIZE + local_offs
        vals = tl.load(PACKED_IN + global_offs, mask=global_offs < n_items, other=NEG_INF_PACKED)
        out_base = pid * M_LOCAL

        for m in tl.static_range(M_LOCAL):
            best_v = tl.max(vals, axis=0)
            best_idx = tl.argmax(vals, axis=0)
            tl.store(OUT_TILE_PACKED + out_base + m, best_v)
            vals = tl.where(local_offs == best_idx, NEG_INF_PACKED, vals)


def score_blocks_gpu_resident(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor | None,
    q_pos: torch.Tensor,
    *,
    block_size: int,
    scaling: float | None = None,
    out_scores: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score `[1, 1, max_blocks, D]` Indexer keys using GPU-resident `q_pos [1]`."""
    hq = int(q_idx.shape[1])
    d = int(q_idx.shape[3])
    max_blocks = int(k_idx.shape[2])
    scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(d))
    device = q_idx.device

    if out_scores is None:
        out_scores = torch.empty((max_blocks,), dtype=torch.float32, device=device)

    if max_blocks == 0:
        return out_scores

    if TRITON_AVAILABLE and q_idx.is_cuda and hq <= _MAX_HEADS and d <= _MAX_HEAD_DIM:
        block_d = 1 << (d - 1).bit_length()
        grid = (triton.cdiv(max_blocks, 64),)
        _fused_score_blocks_decode_kernel[grid](
            q_idx,
            k_idx,
            w_idx if w_idx is not None else q_idx,
            q_pos,
            out_scores,
            q_idx.stride(1),
            q_idx.stride(3),
            k_idx.stride(2),
            k_idx.stride(3),
            w_idx.stride(1) if w_idx is not None else 0,
            max_blocks,
            int(block_size),
            scale,
            HQ=hq,
            D=d,
            HAS_W=w_idx is not None,
            BLOCK_N=64,
            BLOCK_D=block_d,
        )
        return out_scores

    q_fp32 = q_idx[0, :, 0, :].to(torch.float32)
    k_fp32 = k_idx[0, 0, :, :].to(torch.float32)
    dots = torch.matmul(q_fp32, k_fp32.transpose(0, 1)) * scale
    relu_dots = torch.relu(dots)
    if w_idx is not None:
        w_fp32 = w_idx[0, :, 0].to(torch.float32).unsqueeze(1)
        scores = (relu_dots * w_fp32).sum(dim=0)
    else:
        scores = relu_dots.sum(dim=0)
    q_blk = q_pos.reshape(1).to(torch.long) // int(block_size)
    blk_ids = torch.arange(max_blocks, device=device, dtype=torch.long)
    causal_valid = blk_ids < q_blk
    out_scores.copy_(torch.where(causal_valid, scores, torch.full_like(scores, float("-inf"))))
    return out_scores


def tile_local_topk_and_global_merge(
    scores: torch.Tensor,
    *,
    k_blks: int,
    c_blks: int,
    mandatory_sink_blocks: int = 1,
    enforce_sink_in_sel: bool = True,
    tile_size: int = TILE_N,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-stage Tile-Local Top-M + Global Merge with Top-C -> Top-K reuse."""
    device = scores.device
    max_blocks = int(scores.numel())
    k_blks = max(0, int(k_blks))
    c_blks = max(k_blks, int(c_blks))

    if max_blocks == 0 or c_blks == 0:
        return (
            torch.full((k_blks,), -1, dtype=torch.int32, device=device),
            torch.full((c_blks,), -1, dtype=torch.int32, device=device),
        )

    if max_blocks > tile_size:
        num_tiles = (max_blocks + tile_size - 1) // tile_size
        padded_len = num_tiles * tile_size
        if padded_len > max_blocks:
            pad_scores = torch.cat(
                [
                    scores,
                    torch.full((padded_len - max_blocks,), float("-inf"), dtype=torch.float32, device=device),
                ]
            )
        else:
            pad_scores = scores
        tiled = pad_scores.view(num_tiles, tile_size)
        m_local = min(tile_size, c_blks)
        if m_local < tile_size:
            s_clean = torch.where(torch.isnan(tiled), torch.full_like(tiled, float("-inf")), tiled)
            bits = s_clean.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            sign = (bits >> 31) & 1
            ordered = torch.where(sign == 0, bits ^ 0x80000000, (~bits) & 0xFFFFFFFF)
            local_ids = torch.arange(tile_size, device=device, dtype=torch.int64).unsqueeze(0)
            packed = ((ordered - 0x80000000) << 31) | (0x7FFFFFFF - local_ids)
            tile_top_local = torch.topk(packed, k=m_local, dim=1, largest=True, sorted=False).indices
            tile_base = (torch.arange(num_tiles, device=device, dtype=torch.int64) * tile_size).unsqueeze(1)
            cand_ids = (tile_base + tile_top_local).reshape(-1)
            cand_scores = torch.gather(tiled, 1, tile_top_local).reshape(-1)
            in_range = cand_ids < max_blocks
            cand_scores = torch.where(in_range, cand_scores, torch.full_like(cand_scores, float("-inf")))
            cand_ids = torch.where(in_range, cand_ids, torch.full_like(cand_ids, -1))
        else:
            cand_scores = scores
            cand_ids = torch.arange(max_blocks, device=device, dtype=torch.int64)
    else:
        cand_scores = scores
        cand_ids = torch.arange(max_blocks, device=device, dtype=torch.int64)

    top_c_scores, top_c_ids = _deterministic_topk_with_tiebreak(cand_scores, cand_ids, k=c_blks)

    sink_n = min(max(0, int(mandatory_sink_blocks)), c_blks, max_blocks)
    if sink_n > 0:
        sink_ids = torch.arange(sink_n, device=device, dtype=torch.int32)
        sink_valid = torch.isfinite(scores[:sink_n])
        if enforce_sink_in_sel:
            # Boost causal sink blocks to rank 0..sink_n-1 in BOTH pool_ids and sel_ids
            # (guarantees sink is never truncated by eff_k_blks, zero duplicates, exact K)
            non_sink = cand_ids >= sink_n
            ns_scores = torch.where(non_sink, cand_scores, torch.full_like(cand_scores, float("-inf")))
            ns_ids = torch.where(non_sink, cand_ids, torch.full_like(cand_ids, -1))
            sink_scores_boosted = torch.where(
                sink_valid,
                torch.full((sink_n,), 1e30, dtype=torch.float32, device=device),
                torch.full((sink_n,), float("-inf"), dtype=torch.float32, device=device),
            )
            merged_scores = torch.cat([sink_scores_boosted, ns_scores], dim=0)
            merged_ids = torch.cat([sink_ids.to(torch.int64), ns_ids], dim=0)
            _, pool_ids = _deterministic_topk_with_tiebreak(merged_scores, merged_ids, k=c_blks)
            sel_ids = pool_ids[:k_blks]
        elif sink_n == 1:
            sel_ids = top_c_ids[:k_blks]
            has_zero = (top_c_ids == 0).any()
            need_insert = sink_valid[0] & (~has_zero)
            if c_blks == 1:
                pool_ids = torch.where(sink_valid[0], sink_ids, top_c_ids)
            else:
                last_entry = torch.where(need_insert, sink_ids[0:1], top_c_ids[-1:])
                pool_ids = torch.cat([top_c_ids[:-1], last_entry], dim=0)
        else:
            sel_ids = top_c_ids[:k_blks]
            non_sink = cand_ids >= sink_n
            ns_scores = torch.where(non_sink, cand_scores, torch.full_like(cand_scores, float("-inf")))
            ns_ids = torch.where(non_sink, cand_ids, torch.full_like(cand_ids, -1))
            sink_scores_boosted = torch.where(
                sink_valid,
                torch.full((sink_n,), 1e30, dtype=torch.float32, device=device),
                torch.full((sink_n,), float("-inf"), dtype=torch.float32, device=device),
            )
            merged_scores = torch.cat([sink_scores_boosted, ns_scores], dim=0)
            merged_ids = torch.cat([sink_ids.to(torch.int64), ns_ids], dim=0)
            _, pool_ids = _deterministic_topk_with_tiebreak(merged_scores, merged_ids, k=c_blks)
    else:
        pool_ids = top_c_ids
        sel_ids = top_c_ids[:k_blks]

    return sel_ids, pool_ids


def direct_expand_block_slots_to_tokens(
    sel_block_slots: torch.Tensor,
    q_pos: torch.Tensor,
    *,
    token_budget: int,
    block_size: int,
    out_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert fixed-shape ``sel_block_slots [K_blks]`` + GPU-resident ``q_pos [1]`` into ``[token_budget]`` int32."""
    device = sel_block_slots.device
    k_blks = int(sel_block_slots.numel())
    tb = int(token_budget)
    r = int(block_size)
    if out_tokens is None:
        out_tokens = torch.empty((tb,), dtype=torch.int32, device=device)

    if TRITON_AVAILABLE and sel_block_slots.is_cuda:
        block_t = 128
        grid = (triton.cdiv(tb, block_t),)
        _direct_expand_block_slots_kernel[grid](
            sel_block_slots,
            q_pos,
            out_tokens,
            k_blks,
            tb,
            r,
            BLOCK_T=block_t,
        )
        return out_tokens

    q_p = q_pos.reshape(1).to(torch.int32)
    q_blk = torch.div(q_p, r, rounding_mode="floor")
    tail_start = q_blk * r
    tail_len = q_p - tail_start + 1
    max_sel_blks = torch.div(tb - tail_len, r, rounding_mode="floor").clamp(min=0)
    eff_k_blks = torch.clamp(max_sel_blks, max=k_blks)

    t_offs = torch.arange(tb, device=device, dtype=torch.int32)
    is_tail = t_offs < tail_len
    sel_pos = (t_offs - tail_len).clamp(min=0)
    blk_slot_idx = torch.div(sel_pos, r, rounding_mode="floor")
    in_blk_off = sel_pos - blk_slot_idx * r
    is_sel = (~is_tail) & (blk_slot_idx < eff_k_blks)

    safe_idx = blk_slot_idx.clamp(min=0, max=max(0, k_blks - 1)).to(torch.long)
    if k_blks > 0:
        blk_id = sel_block_slots.index_select(0, safe_idx).to(torch.int32)
    else:
        blk_id = torch.full((tb,), -1, dtype=torch.int32, device=device)
    sel_valid = is_sel & (blk_id >= 0) & (blk_id < q_blk)

    tok = torch.where(
        is_tail,
        tail_start + t_offs,
        torch.where(sel_valid, blk_id * r + in_blk_off, torch.full_like(t_offs, -1)),
    )
    out_tokens.copy_(tok)
    return out_tokens


@torch.no_grad()
def fused_leader_score_select_expand(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor | None,
    q_pos: torch.Tensor,
    *,
    block_size: int,
    token_budget: int,
    candidate_budget: int,
    mandatory_sink_blocks: int = 1,
    enforce_sink_in_sel: bool = True,
    scaling: float | None = None,
    score_buf: torch.Tensor | None = None,
    packed_buf: torch.Tensor | None = None,
    token_buf: torch.Tensor | None = None,
    q_far: torch.Tensor | None = None,
    k_unrot: torch.Tensor | None = None,
    max_rel_dist: int | None = None,
) -> FusedSelectionOutput:
    """End-to-end P0-2 Leader step: Fused Score+Pack -> Single Top-C (Top-K Reuse) -> Direct Slot Expansion."""
    r = int(block_size)
    k_blks = max(0, int(token_budget) // r)
    c_blks = max(k_blks, int(candidate_budget) // r)
    max_blocks = int(k_idx.shape[2])
    hq = int(q_idx.shape[1])
    d = int(q_idx.shape[3])
    use_rel_clamp = (q_far is not None) and (k_unrot is not None) and (max_rel_dist is not None)

    if (
        TRITON_AVAILABLE
        and q_idx.is_cuda
        and max_blocks >= c_blks > 0
        and hq <= _MAX_HEADS
        and d <= _MAX_HEAD_DIM
        and mandatory_sink_blocks in (0, 1)
    ):
        scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(d))
        if packed_buf is None or int(packed_buf.numel()) != max_blocks:
            packed_buf = torch.empty((max_blocks,), dtype=torch.int64, device=q_idx.device)
        block_d = 1 << (d - 1).bit_length()
        grid = (triton.cdiv(max_blocks, 64),)
        if use_rel_clamp:
            assert q_far is not None and k_unrot is not None and max_rel_dist is not None
            _fused_score_rel_clamp_and_pack_decode_kernel[grid](
                q_idx, q_far, k_idx, k_unrot, w_idx if w_idx is not None else q_idx, q_pos, packed_buf,
                q_idx.stride(1), q_idx.stride(3),
                q_far.stride(1), q_far.stride(3),
                k_idx.stride(2), k_idx.stride(3),
                k_unrot.stride(2), k_unrot.stride(3),
                w_idx.stride(1) if w_idx is not None else 0,
                max_blocks, r, int(max_rel_dist), scale,
                HQ=hq, D=d, HAS_W=w_idx is not None, BLOCK_N=64, BLOCK_D=block_d,
            )
        else:
            _fused_score_and_pack_decode_kernel[grid](
                q_idx, k_idx, w_idx if w_idx is not None else q_idx, q_pos, packed_buf,
                q_idx.stride(1), q_idx.stride(3), k_idx.stride(2), k_idx.stride(3),
                w_idx.stride(1) if w_idx is not None else 0,
                max_blocks, r, scale, HQ=hq, D=d, HAS_W=w_idx is not None, BLOCK_N=64, BLOCK_D=block_d,
            )
        if mandatory_sink_blocks == 1 and enforce_sink_in_sel:
            # Boost block 0 in-place when strictly causal (packed_buf[0] >= _MIN_FINITE_PACKED)
            # so block 0 lands at rank 0 of top_c_ids & sel_blks (zero dupes, never truncated, graph-safe)
            sink_valid = packed_buf[0:1] >= _MIN_FINITE_PACKED
            boosted = torch.full((1,), _SINK_BOOST_PACKED | 0x7FFFFFFF, dtype=torch.int64, device=q_idx.device)
            packed_buf[0:1].copy_(torch.where(sink_valid, boosted, packed_buf[0:1]))
        top_vals, top_idx = torch.topk(packed_buf, k=c_blks, dim=0, largest=True, sorted=True)
        top_c_ids = torch.where(
            top_vals >= _MIN_FINITE_PACKED,
            top_idx.to(torch.int32),
            torch.full((c_blks,), -1, dtype=torch.int32, device=q_idx.device),
        )
        sel_blks = top_c_ids[:k_blks]
        if mandatory_sink_blocks == 1 and not enforce_sink_in_sel:
            sink_valid = packed_buf[0] >= _MIN_FINITE_PACKED
            need_insert = sink_valid & (~(top_c_ids == 0).any())
            if c_blks == 1:
                pool_blks = torch.where(sink_valid, torch.zeros((1,), dtype=torch.int32, device=q_idx.device), top_c_ids)
            else:
                last_entry = torch.where(need_insert, torch.zeros((1,), dtype=torch.int32, device=q_idx.device), top_c_ids[-1:])
                pool_blks = torch.cat([top_c_ids[:-1], last_entry], dim=0)
        else:
            pool_blks = top_c_ids
        tok_slots = direct_expand_block_slots_to_tokens(
            sel_blks, q_pos, token_budget=int(token_budget), block_size=r, out_tokens=token_buf
        )
        return FusedSelectionOutput(
            sel_block_slots=sel_blks.view(1, 1, k_blks),
            pool_block_slots=pool_blks.view(1, 1, c_blks),
            token_slots=tok_slots.view(1, 1, int(token_budget)),
        )

    if use_rel_clamp:
        assert q_far is not None and k_unrot is not None and max_rel_dist is not None
        scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(d))
        q_near_fp32 = q_idx[0, :, 0, :].to(torch.float32)
        q_far_fp32 = q_far[0, :, 0, :].to(torch.float32)
        k_rot_fp32 = k_idx[0, 0, :, :].to(torch.float32)
        k_unrot_fp32 = k_unrot[0, 0, :, :].to(torch.float32)
        dots_near = torch.relu(torch.matmul(q_near_fp32, k_rot_fp32.transpose(0, 1)) * scale)
        dots_far = torch.relu(torch.matmul(q_far_fp32, k_unrot_fp32.transpose(0, 1)) * scale)
        if w_idx is not None:
            w_fp32 = w_idx[0, :, 0].to(torch.float32).unsqueeze(1)
            s_near = (dots_near * w_fp32).sum(dim=0)
            s_far = (dots_far * w_fp32).sum(dim=0)
        else:
            s_near = dots_near.sum(dim=0)
            s_far = dots_far.sum(dim=0)
        q_p = q_pos.reshape(1).to(torch.long)
        q_blk = q_p // r
        blk_ids = torch.arange(max_blocks, device=q_idx.device, dtype=torch.long)
        causal_valid = blk_ids < q_blk
        is_far = (q_p - blk_ids * r) > int(max_rel_dist)
        raw_scores = torch.where(is_far, s_far, s_near)
        scores = torch.where(causal_valid, raw_scores, torch.full_like(raw_scores, float("-inf")))
        if score_buf is not None and int(score_buf.numel()) == max_blocks:
            score_buf.copy_(scores)
            scores = score_buf
    else:
        scores = score_blocks_gpu_resident(
            q_idx,
            k_idx,
            w_idx,
            q_pos,
            block_size=r,
            scaling=scaling,
            out_scores=score_buf,
        )
    sel_blks, pool_blks = tile_local_topk_and_global_merge(
        scores,
        k_blks=k_blks,
        c_blks=c_blks,
        mandatory_sink_blocks=mandatory_sink_blocks,
        enforce_sink_in_sel=enforce_sink_in_sel,
    )
    tok_slots = direct_expand_block_slots_to_tokens(
        sel_blks,
        q_pos,
        token_budget=int(token_budget),
        block_size=r,
        out_tokens=token_buf,
    )
    return FusedSelectionOutput(
        sel_block_slots=sel_blks.view(1, 1, k_blks),
        pool_block_slots=pool_blks.view(1, 1, c_blks),
        token_slots=tok_slots.view(1, 1, int(token_budget)),
    )


def fused_follower_rerank_select_expand(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor | None,
    pool_block_slots: torch.Tensor,
    q_pos: torch.Tensor,
    *,
    block_size: int,
    token_budget: int,
    mandatory_sink_blocks: int = 1,
    enforce_sink_in_sel: bool = True,
    scaling: float | None = None,
    packed_buf: torch.Tensor | None = None,
    token_buf: torch.Tensor | None = None,
) -> FusedSelectionOutput:
    """CUDA-Graph-safe Follower Re-ranking inside Leader's Candidate Pool C.

    Gathers only the Leader's `C_blks` candidate keys from the Follower's own Indexer
    block-key cache, re-scores them with the Follower's Indexer, selects Final Top-K
    blocks (with mandatory sink priority and deterministic tie-breaking), and expands
    directly into physical token slots. Zero host sync, fixed shapes throughout.
    """
    r = int(block_size)
    k_blks = max(0, int(token_budget) // r)
    pool_flat = pool_block_slots.reshape(-1)
    c_blks = int(pool_flat.numel())
    max_blocks = int(k_idx.shape[2])
    hq = int(q_idx.shape[1])
    hk = int(k_idx.shape[1])
    d = int(q_idx.shape[3])
    scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(d))
    k_eff = min(k_blks, c_blks)

    if (
        TRITON_AVAILABLE
        and q_idx.is_cuda
        and hk == 1
        and c_blks > 0
        and k_eff > 0
        and hq <= _MAX_HEADS
        and d <= _MAX_HEAD_DIM
    ):
        if packed_buf is None or int(packed_buf.numel()) != c_blks:
            packed_buf = torch.empty((c_blks,), dtype=torch.int64, device=q_idx.device)
        block_d = 1 << (d - 1).bit_length()
        grid = (triton.cdiv(c_blks, 64),)
        _fused_rerank_pool_and_pack_decode_kernel[grid](
            q_idx,
            k_idx,
            w_idx if w_idx is not None else q_idx,
            pool_flat,
            q_pos,
            packed_buf,
            q_idx.stride(1),
            q_idx.stride(3),
            k_idx.stride(2),
            k_idx.stride(3),
            w_idx.stride(1) if w_idx is not None else 0,
            c_blks,
            max_blocks,
            r,
            scale,
            int(mandatory_sink_blocks),
            enforce_sink_in_sel=bool(enforce_sink_in_sel and mandatory_sink_blocks > 0),
            HQ=hq,
            D=d,
            HAS_W=w_idx is not None,
            BLOCK_C=64,
            BLOCK_D=block_d,
        )
        top_vals, top_local = torch.topk(packed_buf, k=k_eff, dim=0, largest=True, sorted=True)
        sel_blks = torch.where(
            top_vals >= _MIN_FINITE_PACKED,
            pool_flat.index_select(0, top_local).to(torch.int32),
            torch.full((k_eff,), -1, dtype=torch.int32, device=q_idx.device),
        )
    else:
        # Exact PyTorch reference path (CPU, Hk > 1, or parity verification)
        q_blk = torch.div(q_pos.reshape(1).to(torch.int64), r, rounding_mode="floor")
        pool_i64 = pool_flat.to(torch.int64)
        valid = (pool_i64 >= 0) & (pool_i64 < q_blk) & (pool_i64 < max_blocks)
        safe_idx = torch.where(valid, pool_i64, torch.zeros_like(pool_i64))
        k_gathered = k_idx.index_select(2, safe_idx)  # [1, Hk, C_blks, D]
        n_rep = hq // hk
        if n_rep > 1:
            k_exp = k_gathered.repeat_interleave(n_rep, dim=1)
        else:
            k_exp = k_gathered
        dots = torch.matmul(
            q_idx.to(torch.float32), k_exp.to(torch.float32).transpose(-1, -2)
        )  # [1, Hq, 1, C_blks]
        relu_dots = torch.relu(dots * scale)
        if w_idx is not None:
            scores = (relu_dots * w_idx.to(torch.float32).unsqueeze(-1)).sum(dim=1).view(-1)
        else:
            scores = relu_dots.sum(dim=1).view(-1)
        scores = torch.where(valid, scores, torch.full_like(scores, float("-inf")))
        if enforce_sink_in_sel and mandatory_sink_blocks > 0:
            is_sink = valid & (pool_i64 < int(mandatory_sink_blocks))
            scores = torch.where(is_sink, torch.full_like(scores, float("inf")), scores)
        if k_eff > 0:
            # Handle +inf sink boost deterministically via _deterministic_topk_with_tiebreak
            s_fin = torch.where(
                torch.isposinf(scores),
                torch.full_like(scores, 3.4e38),
                scores,
            )
            _, sel_blks = _deterministic_topk_with_tiebreak(s_fin, pool_flat.to(torch.int32), k_eff)
        else:
            sel_blks = torch.empty((0,), dtype=torch.int32, device=q_idx.device)

    if k_eff < k_blks:
        pad = torch.full((k_blks - k_eff,), -1, dtype=torch.int32, device=q_idx.device)
        sel_blks = torch.cat([sel_blks, pad], dim=0)

    tok_slots = direct_expand_block_slots_to_tokens(
        sel_blks,
        q_pos,
        token_budget=int(token_budget),
        block_size=r,
        out_tokens=token_buf,
    )
    return FusedSelectionOutput(
        sel_block_slots=sel_blks.view(1, 1, k_blks),
        pool_block_slots=pool_flat.view(1, 1, c_blks),
        token_slots=tok_slots.view(1, 1, int(token_budget)),
    )


@dataclass
class CommonSelectionWorkspace:
    """Pre-allocated static workspace shared by INT8 Indexer and Super-Block selection.

    All tensors have fixed GPU addresses for zero-allocation CUDA Graph capture/replay.
    """

    packed_buf: torch.Tensor  # [max_candidates] int64
    tile_packed_buf: torch.Tensor  # [num_tiles * tile_m_local] int64
    token_slots_buf: torch.Tensor  # [token_budget] int32
    max_candidates: int
    tile_size: int
    tile_m_local: int
    token_budget: int

    def bytes(self) -> int:
        return int(
            self.packed_buf.numel() * self.packed_buf.element_size()
            + self.tile_packed_buf.numel() * self.tile_packed_buf.element_size()
            + self.token_slots_buf.numel() * self.token_slots_buf.element_size()
        )

    def data_ptrs(self) -> dict[str, int]:
        return {
            "packed_buf": int(self.packed_buf.data_ptr()),
            "tile_packed_buf": int(self.tile_packed_buf.data_ptr()),
            "token_slots_buf": int(self.token_slots_buf.data_ptr()),
        }


def allocate_common_selection_workspace(
    *,
    max_candidates: int,
    token_budget: int,
    tile_size: int = 128,
    tile_m_local: int = 16,
    device: torch.device | str = "cpu",
) -> CommonSelectionWorkspace:
    n = max(1, int(max_candidates))
    ts = max(16, int(tile_size))
    ml = max(1, min(ts, int(tile_m_local)))
    num_tiles = (n + ts - 1) // ts
    dev = torch.device(device)
    return CommonSelectionWorkspace(
        packed_buf=torch.empty((n,), dtype=torch.int64, device=dev),
        tile_packed_buf=torch.empty((num_tiles * ml,), dtype=torch.int64, device=dev),
        token_slots_buf=torch.empty((max(1, int(token_budget)),), dtype=torch.int32, device=dev),
        max_candidates=n,
        tile_size=ts,
        tile_m_local=ml,
        token_budget=int(token_budget),
    )


def pack_scores_and_ids(
    scores: torch.Tensor,  # [N] fp32
    ids: torch.Tensor,  # [N] int32/int64 (-1 for invalid)
    *,
    mandatory_sink_blocks: int = 0,
    out_packed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack `(scores, ids)` into monotonic `int64` keys with smaller-ID tie-break & sink boost.

    Bit layout (identical to Triton kernels):
      - Upper 33 bits: signed monotonic IEEE-754 float32 ordering
      - Lower 31 bits: `inv_id = 0x7FFFFFFF - blk_id` (0 when invalid)
      - Mandatory sink blocks (`0 <= id < mandatory_sink_blocks` and finite) receive
        `_SINK_BOOST_PACKED | inv_id`, placing them at ranks `0..sink-1` with smaller-ID order.
    """
    id_i64 = ids.to(torch.int64)
    valid = (id_i64 >= 0) & torch.isfinite(scores)
    s_clean = torch.where(valid, scores.to(torch.float32), torch.full_like(scores, float("-inf"), dtype=torch.float32))
    bits = s_clean.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (bits >> 31) & 1
    ordered = torch.where(sign == 0, bits ^ 0x80000000, (~bits) & 0xFFFFFFFF)
    inv_id = torch.where(valid, (0x7FFFFFFF - id_i64).clamp(min=1), torch.zeros_like(id_i64))
    packed = ((ordered - 0x80000000) << 31) | inv_id
    if int(mandatory_sink_blocks) > 0:
        is_sink = valid & (id_i64 < int(mandatory_sink_blocks))
        sink_packed = _SINK_BOOST_PACKED | inv_id
        packed = torch.where(is_sink, sink_packed, packed)
    if out_packed is not None:
        out_packed.copy_(packed)
        return out_packed
    return packed


def decode_packed_block_ids(packed_vals: torch.Tensor) -> torch.Tensor:
    """Recover exact `int32` block IDs (`-1` for invalid / `-inf`) from packed `int64` words."""
    valid = packed_vals >= _MIN_FINITE_PACKED
    blk_id = (0x7FFFFFFF - (packed_vals & 0x7FFFFFFF)).to(torch.int32)
    return torch.where(valid, blk_id, torch.full_like(blk_id, -1))


def common_fused_selection_from_packed(
    packed_in: torch.Tensor,  # [N] int64 (already causally masked & sink-boosted)
    q_pos: torch.Tensor,  # [1] int64
    *,
    k_blks: int,
    c_blks: int,
    token_budget: int,
    block_size: int,
    selection_mode: SelectionMode = "exact",
    tile_size: int = 128,
    tile_m_local: int = 16,
    mandatory_sink_blocks: int = 4,
    workspace: CommonSelectionWorkspace | None = None,
    use_triton: bool = True,
) -> FusedSelectionOutput:
    """Common CUDA-Graph-safe selection kernel shared by INT8 Indexer & Super-Block Search.

    Explicitly separates:
      - `selection_mode="exact"` (DEFAULT / PRODUCTION): Single-pass global `topk` over
        `packed_in` -> exact Top-C, Top-K (`pool[:k_blks]`), and fused physical slot expansion.
      - `selection_mode="approx_hierarchical"` (EXPERIMENTAL):
          Stage 1: Tile-Local Top-M (`_triton_tile_local_topm_packed_kernel` on CUDA, exact
                   matching batched tile `topk` on CPU) reducing `N -> num_tiles * tile_m_local`.
          Stage 2: Hierarchical Global Merge `topk(..., k=c_blks)` -> `pool_slots` & `sel_slots`.
          Stage 3: Fused physical slot expansion (`direct_expand_block_slots_to_tokens`).
        Includes a branchless, zero-host-sync **on-device Exact Fallback** whenever either:
          (a) valid causal candidates <= `c_blks` (`valid_in <= c_blks`), OR
          (b) valid candidates surviving Tile-Local Top-M < `min(valid_in, c_blks)`.
        Requires `tile_m_local >= mandatory_sink_blocks` to guarantee sink preservation.
    """
    if selection_mode not in ("exact", "approx_hierarchical"):
        raise ValueError(f"Unknown selection_mode={selection_mode!r}; expected 'exact' or 'approx_hierarchical'")

    n = int(packed_in.numel())
    k_b = max(0, int(k_blks))
    c_b = max(k_b, int(c_blks))
    tb = int(token_budget)
    r = int(block_size)
    device = packed_in.device

    if selection_mode == "approx_hierarchical" and int(tile_m_local) < int(mandatory_sink_blocks):
        raise ValueError(
            f"tile_m_local={tile_m_local} must be >= mandatory_sink_blocks={mandatory_sink_blocks} "
            "to guarantee sink protection in approx_hierarchical mode"
        )

    exact_source = packed_in
    if c_b > n:
        pad = torch.full((c_b - n,), _NEG_INF_PACKED, dtype=torch.int64, device=device)
        exact_source = torch.cat([packed_in, pad], dim=0)

    used_approx = False
    if selection_mode == "approx_hierarchical" and n > int(tile_size):
        ts = int(tile_size)
        ml = int(tile_m_local)
        if (ts & (ts - 1)) != 0:
            raise ValueError(f"tile_size must be a power of two, got {ts}")
        num_tiles = (n + ts - 1) // ts
        reduced_n = num_tiles * ml
        if reduced_n >= c_b and reduced_n < n:
            if workspace is not None and int(workspace.tile_packed_buf.numel()) >= reduced_n:
                tile_out = workspace.tile_packed_buf[:reduced_n]
            else:
                tile_out = torch.empty((reduced_n,), dtype=torch.int64, device=device)

            if use_triton and TRITON_AVAILABLE and packed_in.is_cuda:
                _triton_tile_local_topm_packed_kernel[(num_tiles,)](
                    packed_in,
                    tile_out,
                    n,
                    TILE_SIZE=ts,
                    M_LOCAL=ml,
                    NEG_INF_PACKED=_NEG_INF_PACKED,
                )
            else:
                padded_n = num_tiles * ts
                if padded_n > n:
                    pad = torch.full((padded_n - n,), _NEG_INF_PACKED, dtype=torch.int64, device=device)
                    tiled = torch.cat([packed_in, pad], dim=0).view(num_tiles, ts)
                else:
                    tiled = packed_in.view(num_tiles, ts)
                top_vals = torch.topk(tiled, k=ml, dim=1, largest=True, sorted=True).values
                tile_out.copy_(top_vals.reshape(-1))

            # Branchless, zero-host-sync on-device Exact Fallback (CUDA-Graph safe):
            # Fallback to exact when valid_in <= c_b OR surviving candidates < min(valid_in, c_b).
            valid_in = (packed_in >= _MIN_FINITE_PACKED).sum()
            valid_after_topm = (tile_out >= _MIN_FINITE_PACKED).sum()
            need_exact = (valid_in <= c_b) | (valid_after_topm < torch.clamp(valid_in, max=c_b))

            approx_top_c = torch.topk(tile_out, k=c_b, dim=0, largest=True, sorted=True).values
            exact_top_c = torch.topk(exact_source, k=c_b, dim=0, largest=True, sorted=True).values
            top_c_packed = torch.where(need_exact, exact_top_c, approx_top_c)
            used_approx = True

    if not used_approx:
        top_c_packed = torch.topk(exact_source, k=c_b, dim=0, largest=True, sorted=True).values
    pool_ids = decode_packed_block_ids(top_c_packed)
    sel_ids = pool_ids[:k_b]

    tok_buf = (
        workspace.token_slots_buf[:tb]
        if (workspace is not None and int(workspace.token_slots_buf.numel()) >= tb)
        else None
    )
    tok_slots = direct_expand_block_slots_to_tokens(
        sel_ids,
        q_pos.to(torch.int64),
        token_budget=tb,
        block_size=r,
        out_tokens=tok_buf,
    )
    return FusedSelectionOutput(
        sel_block_slots=sel_ids.view(1, 1, k_b),
        pool_block_slots=pool_ids.view(1, 1, c_b),
        token_slots=tok_slots.view(1, 1, tb),
    )
