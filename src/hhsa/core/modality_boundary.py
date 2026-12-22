"""Modality-Boundary-Safe Micro-Block Partitioning & O(T) 256K-Scalable Bidirectional Mask Representation.

Enforces AGENTS.md §3.2 invariants for Gemma 4 12B Unified & 26B A4B Multimodal WITHOUT
materializing dense [B, T, T] matrices (which would require 64 GiB each at 256K!):
  1. Micro-blocks (r=4) NEVER cross modality boundaries (<text | image | video | audio>),
     distinct vision_span_ids (separate adjacent images/frames), or packed doc boundaries.
  2. `MultimodalSpanIndex` stores O(T) 1D tensors (`modality_ids`, `vision_span_ids`, `doc_ids`)
     — ~3 MiB at 256K — and evaluates arbitrary `(q_pos, k_pos)` tiles with ZERO GPU->CPU `.item()` sync!
  3. Dense `[B, T, T]` helper is strictly guarded (`T <= 4096`) for tiny CPU reference tests only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

MODALITY_TEXT = 0
MODALITY_IMAGE = 1
MODALITY_VIDEO = 2
MODALITY_AUDIO = 3


@dataclass(frozen=True)
class BoundarySafeMicroBlock:
    block_id: int
    start_pos: int
    end_pos: int          # exclusive
    modality_id: int
    vision_span_id: int
    doc_id: int
    is_partial: bool


def partition_boundary_safe_blocks(
    modality_ids: Sequence[int],
    *,
    block_size: int = 4,
    doc_ids: Sequence[int] | None = None,
    vision_span_ids: Sequence[int] | None = None,
) -> list[BoundarySafeMicroBlock]:
    """Partition sequence into micro-blocks <= block_size never crossing modality, vision-span, or doc boundaries."""
    n = len(modality_ids)
    if n == 0:
        return []
    r = max(1, int(block_size))
    d_ids = list(doc_ids) if doc_ids is not None else [0] * n
    v_ids = list(vision_span_ids) if vision_span_ids is not None else [0] * n
    if len(d_ids) != n or len(v_ids) != n:
        raise ValueError("modality_ids, doc_ids, and vision_span_ids must have identical length")

    blocks: list[BoundarySafeMicroBlock] = []
    pos = 0
    while pos < n:
        cur_mod = int(modality_ids[pos])
        cur_doc = int(d_ids[pos])
        cur_vis = int(v_ids[pos])
        end = pos + 1
        while (
            end < n
            and (end - pos) < r
            and int(modality_ids[end]) == cur_mod
            and int(d_ids[end]) == cur_doc
            and int(v_ids[end]) == cur_vis
        ):
            end += 1
        blocks.append(
            BoundarySafeMicroBlock(
                block_id=len(blocks),
                start_pos=pos,
                end_pos=end,
                modality_id=cur_mod,
                vision_span_id=cur_vis,
                doc_id=cur_doc,
                is_partial=((end - pos) < r),
            )
        )
        pos = end
    return blocks


@dataclass(frozen=True)
class MultimodalSpanIndex:
    """O(T) memory representation (~3 MiB at 256K) for Gemma 4 multimodal bidirectional vision + causal text/audio masks.

    Zero dense [B, T, T] allocation and zero `.item()` GPU-to-host sync!
    `vision_span_ids`: 0 for non-bidirectional tokens (text/audio), strictly positive unique integer ID
    per distinct image or video-frame bidirectional span (so adjacent images NEVER merge!).
    """

    modality_ids: torch.Tensor     # [B, T] int32
    vision_span_ids: torch.Tensor  # [B, T] int32 (>0 inside each distinct bidirectional image/video span)
    doc_ids: torch.Tensor          # [B, T] int32

    def memory_bytes(self) -> int:
        return int(
            self.modality_ids.numel() * self.modality_ids.element_size()
            + self.vision_span_ids.numel() * self.vision_span_ids.element_size()
            + self.doc_ids.numel() * self.doc_ids.element_size()
        )

    def evaluate_mask_tile(
        self,
        q_positions: torch.Tensor,  # [Tq] int64
        k_positions: torch.Tensor,  # [Tk] int64
        *,
        bidirectional_vision: bool = True,
    ) -> torch.Tensor:
        """Vectorized O(Tq * Tk) tile mask evaluation [B, Tq, Tk] — zero host sync, 256K-scalable!"""
        q_p = q_positions.to(device=self.modality_ids.device, dtype=torch.long)
        k_p = k_positions.to(device=self.modality_ids.device, dtype=torch.long)
        causal = (q_p[:, None] >= k_p[None, :]).unsqueeze(0)  # [1, Tq, Tk]
        q_doc = self.doc_ids.index_select(1, q_p)             # [B, Tq]
        k_doc = self.doc_ids.index_select(1, k_p)             # [B, Tk]
        same_doc = q_doc[:, :, None] == k_doc[:, None, :]     # [B, Tq, Tk]
        if not bidirectional_vision:
            return causal & same_doc
        q_vs = self.vision_span_ids.index_select(1, q_p)
        k_vs = self.vision_span_ids.index_select(1, k_p)
        q_mod = self.modality_ids.index_select(1, q_p)
        k_mod = self.modality_ids.index_select(1, k_p)
        is_vis_q = (q_mod == MODALITY_IMAGE) | (q_mod == MODALITY_VIDEO)
        is_vis_k = (k_mod == MODALITY_IMAGE) | (k_mod == MODALITY_VIDEO)
        same_vis = (q_vs[:, :, None] > 0) & (q_vs[:, :, None] == k_vs[:, None, :]) & is_vis_q[:, :, None] & is_vis_k[:, None, :]
        return (causal | same_vis) & same_doc


def build_multimodal_span_index(
    modality_ids: torch.Tensor,  # [B, T]
    *,
    doc_ids: torch.Tensor | None = None,
    vision_span_ids: torch.Tensor | None = None,
) -> MultimodalSpanIndex:
    """Build O(T) MultimodalSpanIndex without any `.item()` GPU-host sync!

    If `vision_span_ids` is omitted, assigns a distinct positive span ID to each contiguous
    image/video run (note: pass explicit `vision_span_ids` when two separate images are placed
    back-to-back without an intervening text separator!).
    """
    mod_i32 = modality_ids.to(torch.int32)
    b, t = mod_i32.shape
    dev = mod_i32.device
    doc_i32 = doc_ids.to(device=dev, dtype=torch.int32) if doc_ids is not None else torch.zeros((b, t), dtype=torch.int32, device=dev)
    if vision_span_ids is not None:
        vis_i32 = vision_span_ids.to(device=dev, dtype=torch.int32)
    else:
        # Purely vectorized prefix-sum span ID assignment — ZERO Python loops, ZERO `.item()` sync!
        is_vis = (mod_i32 == MODALITY_IMAGE) | (mod_i32 == MODALITY_VIDEO)
        prev_vis = torch.cat([torch.zeros((b, 1), dtype=torch.bool, device=dev), is_vis[:, :-1]], dim=1)
        prev_mod = torch.cat([torch.full((b, 1), -1, dtype=torch.int32, device=dev), mod_i32[:, :-1]], dim=1)
        prev_doc = torch.cat([torch.full((b, 1), -1, dtype=torch.int32, device=dev), doc_i32[:, :-1]], dim=1)
        new_span = is_vis & ((~prev_vis) | (mod_i32 != prev_mod) | (doc_i32 != prev_doc))
        span_num = torch.cumsum(new_span.to(torch.int32), dim=1)
        vis_i32 = torch.where(is_vis, span_num, torch.zeros_like(span_num))
    return MultimodalSpanIndex(modality_ids=mod_i32, vision_span_ids=vis_i32, doc_ids=doc_i32)


def build_gemma4_multimodal_attention_mask(
    modality_ids: torch.Tensor,  # [B, T] int64
    *,
    doc_ids: torch.Tensor | None = None,
    vision_span_ids: torch.Tensor | None = None,
    bidirectional_vision: bool = True,
    max_dense_tokens: int = 4096,
) -> torch.Tensor:
    """Guarded tiny-sequence dense [B, T, T] reference mask (refuses T > max_dense_tokens to prevent 256K OOM!)."""
    t = int(modality_ids.shape[1])
    if t > int(max_dense_tokens):
        raise ValueError(
            f"Refusing to materialize dense [{t}, {t}] mask (use MultimodalSpanIndex.evaluate_mask_tile for long sequences > {max_dense_tokens})"
        )
    idx = build_multimodal_span_index(modality_ids, doc_ids=doc_ids, vision_span_ids=vision_span_ids)
    pos = torch.arange(t, device=modality_ids.device, dtype=torch.long)
    return idx.evaluate_mask_tile(pos, pos, bidirectional_vision=bidirectional_vision)
