"""Phase 8C Step 5: 2D Block-Sparse Prefill (Online Softmax Tiling) + Hybrid Runtime Switch.

Provides:
  - FlashAttention-style 2D tiled Online-Softmax Block-Sparse Prefill over `(Bq, Bk)` tiles
  - Preserves BOTH causal text masking AND Gemma 4 intra-image bidirectional attention spans
  - Automatic Hybrid Runtime threshold (`should_use_dense_prefill`) to keep Dense SDPA on short
    contexts while switching to 2D Block-Sparse Prefill on long contexts
  - Exact block-sparsity & FLOP reduction accounting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch


@dataclass(frozen=True)
class BlockSparsePrefill2DConfig:
    q_block_size: int = 64
    kv_block_size: int = 64
    hybrid_dense_threshold: int = 16384  # use Dense SDPA when seq_len <= threshold

    def should_use_dense_prefill(self, seq_len: int) -> bool:
        return int(seq_len) <= int(self.hybrid_dense_threshold)


def build_causal_and_bidirectional_mask(
    q_positions: torch.Tensor,  # [Bq]
    k_positions: torch.Tensor,  # [Bk]
    bidirectional_spans: Sequence[tuple[int, int]] = (),
) -> torch.Tensor:
    """Build `[Bq, Bk]` boolean attention mask allowing causal attention + bidirectional image spans."""
    # Standard causal: k <= q
    mask = k_positions.unsqueeze(0) <= q_positions.unsqueeze(1)
    for span_start, span_end in bidirectional_spans:
        q_in = (q_positions >= span_start) & (q_positions < span_end)
        k_in = (k_positions >= span_start) & (k_positions < span_end)
        mask = mask | (q_in.unsqueeze(1) & k_in.unsqueeze(0))
    return mask


@torch.no_grad()
def block_sparse_prefill_2d(
    q: torch.Tensor,  # [B, Hq, T, D]
    k: torch.Tensor,  # [B, Hkv, T, D]
    v: torch.Tensor,  # [B, Hkv, T, D]
    block_mask: torch.Tensor,  # [num_q_tiles, num_kv_tiles] bool (True = compute tile)
    *,
    config: BlockSparsePrefill2DConfig,
    scaling: float | None = None,
    bidirectional_spans: Sequence[tuple[int, int]] = (),
) -> tuple[torch.Tensor, dict[str, Any]]:
    """2D tiled Online-Softmax Block-Sparse Prefill reference (exact FP32 accumulation)."""
    b, hq, seq_len, d = q.shape
    hkv = int(k.shape[1])
    if hq % hkv != 0:
        raise ValueError(f"hq ({hq}) must be divisible by hkv ({hkv})")
    n_rep = hq // hkv
    k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
    v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v

    bq = int(config.q_block_size)
    bk = int(config.kv_block_size)
    num_q_tiles = (seq_len + bq - 1) // bq
    num_kv_tiles = (seq_len + bk - 1) // bk
    if tuple(block_mask.shape) != (num_q_tiles, num_kv_tiles):
        raise ValueError(
            f"block_mask shape {tuple(block_mask.shape)} != expected {(num_q_tiles, num_kv_tiles)}"
        )

    scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(d))
    out = torch.zeros((b, hq, seq_len, d), dtype=torch.float32, device=q.device)
    active_tiles = 0
    total_causal_tiles = 0

    for qi in range(num_q_tiles):
        q_start = qi * bq
        q_end = min(seq_len, q_start + bq)
        q_tile = q[:, :, q_start:q_end, :].to(torch.float32)  # [B, Hq, q_len, D]
        q_pos = torch.arange(q_start, q_end, device=q.device, dtype=torch.long)

        # Online Softmax state for this Q tile
        m_i = torch.full((b, hq, q_end - q_start, 1), float("-inf"), dtype=torch.float32, device=q.device)
        l_i = torch.zeros((b, hq, q_end - q_start, 1), dtype=torch.float32, device=q.device)
        acc_i = torch.zeros((b, hq, q_end - q_start, d), dtype=torch.float32, device=q.device)

        for kj in range(num_kv_tiles):
            k_start = kj * bk
            k_end = min(seq_len, k_start + bk)
            k_pos = torch.arange(k_start, k_end, device=q.device, dtype=torch.long)
            elem_mask = build_causal_and_bidirectional_mask(q_pos, k_pos, bidirectional_spans)
            if elem_mask.any():
                total_causal_tiles += 1
            if not bool(block_mask[qi, kj].item()):
                continue
            if not elem_mask.any():
                continue

            active_tiles += 1
            k_tile = k_exp[:, :, k_start:k_end, :].to(torch.float32)
            v_tile = v_exp[:, :, k_start:k_end, :].to(torch.float32)

            scores = torch.matmul(q_tile, k_tile.transpose(-2, -1)) * scale
            scores = scores.masked_fill(~elem_mask.view(1, 1, q_end - q_start, k_end - k_start), float("-inf"))

            tile_max = scores.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_i, tile_max)
            # Safe exp when a row has no valid keys yet
            valid_row = torch.isfinite(m_new)
            alpha = torch.where(valid_row & torch.isfinite(m_i), torch.exp(m_i - m_new), torch.zeros_like(m_i))
            p_tile = torch.where(
                torch.isfinite(scores),
                torch.exp(scores - torch.where(valid_row, m_new, torch.zeros_like(m_new))),
                torch.zeros_like(scores),
            )
            l_i = l_i * alpha + p_tile.sum(dim=-1, keepdim=True)
            acc_i = acc_i * alpha + torch.matmul(p_tile, v_tile)
            m_i = m_new

        out[:, :, q_start:q_end, :] = torch.where(l_i > 0, acc_i / l_i.clamp(min=1e-12), torch.zeros_like(acc_i))

    tile_density = (active_tiles / max(1, total_causal_tiles))
    stats = {
        "seq_len": seq_len,
        "q_block_size": bq,
        "kv_block_size": bk,
        "active_tiles": active_tiles,
        "total_causal_tiles": total_causal_tiles,
        "tile_density": round(tile_density, 6),
        "tile_sparsity_pct": round((1.0 - tile_density) * 100.0, 2),
        "hybrid_route": "dense_sdpa" if config.should_use_dense_prefill(seq_len) else "2d_block_sparse",
    }
    return out.to(q.dtype), stats
