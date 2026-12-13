"""Context-direction 2-stage Super-Block -> Micro-Block Indexer search with Full-Scan fallback.

Reduces Leader-layer Indexer scoring complexity at 64K-256K from O(N/r) to O(N/(r*S) + M_sb*S),
while providing:
  - Fixed-shape static super-block key cache (CUDA-Graph-friendly in-place updates)
  - Automatic fallback to exact Full Scan on short contexts or low coarse-stage confidence
  - Exact accuracy, compute-reduction, and cache-overhead diagnostics vs Full Scan.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SuperBlockConfig:
    """Configuration for 2-stage Super-Block -> Micro-Block search."""

    super_block_size: int = 16  # micro-blocks per super-block (S=16 & r=4 => 64 tokens/super-block)
    coarse_top_m_multiplier: float = 2.0  # M_sb = ceil((c_blks / S) * multiplier)
    min_blocks_for_twostage: int = 2048  # below this q_blk, fall back to exact Full Scan
    confidence_margin_threshold: float = 0.02  # normalized coarse separation threshold for fallback
    mandatory_sink_superblocks: int = 1
    recent_superblocks: int = 1
    pooling_mode: str = "mean"  # "mean" | "l2_mean"

    def __post_init__(self) -> None:
        if self.super_block_size < 2:
            raise ValueError(f"super_block_size must be >= 2, got {self.super_block_size}")
        if self.coarse_top_m_multiplier < 1.0:
            raise ValueError(f"coarse_top_m_multiplier must be >= 1.0, got {self.coarse_top_m_multiplier}")
        if self.pooling_mode not in ("mean", "l2_mean"):
            raise ValueError(f"Unsupported pooling_mode={self.pooling_mode!r}")


class StaticSuperBlockCache:
    """Fixed-shape Super-Block key cache synchronized with micro-block Indexer keys."""

    def __init__(
        self,
        *,
        active_layers: Sequence[int],
        max_micro_blocks: int,
        super_block_size: int,
        num_k_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        pooling_mode: str = "mean",
    ) -> None:
        self.active_layers = tuple(int(x) for x in active_layers)
        self.max_micro_blocks = int(max_micro_blocks)
        self.super_block_size = int(super_block_size)
        self.max_super_blocks = (self.max_micro_blocks + self.super_block_size - 1) // self.super_block_size + 1
        self.num_k_heads = int(num_k_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = device
        self.pooling_mode = str(pooling_mode)

        self._super_keys: dict[int, torch.Tensor] = {
            lid: torch.zeros(
                (1, self.num_k_heads, self.max_super_blocks, self.head_dim),
                dtype=dtype,
                device=device,
            )
            for lid in self.active_layers
        }

    def super_keys(self, layer_idx: int) -> torch.Tensor:
        return self._super_keys[int(layer_idx)]

    def reset(self) -> None:
        for t in self._super_keys.values():
            t.zero_()

    def _pool_group(self, group: torch.Tensor) -> torch.Tensor:
        # group: [1, Hk, ..., S, D]
        g_f32 = group.to(torch.float32)
        pooled = g_f32.mean(dim=-2)
        if self.pooling_mode == "l2_mean":
            orig_norm = g_f32.norm(dim=-1).mean(dim=-1, keepdim=True).clamp(min=1e-6)
            pooled = F.normalize(pooled, dim=-1) * orig_norm
        return pooled.to(self.dtype)

    @torch.no_grad()
    def prefill_from_micro_blocks(self, layer_idx: int, micro_block_keys: torch.Tensor, num_valid_blocks: int) -> torch.Tensor:
        """Build super-block keys from micro-block keys `[1, Hk, max_blocks, D]`."""
        lid = int(layer_idx)
        sb = self._super_keys[lid]
        sb.zero_()
        n_valid = int(num_valid_blocks)
        if n_valid <= 0:
            return sb
        s = self.super_block_size
        n_full_sb = n_valid // s
        used = n_full_sb * s
        if n_full_sb > 0:
            grouped = micro_block_keys[:, :, :used, :].view(1, self.num_k_heads, n_full_sb, s, self.head_dim)
            sb[:, :, :n_full_sb, :].copy_(self._pool_group(grouped))
        rem = n_valid - used
        if rem > 0:
            tail_grp = micro_block_keys[:, :, used:n_valid, :]
            sb[:, :, n_full_sb : n_full_sb + 1, :].copy_(self._pool_group(tail_grp.unsqueeze(2)))
        return sb

    @torch.no_grad()
    def decode_update_inplace(
        self,
        layer_idx: int,
        micro_block_keys: torch.Tensor,
        blk_idx: int,
    ) -> torch.Tensor:
        """Update the super-block containing `blk_idx` in-place from `micro_block_keys`."""
        lid = int(layer_idx)
        s = self.super_block_size
        sb_idx = int(blk_idx) // s
        start = sb_idx * s
        end = int(blk_idx) + 1
        grp = micro_block_keys[:, :, start:end, :]
        pooled = self._pool_group(grp.unsqueeze(2))  # [1, Hk, 1, D]
        self._super_keys[lid][:, :, sb_idx : sb_idx + 1, :].copy_(pooled)
        return self._super_keys[lid]

    def allocated_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._super_keys.values())

    def overhead_report(self, micro_cache_bytes: int) -> dict[str, Any]:
        sb_bytes = self.allocated_bytes()
        pct = (100.0 * sb_bytes / micro_cache_bytes) if micro_cache_bytes > 0 else 0.0
        return {
            "micro_cache_bytes": int(micro_cache_bytes),
            "superblock_cache_bytes": int(sb_bytes),
            "cache_overhead_pct": round(pct, 4),
            "super_block_size": self.super_block_size,
        }


@dataclass(frozen=True)
class SuperBlockSearchResult:
    pool_blocks: torch.Tensor  # [c_eff] int32 sorted descending by score
    selected_blocks: torch.Tensor  # [k_eff] int32 sorted descending by score
    used_fallback: bool
    fallback_reason: str | None
    confidence_score: float
    scored_blocks: int
    fullscan_blocks: int


def _score_blocks_exact(
    q_idx: torch.Tensor,  # [1, Hq, 1, D]
    keys: torch.Tensor,  # [1, Hk, N, D]
    w_idx: torch.Tensor,  # [1, Hq, 1] or [1, 1, Hq]
) -> torch.Tensor:
    """Compute ReLU-weighted Indexer block scores `[N]` in FP32."""
    q = q_idx[0, :, 0, :].to(torch.float32)  # [Hq, D]
    k = keys[0, 0, :, :].to(torch.float32)  # [N, D] (Hk=1 broadcast; if Hk>1 use mean/GQA)
    if keys.shape[1] > 1:
        hq = q.shape[0]
        hk = keys.shape[1]
        rep = max(1, hq // hk)
        k_exp = keys[0].to(torch.float32).repeat_interleave(rep, dim=0)  # [Hq, N, D]
        dots = torch.einsum("hd,hnd->hn", q, k_exp)
    else:
        dots = torch.matmul(q, k.transpose(0, 1))  # [Hq, N]
    w = w_idx.reshape(q.shape[0], 1).to(torch.float32)
    return (F.relu(dots) * w).sum(dim=0)  # [N]


class TwoStageSuperBlockSearcher:
    """Executes 2-stage Super-Block -> Micro-Block search with automatic Full-Scan fallback."""

    def __init__(self, config: SuperBlockConfig) -> None:
        self.config = config

    @torch.no_grad()
    def search_fullscan(
        self,
        q_idx: torch.Tensor,
        micro_keys: torch.Tensor,
        w_idx: torch.Tensor,
        *,
        q_blk: int,
        k_sel: int,
        c_sel: int,
        mandatory_sink_blocks: int = 1,
    ) -> SuperBlockSearchResult:
        if q_blk <= 0:
            empty = torch.empty((0,), dtype=torch.int32, device=q_idx.device)
            return SuperBlockSearchResult(empty, empty, True, "empty_prefix", 1.0, 0, 0)
        scores = _score_blocks_exact(q_idx, micro_keys[:, :, :q_blk, :], w_idx)
        if mandatory_sink_blocks > 0:
            sink_n = min(mandatory_sink_blocks, q_blk)
            scores[:sink_n] = scores.max() + 1e4
        c_eff = min(int(c_sel), q_blk)
        k_eff = min(int(k_sel), c_eff)
        pool = torch.topk(scores, k=c_eff, largest=True, sorted=True).indices.to(torch.int32)
        sel = pool[:k_eff]
        return SuperBlockSearchResult(
            pool_blocks=pool,
            selected_blocks=sel,
            used_fallback=True,
            fallback_reason="fullscan_direct",
            confidence_score=1.0,
            scored_blocks=int(q_blk),
            fullscan_blocks=int(q_blk),
        )

    @torch.no_grad()
    def search(
        self,
        q_idx: torch.Tensor,
        micro_keys: torch.Tensor,
        super_keys: torch.Tensor,
        w_idx: torch.Tensor,
        *,
        q_blk: int,
        k_sel: int,
        c_sel: int,
        mandatory_sink_blocks: int = 1,
        force_fullscan: bool = False,
    ) -> SuperBlockSearchResult:
        cfg = self.config
        if force_fullscan or q_blk < cfg.min_blocks_for_twostage:
            res = self.search_fullscan(
                q_idx,
                micro_keys,
                w_idx,
                q_blk=q_blk,
                k_sel=k_sel,
                c_sel=c_sel,
                mandatory_sink_blocks=mandatory_sink_blocks,
            )
            return SuperBlockSearchResult(
                pool_blocks=res.pool_blocks,
                selected_blocks=res.selected_blocks,
                used_fallback=True,
                fallback_reason="forced" if force_fullscan else "short_context",
                confidence_score=1.0,
                scored_blocks=res.scored_blocks,
                fullscan_blocks=res.fullscan_blocks,
            )

        s = cfg.super_block_size
        n_sb = (q_blk + s - 1) // s
        c_eff = min(int(c_sel), q_blk)
        k_eff = min(int(k_sel), c_eff)
        m_sb = max(
            cfg.mandatory_sink_superblocks + cfg.recent_superblocks + 1,
            int((c_eff + s - 1) // s * cfg.coarse_top_m_multiplier),
        )
        if m_sb >= n_sb:
            res = self.search_fullscan(
                q_idx, micro_keys, w_idx, q_blk=q_blk, k_sel=k_sel, c_sel=c_sel, mandatory_sink_blocks=mandatory_sink_blocks
            )
            return SuperBlockSearchResult(
                pool_blocks=res.pool_blocks,
                selected_blocks=res.selected_blocks,
                used_fallback=True,
                fallback_reason="coarse_covers_all",
                confidence_score=1.0,
                scored_blocks=res.scored_blocks,
                fullscan_blocks=res.fullscan_blocks,
            )

        # Stage 1: Coarse super-block scoring
        sb_scores = _score_blocks_exact(q_idx, super_keys[:, :, :n_sb, :], w_idx)
        sorted_sb, _ = torch.sort(sb_scores, descending=True)
        span = float((sorted_sb[0] - sorted_sb[-1]).item())
        top_mean = float(sorted_sb[:m_sb].mean().item())
        rest_mean = float(sorted_sb[m_sb:].mean().item())
        confidence = ((top_mean - rest_mean) / (span + 1e-6)) if span > 1e-6 else 0.0

        if confidence < cfg.confidence_margin_threshold:
            res = self.search_fullscan(
                q_idx, micro_keys, w_idx, q_blk=q_blk, k_sel=k_sel, c_sel=c_sel, mandatory_sink_blocks=mandatory_sink_blocks
            )
            return SuperBlockSearchResult(
                pool_blocks=res.pool_blocks,
                selected_blocks=res.selected_blocks,
                used_fallback=True,
                fallback_reason="low_confidence",
                confidence_score=round(confidence, 6),
                scored_blocks=int(n_sb + q_blk),
                fullscan_blocks=int(q_blk),
            )

        # Enforce mandatory sink and recent super-blocks
        sb_scores_sel = sb_scores.clone()
        boost = float(sb_scores.max().item()) + 1e4
        if cfg.mandatory_sink_superblocks > 0:
            sb_scores_sel[: min(cfg.mandatory_sink_superblocks, n_sb)] = boost
        if cfg.recent_superblocks > 0:
            sb_scores_sel[max(0, n_sb - cfg.recent_superblocks) :] = boost
        top_sbs = torch.topk(sb_scores_sel, k=m_sb, largest=True, sorted=False).indices  # [m_sb]

        # Stage 2: Expand selected super-blocks to micro-block candidates & fine score
        offsets = torch.arange(s, device=q_idx.device, dtype=torch.long)
        cand_blks = (top_sbs.to(torch.long).unsqueeze(1) * s + offsets.unsqueeze(0)).reshape(-1)
        cand_blks = cand_blks[cand_blks < q_blk]
        cand_keys = micro_keys.index_select(2, cand_blks)
        fine_scores = _score_blocks_exact(q_idx, cand_keys, w_idx)

        if mandatory_sink_blocks > 0:
            sink_mask = cand_blks < mandatory_sink_blocks
            if sink_mask.any():
                fine_scores = fine_scores.masked_fill(sink_mask, float(fine_scores.max().item()) + 1e4)

        c_take = min(c_eff, int(cand_blks.numel()))
        k_take = min(k_eff, c_take)
        top_local = torch.topk(fine_scores, k=c_take, largest=True, sorted=True).indices
        pool_blocks = cand_blks.index_select(0, top_local).to(torch.int32)
        sel_blocks = pool_blocks[:k_take]

        return SuperBlockSearchResult(
            pool_blocks=pool_blocks,
            selected_blocks=sel_blocks,
            used_fallback=False,
            fallback_reason=None,
            confidence_score=round(confidence, 6),
            scored_blocks=int(n_sb + cand_blks.numel()),
            fullscan_blocks=int(q_blk),
        )

    @torch.no_grad()
    def compare_vs_fullscan(
        self,
        q_idx: torch.Tensor,
        micro_keys: torch.Tensor,
        super_keys: torch.Tensor,
        w_idx: torch.Tensor,
        *,
        q_blk: int,
        k_sel: int,
        c_sel: int,
        mandatory_sink_blocks: int = 1,
        true_block_mass: torch.Tensor | None = None,
        micro_cache_bytes: int | None = None,
        super_cache_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Compare 2-stage search (with fallback) vs exact Full Scan on accuracy, compute, and cache."""
        full = self.search_fullscan(
            q_idx,
            micro_keys,
            w_idx,
            q_blk=q_blk,
            k_sel=k_sel,
            c_sel=c_sel,
            mandatory_sink_blocks=mandatory_sink_blocks,
        )
        two = self.search(
            q_idx,
            micro_keys,
            super_keys,
            w_idx,
            q_blk=q_blk,
            k_sel=k_sel,
            c_sel=c_sel,
            mandatory_sink_blocks=mandatory_sink_blocks,
        )
        topk_rec = (
            float(torch.isin(full.selected_blocks, two.selected_blocks).float().mean().item())
            if full.selected_blocks.numel() > 0
            else 1.0
        )
        topc_rec = (
            float(torch.isin(full.pool_blocks, two.pool_blocks).float().mean().item())
            if full.pool_blocks.numel() > 0
            else 1.0
        )
        compute_ratio = (two.scored_blocks / full.fullscan_blocks) if full.fullscan_blocks > 0 else 1.0
        out: dict[str, Any] = {
            "q_blk": int(q_blk),
            "used_fallback": two.used_fallback,
            "fallback_reason": two.fallback_reason,
            "confidence_score": two.confidence_score,
            "topk_recall_vs_fullscan": round(topk_rec, 6),
            "topc_recall_vs_fullscan": round(topc_rec, 6),
            "scored_blocks_twostage": two.scored_blocks,
            "scored_blocks_fullscan": full.fullscan_blocks,
            "compute_ratio_vs_fullscan": round(compute_ratio, 6),
            "compute_savings_pct": round((1.0 - compute_ratio) * 100.0, 2),
        }
        if true_block_mass is not None and q_blk > 0:
            amr_full = float(true_block_mass.index_select(0, full.selected_blocks.to(torch.long)).sum().item())
            amr_two = float(true_block_mass.index_select(0, two.selected_blocks.to(torch.long)).sum().item())
            out["amr_fullscan"] = round(amr_full, 6)
            out["amr_twostage"] = round(amr_two, 6)
            out["amr_retention_ratio"] = round(amr_two / max(amr_full, 1e-8), 6)
        if micro_cache_bytes is not None and super_cache_bytes is not None:
            out["micro_cache_bytes"] = int(micro_cache_bytes)
            out["superblock_cache_bytes"] = int(super_cache_bytes)
            out["cache_overhead_pct"] = round(
                (100.0 * super_cache_bytes / micro_cache_bytes) if micro_cache_bytes > 0 else 0.0, 4
            )
        return out
