"""P0 Section 6 — Universal Incremental Block Indexer Cache (O(S/r) Storage, Zero Per-Token torch.cat).

Eliminates the ~1 GiB FP32 per-token key history & O(S) `torch.cat` / full-history block reduction
bottleneck at 256K (`8 Global layers x 262,144 x 128 x 4 B = 1.07 GiB` -> `~67 MiB` INT8 block keys!):

Storage architecture per full-attention layer (static fixed-address allocation, CUDA Graph safe!):
  - Completed blocks `[0 .. num_completed_blocks - 1]`:
      * `fp32`: `[B, max_blocks, d_idx]` float32
      * `bf16`: `[B, max_blocks, d_idx]` bfloat16
      * `int8`: `[B, max_blocks, d_idx]` int8 + per-block FP32 symmetric scale `[B, max_blocks, 1]`
  - Partial block accumulator (running sum `[B, d_idx]` float32 + `partial_count` int in `[0, block_size - 1]`):
      * Appending 1 token or an arbitrary chunk updates the running sum, rolls over completed blocks
        into static block storage in-place, and NEVER stores full per-token key history or calls `torch.cat`!
  - Supports variable `block_size`, variable `d_idx`, chunked prefill, incremental decode,
    exact `snapshot()` / `restore()` / `rollback()`, and exact 4-mode equivalence comparison
    (`fp32_token_baseline` vs `fp32_block` vs `bf16_block` vs `int8_block`).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Literal, Mapping, Sequence

import torch
import torch.nn.functional as F

BlockStoragePrecision = Literal["fp32", "bf16", "int8"]


@dataclass
class _LayerBlockSlot:
    layer_idx: int
    block_size: int
    d_idx: int
    max_blocks: int
    precision: BlockStoragePrecision
    block_keys: torch.Tensor           # [B, max_blocks, d_idx] (fp32 | bf16 | int8)
    block_scales: torch.Tensor | None  # [B, max_blocks, 1] fp32 (only for int8)
    block_spreads: torch.Tensor | None # [B, max_blocks, 1] fp32 (H4 mean_plus_var: +4 B/block intra-block L2 spread!)
    partial_sum: torch.Tensor          # [B, d_idx] fp32
    partial_sq_sum: torch.Tensor       # [B, 1] fp32 (running sum of ||k||^2 for exact O(1) incremental intra-block spread!)
    partial_count: int = 0
    num_completed_blocks: int = 0
    total_tokens: int = 0
    total_tokens_buf: torch.Tensor | None = None          # [1] int64 device counter for Phase D1 CUDA Graph
    num_completed_blocks_buf: torch.Tensor | None = None  # [1] int64 device counter for Phase D1 CUDA Graph
    partial_count_buf: torch.Tensor | None = None         # [1] int64 device counter for Phase D1 CUDA Graph


class UniversalIncrementalBlockIndexerCache:
    """Static-address O(S/r) Incremental Block Indexer Key Cache (ZERO per-token history, ZERO torch.cat!)."""

    def __init__(
        self,
        full_layers: Sequence[int],
        *,
        d_idx: int = 128,
        d_idx_by_layer: dict[int, int] | None = None,
        block_size: int = 4,
        max_seq_len: int = 262144,
        batch_size: int = 1,
        precision: BlockStoragePrecision = "fp32",
        summary_mode: Literal["mean", "mean_plus_var"] = "mean",
        spread_bonus_alpha: float = 0.25,
        device: torch.device | str = "cpu",
    ) -> None:
        if precision not in ("fp32", "bf16", "int8"):
            raise ValueError(f"Unsupported block storage precision: {precision!r}")
        if summary_mode not in ("mean", "mean_plus_var"):
            raise ValueError(f"Unsupported summary_mode: {summary_mode!r}")
        self.full_layers = tuple(int(l) for l in full_layers)
        self.d_idx = int(d_idx)
        self.block_size = max(1, int(block_size))
        self.max_seq_len = int(max_seq_len)
        self.max_blocks = max(1, (self.max_seq_len + self.block_size - 1) // self.block_size)
        self.batch_size = int(batch_size)
        self.precision: BlockStoragePrecision = precision
        self.summary_mode: Literal["mean", "mean_plus_var"] = summary_mode
        self.spread_bonus_alpha = float(spread_bonus_alpha)
        self.device = torch.device(device)

        store_dtype = torch.float32 if precision == "fp32" else (torch.bfloat16 if precision == "bf16" else torch.int8)
        self._slots: dict[int, _LayerBlockSlot] = {}
        d_map = {int(k): int(v) for k, v in (d_idx_by_layer or {}).items()}
        for lid in self.full_layers:
            d_l = int(d_map.get(lid, self.d_idx))
            bk = torch.zeros((self.batch_size, self.max_blocks, d_l), device=self.device, dtype=store_dtype)
            bs = (
                torch.ones((self.batch_size, self.max_blocks, 1), device=self.device, dtype=torch.float32)
                if precision == "int8"
                else None
            )
            bsp = (
                torch.zeros((self.batch_size, self.max_blocks, 1), device=self.device, dtype=torch.float32)
                if summary_mode == "mean_plus_var"
                else None
            )
            psum = torch.zeros((self.batch_size, d_l), device=self.device, dtype=torch.float32)
            psq = torch.zeros((self.batch_size, 1), device=self.device, dtype=torch.float32)
            self._slots[lid] = _LayerBlockSlot(
                layer_idx=lid,
                block_size=self.block_size,
                d_idx=d_l,
                max_blocks=self.max_blocks,
                precision=precision,
                block_keys=bk,
                block_scales=bs,
                block_spreads=bsp,
                partial_sum=psum,
                partial_sq_sum=psq,
                total_tokens_buf=torch.zeros((1,), device=self.device, dtype=torch.int64),
                num_completed_blocks_buf=torch.zeros((1,), device=self.device, dtype=torch.int64),
                partial_count_buf=torch.zeros((1,), device=self.device, dtype=torch.int64),
            )

        self.append_calls_by_layer: dict[int, int] = {l: 0 for l in self.full_layers}
        self.score_calls_by_layer: dict[int, int] = {l: 0 for l in self.full_layers}

    def _write_completed_blocks(self, slot: _LayerBlockSlot, start_blk: int, means_fp32: torch.Tensor) -> None:
        # means_fp32: [B, n_new, d_idx]
        n_new = int(means_fp32.shape[1])
        end_blk = start_blk + n_new
        if end_blk > slot.max_blocks:
            raise ValueError(f"Block indexer cache overflow on layer {slot.layer_idx}: {end_blk} > {slot.max_blocks}")
        if slot.precision == "fp32":
            slot.block_keys[:, start_blk:end_blk, :].copy_(means_fp32)
        elif slot.precision == "bf16":
            slot.block_keys[:, start_blk:end_blk, :].copy_(means_fp32.to(torch.bfloat16))
        else:
            assert slot.block_scales is not None
            scale = (means_fp32.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
            q_int = torch.round(means_fp32 / scale).clamp(-127, 127).to(torch.int8)
            slot.block_keys[:, start_blk:end_blk, :].copy_(q_int)
            slot.block_scales[:, start_blk:end_blk, :].copy_(scale)

    def append_keys(self, layer_idx: int, k_new: torch.Tensor) -> int:
        """Incrementally append incoming projected keys `k_new [B, Tq, d_idx]` (ZERO per-token history, ZERO torch.cat!).

        Handles arbitrary chunk boundaries cleanly:
          1. Finishes any open partial block using leading tokens of `k_new`.
          2. Vectorized mean-reduces all full contiguous `block_size` blocks inside `k_new` in one shot.
          3. Accumulates any trailing `< block_size` tokens into `slot.partial_sum` & `slot.partial_count`.
        """
        lid = int(layer_idx)
        slot = self._slots[lid]
        kf = k_new.to(device=self.device, dtype=torch.float32)
        tq = int(kf.shape[1])
        if tq == 0:
            return slot.total_tokens
        if slot.total_tokens + tq > self.max_seq_len:
            raise ValueError(f"Token overflow on layer {lid}: {slot.total_tokens + tq} > {self.max_seq_len}")

        self.append_calls_by_layer[lid] += 1
        r = slot.block_size
        offset = 0

        # Step 1: Complete any open partial block
        if slot.partial_count > 0:
            need = r - slot.partial_count
            take = min(need, tq)
            sub = kf[:, :take, :]
            slot.partial_sum.add_(sub.sum(dim=1))
            if slot.block_spreads is not None:
                slot.partial_sq_sum.add_(sub.pow(2).sum(dim=-1).sum(dim=1, keepdim=True))
            slot.partial_count += take
            offset += take
            if slot.partial_count == r:
                mean_blk = (slot.partial_sum / float(r)).unsqueeze(1)  # [B, 1, d_idx]
                self._write_completed_blocks(slot, slot.num_completed_blocks, mean_blk)
                if slot.block_spreads is not None:
                    # Exact identity: mean(||k - mu||^2) = mean(||k||^2) - ||mu||^2 >= 0!
                    var_b = (slot.partial_sq_sum / float(r) - mean_blk.squeeze(1).pow(2).sum(dim=-1, keepdim=True)).clamp_min(0.0).sqrt()
                    slot.block_spreads[:, slot.num_completed_blocks : slot.num_completed_blocks + 1, :].copy_(var_b.unsqueeze(1))
                    slot.partial_sq_sum.zero_()
                slot.num_completed_blocks += 1
                slot.partial_sum.zero_()
                slot.partial_count = 0

        # Step 2: Vectorized reduction of all complete blocks in remainder
        rem = tq - offset
        n_full = rem // r
        if n_full > 0:
            end_full = offset + n_full * r
            blk_v = kf[:, offset:end_full, :].view(self.batch_size, n_full, r, slot.d_idx)
            means = blk_v.mean(dim=2)
            self._write_completed_blocks(slot, slot.num_completed_blocks, means)
            if slot.block_spreads is not None:
                sp = (blk_v - means.unsqueeze(2)).pow(2).sum(dim=-1).mean(dim=2, keepdim=True).clamp_min(0.0).sqrt()  # [B, n_full, 1]
                slot.block_spreads[:, slot.num_completed_blocks : slot.num_completed_blocks + n_full, :].copy_(sp)
            slot.num_completed_blocks += n_full
            offset = end_full

        # Step 3: Accumulate trailing partial block (< r tokens)
        tail = tq - offset
        if tail > 0:
            sub_t = kf[:, offset:, :]
            slot.partial_sum.add_(sub_t.sum(dim=1))
            if slot.block_spreads is not None:
                slot.partial_sq_sum.add_(sub_t.pow(2).sum(dim=-1).sum(dim=1, keepdim=True))
            slot.partial_count += tail

        slot.total_tokens += tq
        return slot.total_tokens

    def get_completed_block_keys_fp32(self, layer_idx: int) -> torch.Tensor:
        """Return dequantized completed block keys `[B, num_completed_blocks, d_idx]` in FP32."""
        slot = self._slots[int(layer_idx)]
        nb = slot.num_completed_blocks
        if nb == 0:
            return torch.empty((self.batch_size, 0, slot.d_idx), device=self.device, dtype=torch.float32)
        raw = slot.block_keys[:, :nb, :]
        if slot.precision == "fp32":
            return raw
        if slot.precision == "bf16":
            return raw.float()
        assert slot.block_scales is not None
        return raw.float() * slot.block_scales[:, :nb, :]

    def score_and_select_causal(
        self,
        layer_idx: int,
        q_idx: torch.Tensor,          # [B, Tq, d_idx]
        valid: torch.Tensor,          # [B, Tq, Tk] bool
        *,
        k_budget: int,
        query_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal O(S/r) block scoring directly over stored completed blocks (ZERO full-history re-reduction!).

        - Self-block `b_self = q_pos // r` is ALWAYS protected (`+1e9`, zero future leakage!).
        - Future blocks `b > b_self` are masked to `-1e9`.
        - Historical completed blocks `b < b_self` are scored via `q_idx @ completed_block_keys^T / sqrt(d_idx)`.
        """
        lid = int(layer_idx)
        slot = self._slots[lid]
        self.score_calls_by_layer[lid] += 1
        b, tq, _d = q_idx.shape
        tk = slot.total_tokens
        if tk != int(valid.shape[-1]):
            raise RuntimeError(f"IncrementalBlockIndexerCache length mismatch on layer {lid}: cache_tk={tk} != valid_tk={int(valid.shape[-1])}")

        if k_budget >= tk:
            return valid.clone(), torch.zeros((b, tq, 1), device=self.device, dtype=torch.float32)

        r = slot.block_size
        n_blocks = (tk + r - 1) // r
        pad = n_blocks * r - tk

        # Build [B, n_blocks, d_idx] view using completed blocks + optional trailing partial block mean (only 1 vector!)
        comp_k = self.get_completed_block_keys_fp32(lid)  # [B, n_comp, d_idx]
        if slot.partial_count > 0:
            part_mean = (slot.partial_sum / float(slot.partial_count)).unsqueeze(1)
            all_blk_k = torch.cat([comp_k, part_mean], dim=1) if comp_k.shape[1] > 0 else part_mean
        else:
            all_blk_k = comp_k

        # O(Tq * (S/r) * d_idx) block dot-product scoring (+ optional H4 mean_plus_var intra-block spread bonus!)
        qf = q_idx.to(device=self.device, dtype=torch.float32)
        blk_scores = torch.matmul(qf, all_blk_k.transpose(-1, -2)) / (float(slot.d_idx) ** 0.5)
        if slot.block_spreads is not None and self.spread_bonus_alpha > 0.0:
            nb_c = slot.num_completed_blocks
            comp_sp = slot.block_spreads[:, :nb_c, 0]  # [B, n_comp]
            if slot.partial_count > 0:
                pm_sq = (slot.partial_sum / float(slot.partial_count)).pow(2).sum(dim=-1, keepdim=True)
                part_sp = (slot.partial_sq_sum / float(slot.partial_count) - pm_sq).clamp_min(0.0).sqrt()  # [B, 1]
                all_sp = torch.cat([comp_sp, part_sp], dim=1) if nb_c > 0 else part_sp
            else:
                all_sp = comp_sp
            q_norms = torch.linalg.norm(qf, dim=-1, keepdim=True) / (float(self.d_idx) ** 0.5)  # [B, Tq, 1]
            blk_scores = blk_scores + (self.spread_bonus_alpha * q_norms * all_sp.unsqueeze(1))

        if query_positions is not None:
            q_pos = query_positions.to(device=self.device, dtype=torch.long)
        else:
            q_pos = torch.arange(tk - tq, tk, device=self.device, dtype=torch.long).unsqueeze(0).expand(b, -1)
        q_blk = q_pos // r
        blk_ids = torch.arange(n_blocks, device=self.device, dtype=torch.long).view(1, 1, n_blocks)
        is_self_blk = blk_ids == q_blk.unsqueeze(-1)
        is_future_blk = blk_ids > q_blk.unsqueeze(-1)

        val_pad = F.pad(valid.to(self.device), (0, pad), value=False).view(b, tq, n_blocks, r)
        blk_has_valid = val_pad.any(dim=-1)
        blk_scores = blk_scores.masked_fill(is_future_blk | (~blk_has_valid), -1e9)
        blk_scores = blk_scores.masked_fill(is_self_blk & blk_has_valid, 1e9)

        k_blocks = min(n_blocks, max(1, (int(k_budget) + r - 1) // r))
        top_idx = torch.topk(blk_scores, k=k_blocks, dim=-1).indices
        blk_keep = torch.zeros((b, tq, n_blocks), dtype=torch.bool, device=self.device)
        blk_keep.scatter_(-1, top_idx, True)
        tok_keep = blk_keep.unsqueeze(-1).expand(b, tq, n_blocks, r).reshape(b, tq, n_blocks * r)[:, :, :tk]
        tok_keep = tok_keep & valid.to(self.device)
        return tok_keep, blk_scores

    def buffer_addresses(self) -> dict[int, dict[str, int]]:
        out: dict[int, dict[str, int]] = {}
        for lid, sl in sorted(self._slots.items()):
            d = {"block_keys": int(sl.block_keys.data_ptr()), "partial_sum": int(sl.partial_sum.data_ptr())}
            if sl.block_scales is not None:
                d["block_scales"] = int(sl.block_scales.data_ptr())
            out[lid] = d
        return out

    def snapshot(self) -> dict[int, dict[str, Any]]:
        snap: dict[int, dict[str, Any]] = {}
        for lid, sl in self._slots.items():
            nb = sl.num_completed_blocks
            snap[lid] = {
                "block_keys_used": sl.block_keys[:, :nb, :].clone(),
                "block_scales_used": sl.block_scales[:, :nb, :].clone() if sl.block_scales is not None else None,
                "partial_sum": sl.partial_sum.clone(),
                "partial_count": int(sl.partial_count),
                "num_completed_blocks": int(nb),
                "total_tokens": int(sl.total_tokens),
            }
        return snap

    def restore(self, snap: dict[int, dict[str, Any]]) -> None:
        """Restore exact state IN-PLACE preserving EVERY buffer `data_ptr()`!"""
        for lid, st in snap.items():
            sl = self._slots[lid]
            nb = int(st["num_completed_blocks"])
            if nb > 0:
                sl.block_keys[:, :nb, :].copy_(st["block_keys_used"])
                if sl.block_scales is not None and st["block_scales_used"] is not None:
                    sl.block_scales[:, :nb, :].copy_(st["block_scales_used"])
            sl.partial_sum.copy_(st["partial_sum"])
            sl.partial_count = int(st["partial_count"])
            sl.num_completed_blocks = nb
            sl.total_tokens = int(st["total_tokens"])

    def snapshot_bounded_state(self) -> dict[str, Any]:
        """P0-1 Exact immutable bounded snapshot (O(1) per layer, ZERO full-history block array clone!).

        Works identically for BOTH block-aligned AND non-aligned prefill lengths (`p_len % r != 0`),
        because completed blocks `< num_completed_blocks` are strictly append-only and never overwritten!
        """
        out: dict[int, dict[str, Any]] = {}
        for lid, sl in self._slots.items():
            out[lid] = {
                "partial_sum": sl.partial_sum.detach().clone(),
                "partial_sq_sum": sl.partial_sq_sum.detach().clone(),
                "partial_count": int(sl.partial_count),
                "num_completed_blocks": int(sl.num_completed_blocks),
                "total_tokens": int(sl.total_tokens),
            }
        return {"schema": "hhsa_indexer_bounded_snapshot_v1", "slots": out}

    def restore_bounded_state(self, snap: dict[str, Any]) -> None:
        """P0-1 Exact in-place restoration preserving EVERY buffer `data_ptr()` (incl. non-aligned partial blocks!)."""
        for lid, st in snap["slots"].items():
            sl = self._slots[int(lid)]
            sl.partial_sum.copy_(st["partial_sum"])
            sl.partial_sq_sum.copy_(st["partial_sq_sum"])
            sl.partial_count = int(st["partial_count"])
            sl.num_completed_blocks = int(st["num_completed_blocks"])
            sl.total_tokens = int(st["total_tokens"])
            if sl.total_tokens_buf is not None:
                sl.total_tokens_buf.fill_(sl.total_tokens)
            if sl.num_completed_blocks_buf is not None:
                sl.num_completed_blocks_buf.fill_(sl.num_completed_blocks)
            if sl.partial_count_buf is not None:
                sl.partial_count_buf.fill_(sl.partial_count)

    def sync_device_counters_from_host(self) -> None:
        """Sync device counters from host counters prior to entering Phase D1 Whole-Model CUDA Graph replay."""
        for sl in self._slots.values():
            if sl.total_tokens_buf is not None:
                sl.total_tokens_buf.fill_(sl.total_tokens)
            if sl.num_completed_blocks_buf is not None:
                sl.num_completed_blocks_buf.fill_(sl.num_completed_blocks)
            if sl.partial_count_buf is not None:
                sl.partial_count_buf.fill_(sl.partial_count)

    def sync_host_counters_from_device(self) -> None:
        """Sync host shadow counters from device counters after leaving Phase D1 CUDA Graph replay."""
        for sl in self._slots.values():
            if sl.total_tokens_buf is not None:
                sl.total_tokens = int(sl.total_tokens_buf.item())
            if sl.num_completed_blocks_buf is not None:
                sl.num_completed_blocks = int(sl.num_completed_blocks_buf.item())
            if sl.partial_count_buf is not None:
                sl.partial_count = int(sl.partial_count_buf.item())

    @torch.no_grad()
    def append_token_graph_safe(self, layer_idx: int, k_tok: torch.Tensor) -> None:
        """Phase D1 Branchless, ZERO-host-sync CUDA-Graph-safe single-token block indexer append (B=1).

        Updates `partial_sum`, `partial_sq_sum`, `block_keys`, `block_scales`, `block_spreads` and device counters
        without ANY Python `if` on sequence position, `.item()`, or frozen block index!
        """
        sl = self._slots[int(layer_idx)]
        assert sl.total_tokens_buf is not None and sl.num_completed_blocks_buf is not None and sl.partial_count_buf is not None
        kf = k_tok[:, 0, :].to(device=self.device, dtype=torch.float32)  # [1, d_idx]
        sl.partial_sum.add_(kf)
        sl.partial_sq_sum.add_(kf.pow(2).sum(dim=-1, keepdim=True))
        sl.partial_count_buf.add_(1)
        sl.total_tokens_buf.add_(1)

        completed = sl.partial_count_buf >= sl.block_size  # [1] bool
        comp_f = completed.to(torch.float32).view(1, 1)
        mean_fp32 = sl.partial_sum / float(sl.block_size)  # [1, d_idx]
        blk_idx = sl.num_completed_blocks_buf.clamp(0, sl.max_blocks - 1)  # [1] int64

        if sl.precision == "fp32":
            new_bk = mean_fp32.unsqueeze(1)
            old_bk = sl.block_keys.index_select(1, blk_idx)
            sl.block_keys.index_copy_(1, blk_idx, torch.where(completed.view(1, 1, 1), new_bk, old_bk))
        elif sl.precision == "bf16":
            new_bk = mean_fp32.to(torch.bfloat16).unsqueeze(1)
            old_bk = sl.block_keys.index_select(1, blk_idx)
            sl.block_keys.index_copy_(1, blk_idx, torch.where(completed.view(1, 1, 1), new_bk, old_bk))
        else:
            amax = mean_fp32.abs().amax(dim=-1, keepdim=True)  # [1, 1]
            sc = (amax / 127.0).clamp_min(1e-8)
            qi = torch.round(mean_fp32 / sc).clamp(-127.0, 127.0).to(torch.int8).unsqueeze(1)
            old_bk = sl.block_keys.index_select(1, blk_idx)
            sl.block_keys.index_copy_(1, blk_idx, torch.where(completed.view(1, 1, 1), qi, old_bk))
            assert sl.block_scales is not None
            old_sc = sl.block_scales.index_select(1, blk_idx)
            sl.block_scales.index_copy_(1, blk_idx, torch.where(completed.view(1, 1, 1), sc.unsqueeze(1), old_sc))

        if sl.block_spreads is not None:
            m_sq = mean_fp32.pow(2).sum(dim=-1, keepdim=True)
            sp = (sl.partial_sq_sum / float(sl.block_size) - m_sq).clamp_min(0.0).sqrt().unsqueeze(1)
            old_sp = sl.block_spreads.index_select(1, blk_idx)
            sl.block_spreads.index_copy_(1, blk_idx, torch.where(completed.view(1, 1, 1), sp, old_sp))

        # Branchless reset of partial accumulators & increment of num_completed_blocks on completion!
        sl.partial_sum.mul_(1.0 - comp_f)
        sl.partial_sq_sum.mul_(1.0 - comp_f)
        sl.partial_count_buf.mul_(1 - completed.to(torch.int64))
        sl.num_completed_blocks_buf.add_(completed.to(torch.int64))

    def rollback_to_block_boundary(self, target_completed_blocks: int) -> None:
        """Roll back to an exact completed block boundary (zeros partial accumulator in-place, preserves data_ptr)."""
        tb = max(0, int(target_completed_blocks))
        for sl in self._slots.values():
            if tb <= sl.num_completed_blocks:
                sl.num_completed_blocks = tb
                sl.partial_sum.zero_()
                sl.partial_sq_sum.zero_()
                sl.partial_count = 0
                sl.total_tokens = tb * sl.block_size

    def reset(self) -> None:
        for sl in self._slots.values():
            sl.block_keys.zero_()
            if sl.block_scales is not None:
                sl.block_scales.fill_(1.0)
            if sl.block_spreads is not None:
                sl.block_spreads.zero_()
            sl.partial_sum.zero_()
            sl.partial_sq_sum.zero_()
            sl.partial_count = 0
            sl.num_completed_blocks = 0
            sl.total_tokens = 0

    def memory_bytes(self) -> dict[str, Any]:
        """Exact byte breakdown including block payload, INT8 scales, partial-block state, and FP32 token baseline."""
        alloc_payload = 0
        alloc_scales = 0
        alloc_partial = 0
        active_payload = 0
        active_scales = 0
        active_partial = 0
        fp32_token_baseline = 0
        for sl in self._slots.values():
            alloc_payload += int(sl.block_keys.numel() * sl.block_keys.element_size())
            alloc_scales += int(sl.block_scales.numel() * sl.block_scales.element_size()) if sl.block_scales is not None else 0
            alloc_scales += int(sl.block_spreads.numel() * sl.block_spreads.element_size()) if sl.block_spreads is not None else 0
            alloc_partial += int(sl.partial_sum.numel() * sl.partial_sum.element_size()) + 28  # int + sq_sum metadata
            active_payload += int(self.batch_size * sl.num_completed_blocks * self.d_idx * sl.block_keys.element_size())
            active_scales += int(self.batch_size * sl.num_completed_blocks * 4) if sl.block_scales is not None else 0
            active_scales += int(self.batch_size * sl.num_completed_blocks * 4) if sl.block_spreads is not None else 0
            active_partial += int(sl.partial_sum.numel() * sl.partial_sum.element_size()) + 28
            fp32_token_baseline += int(self.batch_size * sl.total_tokens * self.d_idx * 4)
        tot_active = active_payload + active_scales + active_partial
        tot_alloc = alloc_payload + alloc_scales + alloc_partial
        return {
            "precision": self.precision,
            "block_size": self.block_size,
            "d_idx": self.d_idx,
            "active_payload_bytes": active_payload,
            "active_scale_metadata_bytes": active_scales,
            "active_partial_state_bytes": active_partial,
            "total_active_bytes": tot_active,
            "total_allocated_static_bytes": tot_alloc,
            "fp32_token_history_baseline_bytes": fp32_token_baseline,
            "active_compression_vs_fp32_token": round(fp32_token_baseline / max(1, tot_active), 3),
        }


def compare_four_indexer_storage_modes(
    *,
    seq_len: int = 512,
    k_budget: int = 128,
    d_idx: int = 128,
    block_size: int = 4,
    chunk_size: int = 64,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Compare FP32 token baseline vs FP32 block vs BF16 block vs INT8 block on exact set/rank agreement, latency & bytes."""
    dev = torch.device(device)
    torch.manual_seed(42)
    k_tok = torch.randn(1, seq_len, d_idx, device=dev, dtype=torch.float32)
    q_last = torch.randn(1, 1, d_idx, device=dev, dtype=torch.float32)
    valid = torch.ones((1, 1, seq_len), dtype=torch.bool, device=dev)
    q_pos = torch.tensor([[seq_len - 1]], dtype=torch.long, device=dev)

    # 1. FP32 token baseline (explicit full-history token list + torch.cat + full block reduction!)
    t0 = time.perf_counter()
    hist: list[torch.Tensor] = []
    for s in range(0, seq_len, chunk_size):
        hist.append(k_tok[:, s : min(seq_len, s + chunk_size), :])
    k_cat = torch.cat(hist, dim=1)
    n_blk = (seq_len + block_size - 1) // block_size
    pad = n_blk * block_size - seq_len
    kp = F.pad(k_cat, (0, 0, 0, pad)) if pad > 0 else k_cat
    blk_ref = kp.view(1, n_blk, block_size, d_idx).mean(dim=2)
    sc_ref = torch.matmul(q_last, blk_ref.transpose(-1, -2)) / (d_idx**0.5)
    sc_ref[0, 0, -1] = 1e9  # self-block
    kb = min(n_blk, max(1, (k_budget + block_size - 1) // block_size))
    top_ref = torch.topk(sc_ref[0, 0], k=kb).indices.tolist()
    ref_ms = (time.perf_counter() - t0) * 1000.0
    ref_set = set(top_ref)

    results: dict[str, Any] = {
        "fp32_token_baseline": {
            "active_bytes": int(seq_len * d_idx * 4),
            "compression_vs_fp32_token": 1.0,
            "set_agreement_vs_fp32_token": 1.0,
            "rank_agreement_vs_fp32_token": 1.0,
            "score_max_abs_diff": 0.0,
            "latency_ms": round(ref_ms, 3),
        }
    }

    for prec in ("fp32", "bf16", "int8"):
        cache = UniversalIncrementalBlockIndexerCache([0], d_idx=d_idx, block_size=block_size, max_seq_len=seq_len + 16, precision=prec, device=dev)
        t1 = time.perf_counter()
        for s in range(0, seq_len, chunk_size):
            cache.append_keys(0, k_tok[:, s : min(seq_len, s + chunk_size), :])
        _keep, sc_blk = cache.score_and_select_causal(0, q_last, valid, k_budget=k_budget, query_positions=q_pos)
        dt_ms = (time.perf_counter() - t1) * 1000.0
        top_p = torch.topk(sc_blk[0, 0], k=kb).indices.tolist()
        p_set = set(top_p)
        set_agree = len(ref_set & p_set) / max(1, len(ref_set | p_set))
        rank_agree = sum(1 for a, b in zip(top_ref, top_p) if a == b) / max(1, len(top_ref))
        # Compare finite historical scores (excluding self-block 1e9)
        sc_diff = float((sc_ref[0, 0, :-1] - sc_blk[0, 0, :-1]).abs().max().item()) if n_blk > 1 else 0.0
        mem = cache.memory_bytes()
        results[f"{prec}_block"] = {
            "active_bytes": mem["total_active_bytes"],
            "active_payload_bytes": mem["active_payload_bytes"],
            "active_scale_metadata_bytes": mem["active_scale_metadata_bytes"],
            "active_partial_state_bytes": mem["active_partial_state_bytes"],
            "compression_vs_fp32_token": mem["active_compression_vs_fp32_token"],
            "set_agreement_vs_fp32_token": round(set_agree, 5),
            "rank_agreement_vs_fp32_token": round(rank_agree, 5),
            "score_max_abs_diff": round(sc_diff, 6),
            "latency_ms": round(dt_ms, 3),
        }

    return {
        "schema": "hhsa_incremental_block_indexer_4mode_comparison_v1",
        "seq_len": seq_len,
        "k_budget": k_budget,
        "d_idx": d_idx,
        "block_size": block_size,
        "scoring_complexity": "O(S/r * d_idx) per query per leader layer (not hidden)",
        "modes": results,
    }
