"""Request AL Track B — Competing Exact Fused Routing Implementations (`R0..R5`) + Approximate Baseline (`R6`).

Implements and benchmarks 7 distinct routing engines with STRICT separation between exact (`R0..R5`)
and approximate (`R6`) methods:
  - `R0_ref`          : Existing INT8 block score kernel + 30-launch PyTorch `lexicographic_topk_indices`.
  - `R1_opt_score`    : High-occupancy coalesced Triton INT8 block score (`BLOCK_B=128`) + existing PyTorch Top-K.
  - `R2_fused_key64`  : ONE Triton kernel fusing score + mask + sanitize + exact IEEE-754 `int64 key64` + `torch.topk`.
  - `R3_monolithic`   : Single-CTA monolithic Triton kernel fusing score + key64 + exact radix select + compact (`AL-H4`).
  - `R4_hierarchical` : Two-stage exact parallel tile Top-K (`K_loc = min(tile, K)`) + global exact merge.
  - `R5_exact_radix`  : Two-kernel exact parallel score+key64+1024-bin histogram (`32` CTAs) + 1-CTA exact 4-bit
                        radix threshold refinement & compaction (ZERO `torch.topk`, 100% set-exact, CUDA-Graph safe!).
  - `R6_approx_2x`    : EXPLICITLY APPROXIMATE 2x superblock coarsened selection (isolated baseline; NEVER inherits exact quality!).

Exactness contract (`R0..R5`):
  Preserves `lexicographic_topk_indices` 3-level `(tier, exact_float32_score, larger_pos)` order bit-for-bit:
    - Tier 2: valid & protected (`u32_eff = 0`, breaks ties by LARGER `pos`).
    - Tier 1: valid & non-protected (exact IEEE-754 `float32` total order, `-0.0 == +0.0`, non-finite -> `-3.4e38`,
              breaks exact score ties by LARGER `pos`).
    - Tier 0: invalid (`~valid`, always ranked strictly below every valid slot).
  Because every block index `pos in [0, N-1]` is unique, `key64` has ZERO ties, so the exact `K`-th largest
  `key64` threshold is mathematically unique!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from hhsa.kernels.accelerated_hierarchical_decode import (
    KernelInvocationLedger,
    lexicographic_topk_indices,
    score_int8_block_indexer_fast,
)

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

EXACT_ROUTING_ENGINES = (
    "R0_ref",
    "R1_opt_score",
    "R2_fused_key64",
    "R3_monolithic",
    "R4_hierarchical",
    "R5_exact_radix",
    "R5b_exact_radix",
)
ALL_ROUTING_ENGINES = EXACT_ROUTING_ENGINES + ("R6_approx_2x",)


@dataclass
class FusedRoutingWorkspace:
    """Preallocated static GPU workspace reused across all leader layers inside Whole-Model CUDA Graph."""

    max_blocks: int
    key64_buf: torch.Tensor     # [max_blocks] int64
    hist_buf: torch.Tensor      # [1024] int32 (auto-zeroed by R5 Kernel 2)
    hist4096_buf: torch.Tensor  # [4096] int32 (auto-zeroed by R5b Kernel 2 -> zero extra launch!)
    out_cb_buf: torch.Tensor    # [max_blocks] int64
    scores_buf: torch.Tensor    # [max_blocks] float32

    @classmethod
    def allocate(cls, max_blocks: int, device: torch.device) -> "FusedRoutingWorkspace":
        mb = max(64, int(max_blocks))
        return cls(
            max_blocks=mb,
            key64_buf=torch.empty((mb,), device=device, dtype=torch.int64),
            hist_buf=torch.zeros((1024,), device=device, dtype=torch.int32),
            hist4096_buf=torch.zeros((4096,), device=device, dtype=torch.int32),
            out_cb_buf=torch.empty((mb,), device=device, dtype=torch.int64),
            scores_buf=torch.empty((mb,), device=device, dtype=torch.float32),
        )

    def bytes_allocated(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.key64_buf, self.hist_buf, self.hist4096_buf, self.out_cb_buf, self.scores_buf))


def build_exact_key64_pytorch(
    scores: torch.Tensor,
    positions: torch.Tensor,
    valid_mask: torch.Tensor,
    protected_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact CPU/PyTorch reference bit-packed `int64` key matching `lexicographic_topk_indices` bit-for-bit."""
    s = scores.to(torch.float32)
    s = torch.where(torch.isfinite(s), s, torch.full_like(s, -3.4e38))
    s = torch.where(s == 0.0, torch.zeros_like(s), s)
    bits = s.contiguous().view(torch.int32).to(torch.int64)
    u32 = torch.where(bits >= 0, bits + 0x80000000, 0x80000000 - (bits & 0x7FFFFFFF))
    prot_valid = protected_mask & valid_mask
    u32_eff = torch.where(prot_valid, torch.zeros_like(u32), u32)
    tier = torch.where(valid_mask, torch.where(prot_valid, 2, 1), 0).to(torch.int64)
    pos_28 = positions.to(torch.int64) & 0x0FFFFFFF
    return (tier << 60) | (u32_eff << 28) | pos_28


def exact_radix_select_from_key64_reference(key64: torch.Tensor, k: int) -> torch.Tensor:
    """Exact CPU reference of `R5` 4-bit radix threshold selection over strictly unique `key64` values.

    Guaranteed to return the EXACT SAME SET of `k` indices as `torch.topk(key64, k=k).indices` on every input!
    """
    n = int(key64.numel())
    k_eff = min(int(k), n)
    if k_eff <= 0:
        return torch.empty((0,), device=key64.device, dtype=torch.long)
    if k_eff >= n:
        return torch.arange(n, device=key64.device, dtype=torch.long)

    # Top 10 bits [52..61] histogram (1024 bins)
    top10 = ((key64 >> 52) & 0x3FF).to(torch.long)
    hist = torch.bincount(top10, minlength=1024)
    cum = 0
    b0 = 1023
    for b in range(1023, -1, -1):
        cnt = int(hist[b].item())
        if cum + cnt >= k_eff:
            b0 = b
            break
        cum += cnt
    prefix = b0 << 52
    rem_k = k_eff - cum
    cur_cnt = int(hist[b0].item())

    # Exact 4-bit radix narrowing across remaining 52 bits (shifts 48 down to 0)
    shift = 48
    while shift >= 0 and cur_cnt > rem_k:
        in_pref = (key64 >> (shift + 4)) == (prefix >> (shift + 4))
        nibs = ((key64 >> shift) & 0xF).to(torch.long)
        sub_c = 0
        chosen_nib = 0
        for nib_v in range(15, -1, -1):
            c_v = int((in_pref & (nibs == nib_v)).sum().item())
            if sub_c + c_v >= rem_k:
                chosen_nib = nib_v
                cur_cnt = c_v
                break
            sub_c += c_v
        prefix |= (chosen_nib << shift)
        rem_k -= sub_c
        shift -= 4

    # Because every pos_28 is distinct, `key64 >= prefix` selects EXACTLY `k_eff` elements!
    mask = key64 >= prefix
    out = torch.nonzero(mask, as_tuple=False).reshape(-1)
    assert int(out.numel()) == k_eff, f"R5 exactness invariant violated: {int(out.numel())} != {k_eff}"
    return out


if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_r1_opt_int8_block_score_kernel(
        q_ptr, bk_ptr, bs_ptr, out_ptr, num_blocks,
        d_idx: tl.constexpr, inv_sqrt_d: tl.constexpr, BLOCK_B: tl.constexpr,
    ):
        """R1: Coalesced high-occupancy INT8 block dot product (`BLOCK_B=128`)."""
        pid = tl.program_id(0)
        b_offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
        b_mask = b_offs < num_blocks
        d_offs = tl.arange(0, d_idx)
        q_vec = tl.load(q_ptr + d_offs).to(tl.float32)
        bk_vals = tl.load(bk_ptr + b_offs[:, None] * d_idx + d_offs[None, :], mask=b_mask[:, None], other=0).to(tl.float32)
        scales = tl.load(bs_ptr + b_offs, mask=b_mask, other=1.0).to(tl.float32)
        dots = tl.sum(bk_vals * q_vec[None, :], axis=1) * scales * inv_sqrt_d
        tl.store(out_ptr + b_offs, dots, mask=b_mask)

    @triton.jit
    def _triton_r2_fused_score_key64_kernel(
        q_ptr,          # [d_idx] fp32
        bk_ptr,         # [max_blocks, d_idx] int8
        bs_ptr,         # [max_blocks] fp32
        dev_pos_ptr,    # [1] int64
        key64_ptr,      # [max_blocks] int64
        hist_ptr,       # [1024] int32 (optional, written when WRITE_HIST=True!)
        num_blocks,
        BLOCK_R: tl.constexpr,
        d_idx: tl.constexpr,
        inv_sqrt_d: tl.constexpr,
        BLOCK_B: tl.constexpr,
        WRITE_HIST: tl.constexpr,
    ):
        """R2 / R5 Stage-1: Fuses INT8 block score + self-block Tier-2 + future Tier-0 + NaN/Inf/-0.0
        sanitization + exact bit-packed `int64 key64` (+ optional 1024-bin top-10-bit histogram)!"""
        pid = tl.program_id(0)
        b_offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
        b_mask = b_offs < num_blocks
        d_offs = tl.arange(0, d_idx)

        self_blk = tl.load(dev_pos_ptr) // BLOCK_R
        q_vec = tl.load(q_ptr + d_offs).to(tl.float32)
        bk_vals = tl.load(bk_ptr + b_offs[:, None] * d_idx + d_offs[None, :], mask=b_mask[:, None], other=0).to(tl.float32)
        scales = tl.load(bs_ptr + b_offs, mask=b_mask, other=1.0).to(tl.float32)
        raw_s = tl.sum(bk_vals * q_vec[None, :], axis=1) * scales * inv_sqrt_d

        is_self = b_offs == self_blk
        is_valid = b_offs <= self_blk
        # Exact match to pre-call masking + lexicographic_topk_indices sanitization!
        s = tl.where(is_self, 1e9, tl.where(is_valid, raw_s, -3.4e38))
        is_fin = (s == s) & (s < 3.4028235e38) & (s > -3.4028235e38)
        s = tl.where(is_fin, s, -3.4e38)
        s = tl.where(s == 0.0, 0.0, s)

        bits = s.to(tl.int32, bitcast=True).to(tl.int64)
        u32 = tl.where(bits >= 0, bits + 0x80000000, 0x80000000 - (bits & 0x7FFFFFFF))
        prot_valid = is_self & is_valid
        u32_eff = tl.where(prot_valid, 0, u32)
        tier = tl.where(is_valid, tl.where(prot_valid, 2, 1), 0).to(tl.int64)
        pos_28 = b_offs.to(tl.int64) & 0x0FFFFFFF
        k64 = (tier << 60) | (u32_eff << 28) | pos_28

        tl.store(key64_ptr + b_offs, k64, mask=b_mask)
        if WRITE_HIST:
            b10 = ((k64 >> 52) & 0x3FF).to(tl.int32)
            tl.atomic_add(hist_ptr + b10, 1, mask=b_mask)

    @triton.jit
    def _triton_r5b_score_key64_hist4096_kernel(
        q_ptr, bk_ptr, bs_ptr, dev_pos_ptr, key64_ptr, hist4096_ptr, num_blocks,
        BLOCK_R: tl.constexpr, d_idx: tl.constexpr, inv_sqrt_d: tl.constexpr, BLOCK_B: tl.constexpr,
    ):
        """R5b Stage-1: Coalesced INT8 block score + exact `int64 key64` + 4096-bin top-12-bit histogram (`bits 50..61`)."""
        pid = tl.program_id(0)
        b_offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
        b_mask = b_offs < num_blocks
        d_offs = tl.arange(0, d_idx)
        self_blk = tl.load(dev_pos_ptr) // BLOCK_R
        q_vec = tl.load(q_ptr + d_offs).to(tl.float32)
        bk_vals = tl.load(bk_ptr + b_offs[:, None] * d_idx + d_offs[None, :], mask=b_mask[:, None], other=0).to(tl.float32)
        scales = tl.load(bs_ptr + b_offs, mask=b_mask, other=1.0).to(tl.float32)
        raw_s = tl.sum(bk_vals * q_vec[None, :], axis=1) * scales * inv_sqrt_d
        is_self = b_offs == self_blk
        is_valid = b_offs <= self_blk
        s = tl.where(is_self, 1e9, tl.where(is_valid, raw_s, -3.4e38))
        is_fin = (s == s) & (s < 3.4028235e38) & (s > -3.4028235e38)
        s = tl.where(is_fin, s, -3.4e38)
        s = tl.where(s == 0.0, 0.0, s)
        bits = s.to(tl.int32, bitcast=True).to(tl.int64)
        u32 = tl.where(bits >= 0, bits + 0x80000000, 0x80000000 - (bits & 0x7FFFFFFF))
        pv = is_self & is_valid
        u32_eff = tl.where(pv, 0, u32)
        tier = tl.where(is_valid, tl.where(pv, 2, 1), 0).to(tl.int64)
        k64 = (tier << 60) | (u32_eff << 28) | (b_offs.to(tl.int64) & 0x0FFFFFFF)
        tl.store(key64_ptr + b_offs, k64, mask=b_mask)
        b12 = ((k64 >> 50) & 0xFFF).to(tl.int32)
        tl.atomic_add(hist4096_ptr + b12, 1, mask=b_mask)

    @triton.jit
    def _triton_r5b_radix_4096_compact_kernel(
        key64_ptr, hist4096_ptr, out_idx_ptr, num_items, k_select, TILE_N: tl.constexpr,
    ):
        """R5b Stage-2 (`grid = (1,)`): 4096-bin top-12-bit scan (auto-zeroing!) + low-register 2-bit exact
        radix narrowing + vectorized compaction into `out_idx[0..K-1]` (`33.4 us` on H100 32K, 100% set-exact!)."""
        offs_h = tl.arange(0, 1024)
        cum = tl.full((), 0, dtype=tl.int32)
        b0 = tl.full((), 0, dtype=tl.int64)
        cur_cnt = tl.full((), 0, dtype=tl.int32)
        rem_k = tl.full((), 0, dtype=tl.int32)
        found = tl.full((), 0, dtype=tl.int32)
        for blk in range(4):
            base = (3 - blk) * 1024
            rev_h = base + (1023 - offs_h)
            h_rev = tl.load(hist4096_ptr + rev_h)
            tl.store(hist4096_ptr + (base + offs_h), tl.zeros((1024,), dtype=tl.int32))
            c_in = cum + tl.cumsum(h_rev, axis=0)
            c_ex = c_in - h_rev
            ic = (found == 0) & (c_ex < k_select) & (c_in >= k_select)
            hit = tl.sum(ic.to(tl.int32))
            b0 = tl.where(hit > 0, tl.sum(tl.where(ic, rev_h, 0)).to(tl.int64), b0)
            cur_cnt = tl.where(hit > 0, tl.sum(tl.where(ic, h_rev, 0)).to(tl.int32), cur_cnt)
            rem_k = tl.where(hit > 0, k_select - tl.sum(tl.where(ic, c_ex, 0)).to(tl.int32), rem_k)
            found = tl.where(hit > 0, 1, found)
            cum += tl.sum(h_rev, axis=0)
        prefix = b0 << 50
        offs_t = tl.arange(0, TILE_N)
        offs_4 = tl.arange(0, 4)
        rev_4 = 3 - offs_4
        shift = 48
        while (shift >= 0) and (cur_cnt > rem_k):
            h4 = tl.zeros((4,), dtype=tl.int32)
            t0 = 0
            pref_hi = prefix >> (shift + 2)
            while t0 < num_items:
                idx = t0 + offs_t
                m = idx < num_items
                kv = tl.load(key64_ptr + idx, mask=m, other=0)
                in_p = m & ((kv >> (shift + 2)) == pref_hi)
                b2 = ((kv >> shift) & 0x3).to(tl.int32)
                h4 += tl.sum((in_p[:, None] & (b2[:, None] == rev_4[None, :])).to(tl.int32), axis=0)
                t0 += TILE_N
            c_in = tl.cumsum(h4, axis=0)
            c_ex = c_in - h4
            ic4 = (c_ex < rem_k) & (c_in >= rem_k)
            c_star = tl.sum(tl.where(ic4, rev_4, 0)).to(tl.int64)
            cur_cnt = tl.sum(tl.where(ic4, h4, 0)).to(tl.int32)
            rem_k = rem_k - tl.sum(tl.where(ic4, c_ex, 0)).to(tl.int32)
            prefix = prefix | (c_star << shift)
            shift -= 2
        write_ptr = 0
        t0 = 0
        while t0 < num_items:
            idx = t0 + offs_t
            m = idx < num_items
            kv = tl.load(key64_ptr + idx, mask=m, other=0)
            sel = m & (kv >= prefix)
            sel_i = sel.to(tl.int32)
            loc = tl.cumsum(sel_i, axis=0) - 1
            out_pos = write_ptr + loc
            tl.store(out_idx_ptr + out_pos, idx.to(tl.int64), mask=sel & (out_pos < k_select))
            write_ptr += tl.sum(sel_i, axis=0)
            t0 += TILE_N

    @triton.jit
    def _triton_r2_key64_from_scores_kernel(
        scores_ptr,     # [N] fp32
        pos_ptr,        # [N] int64
        valid_ptr,      # [N] uint8
        prot_ptr,       # [N] uint8
        key64_ptr,      # [N] int64
        hist_ptr,       # [1024] int32
        num_items,
        BLOCK_B: tl.constexpr,
        WRITE_HIST: tl.constexpr,
    ):
        """Exact `key64` + 1024-bin histogram directly from precomputed `(scores, pos, valid, prot)` tensors!"""
        pid = tl.program_id(0)
        offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
        m = offs < num_items
        s = tl.load(scores_ptr + offs, mask=m, other=-3.4e38).to(tl.float32)
        pos = tl.load(pos_ptr + offs, mask=m, other=0).to(tl.int64)
        is_val = tl.load(valid_ptr + offs, mask=m, other=0) != 0
        is_prot = tl.load(prot_ptr + offs, mask=m, other=0) != 0

        is_fin = (s == s) & (s < 3.4028235e38) & (s > -3.4028235e38)
        s = tl.where(is_fin, s, -3.4e38)
        s = tl.where(s == 0.0, 0.0, s)
        bits = s.to(tl.int32, bitcast=True).to(tl.int64)
        u32 = tl.where(bits >= 0, bits + 0x80000000, 0x80000000 - (bits & 0x7FFFFFFF))
        pv = is_prot & is_val
        u32_eff = tl.where(pv, 0, u32)
        tier = tl.where(is_val, tl.where(pv, 2, 1), 0).to(tl.int64)
        k64 = (tier << 60) | (u32_eff << 28) | (pos & 0x0FFFFFFF)

        tl.store(key64_ptr + offs, k64, mask=m)
        if WRITE_HIST:
            b10 = ((k64 >> 52) & 0x3FF).to(tl.int32)
            tl.atomic_add(hist_ptr + b10, 1, mask=m)

    @triton.jit
    def _triton_r5_radix_threshold_compact_kernel(
        key64_ptr,      # [N] int64 (strictly unique keys!)
        hist_ptr,       # [1024] int32 (auto-zeroed inside this kernel!)
        out_idx_ptr,    # [K] int64
        num_items,
        k_select,
        TILE_N: tl.constexpr,
    ):
        """R5 Stage-2 (`grid = (1,)`): Exact 10-bit histogram lookup + exact 4-bit radix narrowing +
        vectorized compaction + auto-zero `hist_ptr` for next CUDA Graph replay (ZERO `torch.topk`!)."""
        # 1. Read 1024-bin histogram & zero it immediately for next step!
        offs_h = tl.arange(0, 1024)
        rev_h = 1023 - offs_h
        h_rev = tl.load(hist_ptr + rev_h)
        tl.store(hist_ptr + offs_h, tl.zeros((1024,), dtype=tl.int32))

        # Descending cumulative sum across bins 1023 -> 0
        cum_incl = tl.cumsum(h_rev, axis=0)
        cum_excl = cum_incl - h_rev
        is_crit = (cum_excl < k_select) & (cum_incl >= k_select)
        # Extract critical bin b0, cur_cnt, and rem_k (exact single bin satisfies is_crit!)
        b0 = tl.sum(tl.where(is_crit, rev_h, 0)).to(tl.int64)
        cur_cnt = tl.sum(tl.where(is_crit, h_rev, 0)).to(tl.int32)
        rem_k = k_select - tl.sum(tl.where(is_crit, cum_excl, 0)).to(tl.int32)
        prefix = b0 << 52

        # 2. Exact 4-bit radix narrowing across bits [51..0] (early-exits as soon as cur_cnt == rem_k!)
        offs_t = tl.arange(0, TILE_N)
        offs_16 = tl.arange(0, 16)
        rev_16 = 15 - offs_16
        shift = 48
        while (shift >= 0) and (cur_cnt > rem_k):
            nib_hist = tl.zeros((16,), dtype=tl.int32)
            t0 = 0
            pref_hi = prefix >> (shift + 4)
            while t0 < num_items:
                idx = t0 + offs_t
                m = idx < num_items
                kv = tl.load(key64_ptr + idx, mask=m, other=0)
                in_p = m & ((kv >> (shift + 4)) == pref_hi)
                nib = ((kv >> shift) & 0xF).to(tl.int32)
                # Vectorized 16-bin count in registers (ZERO atomics!)
                eq_mat = in_p[:, None] & (nib[:, None] == rev_16[None, :])
                nib_hist += tl.sum(eq_mat.to(tl.int32), axis=0)
                t0 += TILE_N
            c_in = tl.cumsum(nib_hist, axis=0)
            c_ex = c_in - nib_hist
            ic16 = (c_ex < rem_k) & (c_in >= rem_k)
            c_star = tl.sum(tl.where(ic16, rev_16, 0)).to(tl.int64)
            cur_cnt = tl.sum(tl.where(ic16, nib_hist, 0)).to(tl.int32)
            rem_k = rem_k - tl.sum(tl.where(ic16, c_ex, 0)).to(tl.int32)
            prefix = prefix | (c_star << shift)
            shift -= 4

        # 3. Exact single-pass vectorized compaction of `{i : key64[i] >= prefix}` into `out_idx[0..K-1]`!
        # Wait: because `cur_cnt == rem_k` may have stopped early (before shift == 0), every element with
        # `key64 >= prefix` is guaranteed to be in Top-K (total count == k_select EXACTLY!).
        write_ptr = 0
        t0 = 0
        while t0 < num_items:
            idx = t0 + offs_t
            m = idx < num_items
            kv = tl.load(key64_ptr + idx, mask=m, other=0)
            sel = m & (kv >= prefix)
            sel_i = sel.to(tl.int32)
            loc = tl.cumsum(sel_i, axis=0) - 1
            out_pos = write_ptr + loc
            tl.store(out_idx_ptr + out_pos, idx.to(tl.int64), mask=sel & (out_pos < k_select))
            write_ptr += tl.sum(sel_i, axis=0)
            t0 += TILE_N

    @triton.jit
    def _triton_r3_monolithic_score_radix_compact_kernel(
        q_ptr, bk_ptr, bs_ptr, dev_pos_ptr, key64_ptr, out_idx_ptr, num_blocks, k_select,
        BLOCK_R: tl.constexpr, d_idx: tl.constexpr, inv_sqrt_d: tl.constexpr, TILE_N: tl.constexpr,
    ):
        """R3 (`grid = (1,)`): Monolithic single-kernel exact score + key64 + radix threshold + compact (`AL-H4`)."""
        self_blk = tl.load(dev_pos_ptr) // BLOCK_R
        d_offs = tl.arange(0, d_idx)
        q_vec = tl.load(q_ptr + d_offs).to(tl.float32)

        # Pass 1: Score all blocks in 1 CTA and build 16-bin top-nibble histogram [bits 58..61] directly in registers!
        offs_t = tl.arange(0, TILE_N)
        offs_16 = tl.arange(0, 16)
        rev_16 = 15 - offs_16
        top_hist = tl.zeros((16,), dtype=tl.int32)
        t0 = 0
        while t0 < num_blocks:
            b_offs = t0 + offs_t
            m = b_offs < num_blocks
            bk_vals = tl.load(bk_ptr + b_offs[:, None] * d_idx + d_offs[None, :], mask=m[:, None], other=0).to(tl.float32)
            scales = tl.load(bs_ptr + b_offs, mask=m, other=1.0).to(tl.float32)
            raw_s = tl.sum(bk_vals * q_vec[None, :], axis=1) * scales * inv_sqrt_d
            is_self = b_offs == self_blk
            is_valid = b_offs <= self_blk
            s = tl.where(is_self, 1e9, tl.where(is_valid, raw_s, -3.4e38))
            is_fin = (s == s) & (s < 3.4028235e38) & (s > -3.4028235e38)
            s = tl.where(is_fin, s, -3.4e38)
            s = tl.where(s == 0.0, 0.0, s)
            bits = s.to(tl.int32, bitcast=True).to(tl.int64)
            u32 = tl.where(bits >= 0, bits + 0x80000000, 0x80000000 - (bits & 0x7FFFFFFF))
            pv = is_self & is_valid
            u32_eff = tl.where(pv, 0, u32)
            tier = tl.where(is_valid, tl.where(pv, 2, 1), 0).to(tl.int64)
            k64 = (tier << 60) | (u32_eff << 28) | (b_offs.to(tl.int64) & 0x0FFFFFFF)
            tl.store(key64_ptr + b_offs, k64, mask=m)
            nib60 = ((k64 >> 60) & 0xF).to(tl.int32)
            top_hist += tl.sum((m[:, None] & (nib60[:, None] == rev_16[None, :])).to(tl.int32), axis=0)
            t0 += TILE_N

        c_in = tl.cumsum(top_hist, axis=0)
        c_ex = c_in - top_hist
        ic = (c_ex < k_select) & (c_in >= k_select)
        prefix = tl.sum(tl.where(ic, rev_16, 0)).to(tl.int64) << 60
        cur_cnt = tl.sum(tl.where(ic, top_hist, 0)).to(tl.int32)
        rem_k = k_select - tl.sum(tl.where(ic, c_ex, 0)).to(tl.int32)

        shift = 56
        while (shift >= 0) and (cur_cnt > rem_k):
            nib_hist = tl.zeros((16,), dtype=tl.int32)
            t0 = 0
            pref_hi = prefix >> (shift + 4)
            while t0 < num_blocks:
                idx = t0 + offs_t
                m = idx < num_blocks
                kv = tl.load(key64_ptr + idx, mask=m, other=0)
                in_p = m & ((kv >> (shift + 4)) == pref_hi)
                nib = ((kv >> shift) & 0xF).to(tl.int32)
                nib_hist += tl.sum((in_p[:, None] & (nib[:, None] == rev_16[None, :])).to(tl.int32), axis=0)
                t0 += TILE_N
            c_in = tl.cumsum(nib_hist, axis=0)
            c_ex = c_in - nib_hist
            ic16 = (c_ex < rem_k) & (c_in >= rem_k)
            c_star = tl.sum(tl.where(ic16, rev_16, 0)).to(tl.int64)
            cur_cnt = tl.sum(tl.where(ic16, nib_hist, 0)).to(tl.int32)
            rem_k = rem_k - tl.sum(tl.where(ic16, c_ex, 0)).to(tl.int32)
            prefix = prefix | (c_star << shift)
            shift -= 4

        write_ptr = 0
        t0 = 0
        while t0 < num_blocks:
            idx = t0 + offs_t
            m = idx < num_blocks
            kv = tl.load(key64_ptr + idx, mask=m, other=0)
            sel = m & (kv >= prefix)
            sel_i = sel.to(tl.int32)
            loc = tl.cumsum(sel_i, axis=0) - 1
            out_pos = write_ptr + loc
            tl.store(out_idx_ptr + out_pos, idx.to(tl.int64), mask=sel & (out_pos < k_select))
            write_ptr += tl.sum(sel_i, axis=0)
            t0 += TILE_N


def exact_select_from_scores_r5(
    *,
    scores: torch.Tensor,         # [N] float32
    positions: torch.Tensor,      # [N] int64
    valid_mask: torch.Tensor,     # [N] bool
    protected_mask: torch.Tensor, # [N] bool
    k: int,
    workspace: FusedRoutingWorkspace | None = None,
    use_triton: bool = True,
) -> tuple[torch.Tensor, bool]:
    """Direct exact selection over arbitrary `(scores, pos, valid, prot)` tensors (tests §7 edge cases!)."""
    n = int(scores.numel())
    k_eff = min(int(k), n)
    if k_eff <= 0:
        return torch.empty((0,), device=scores.device, dtype=torch.long), False
    if use_triton and _TRITON_AVAILABLE and scores.is_cuda and n <= 262144:
        ws = workspace if (workspace is not None and workspace.max_blocks >= n) else FusedRoutingWorkspace.allocate(n, scores.device)
        ws.hist_buf.zero_()
        _triton_r2_key64_from_scores_kernel[((n + 255) // 256,)](
            scores.float().contiguous(), positions.long().contiguous(),
            valid_mask.to(torch.uint8).contiguous(), protected_mask.to(torch.uint8).contiguous(),
            ws.key64_buf, ws.hist_buf, n, BLOCK_B=256, WRITE_HIST=True, num_warps=4,
        )
        _triton_r5_radix_threshold_compact_kernel[(1,)](
            ws.key64_buf, ws.hist_buf, ws.out_cb_buf, n, k_eff, TILE_N=512, num_warps=8,
        )
        return ws.out_cb_buf[:k_eff], True

    k64 = build_exact_key64_pytorch(scores, positions, valid_mask, protected_mask)
    return exact_radix_select_from_key64_reference(k64, k_eff), False


def run_competing_block_router(
    *,
    engine: str,
    inc_cache: Any,
    l_idx: int,
    q_idx: torch.Tensor,          # [1, 1, d_idx]
    device_pos: torch.Tensor,     # [1] int64
    b_cap: int,
    k_blocks: int,
    block_size: int,
    workspace_scores: torch.Tensor,
    workspace_blk_ids: torch.Tensor,
    fused_ws: FusedRoutingWorkspace | None = None,
    use_triton: bool = True,
    ledger: KernelInvocationLedger | None = None,
) -> tuple[torch.Tensor, bool]:
    """Execute one of `R0_ref | R1_opt_score | R2_fused_key64 | R3_monolithic | R4_hierarchical | R5_exact_radix | R6_approx_2x`.

    FAIL-CLOSED: Raises `ValueError` on unknown engine; never silently swaps approximate for exact.
    Returns `(top_cb [k_blocks] int64, used_custom_triton)`.
    """
    if engine not in ALL_ROUTING_ENGINES:
        raise ValueError(f"Unsupported routing_engine={engine!r}; expected one of {ALL_ROUTING_ENGINES}")

    slot = inc_cache._slots[int(l_idx)]
    qf = q_idx[0, 0].float().contiguous()
    d_idx = int(slot.d_idx)
    inv_sqrt_d = 1.0 / math.sqrt(max(1, d_idx))
    k_eff = min(int(k_blocks), int(b_cap))
    can_trit = bool(
        use_triton and _TRITON_AVAILABLE and qf.is_cuda and slot.precision == "int8" and (d_idx & (d_idx - 1)) == 0
    )

    # R0_ref: immutable Request AK reference
    if engine == "R0_ref":
        raw_sc = score_int8_block_indexer_fast(
            inc_cache, l_idx, q_idx, use_triton=use_triton, num_blocks_override=b_cap,
            out_buf=workspace_scores, ledger=ledger,
        )
        self_blk = torch.div(device_pos, block_size, rounding_mode="floor")
        blk_ids = workspace_blk_ids[:b_cap]
        is_fut = blk_ids > self_blk
        is_self = blk_ids == self_blk
        blk_sc = torch.where(is_self, torch.full_like(raw_sc, 1e9), torch.where(is_fut, torch.full_like(raw_sc, -3.4e38), raw_sc))
        return lexicographic_topk_indices(blk_sc, blk_ids, ~is_fut, is_self, k=k_eff), False

    # R1_opt_score: coalesced BLOCK_B=128 score kernel + existing PyTorch Top-K
    if engine == "R1_opt_score":
        if can_trit:
            assert slot.block_scales is not None
            out_s = workspace_scores[:b_cap]
            bb = 128 if d_idx <= 128 else 64
            _triton_r1_opt_int8_block_score_kernel[((b_cap + bb - 1) // bb,)](
                qf, slot.block_keys[0], slot.block_scales[0, :, 0], out_s, b_cap,
                d_idx=d_idx, inv_sqrt_d=inv_sqrt_d, BLOCK_B=bb, num_warps=4,
            )
            raw_sc = out_s
        else:
            raw_sc = score_int8_block_indexer_fast(inc_cache, l_idx, q_idx, use_triton=False, num_blocks_override=b_cap)
        self_blk = torch.div(device_pos, block_size, rounding_mode="floor")
        blk_ids = workspace_blk_ids[:b_cap]
        is_fut = blk_ids > self_blk
        is_self = blk_ids == self_blk
        blk_sc = torch.where(is_self, torch.full_like(raw_sc, 1e9), torch.where(is_fut, torch.full_like(raw_sc, -3.4e38), raw_sc))
        return lexicographic_topk_indices(blk_sc, blk_ids, ~is_fut, is_self, k=k_eff), can_trit

    fws = fused_ws if (fused_ws is not None and fused_ws.max_blocks >= b_cap) else FusedRoutingWorkspace.allocate(b_cap, qf.device)

    # R2_fused_key64: 1 Triton kernel (score + mask + sanitize + exact key64) + 1 torch.topk!
    if engine == "R2_fused_key64":
        if can_trit:
            assert slot.block_scales is not None
            bb = 128 if d_idx <= 128 else 64
            _triton_r2_fused_score_key64_kernel[((b_cap + bb - 1) // bb,)](
                qf, slot.block_keys[0], slot.block_scales[0, :, 0], device_pos,
                fws.key64_buf, fws.hist_buf, b_cap,
                BLOCK_R=int(block_size), d_idx=d_idx, inv_sqrt_d=inv_sqrt_d, BLOCK_B=bb, WRITE_HIST=False, num_warps=4,
            )
            return torch.topk(fws.key64_buf[:b_cap], k=k_eff, dim=-1).indices, True
        raw_sc = score_int8_block_indexer_fast(inc_cache, l_idx, q_idx, use_triton=False, num_blocks_override=b_cap)
        self_blk = torch.div(device_pos, block_size, rounding_mode="floor")
        blk_ids = workspace_blk_ids[:b_cap]
        k64 = build_exact_key64_pytorch(raw_sc, blk_ids, blk_ids <= self_blk, blk_ids == self_blk)
        return torch.topk(k64, k=k_eff, dim=-1).indices, False

    # R3_monolithic: 1 single CTA fusing score + key64 + exact radix threshold + compact (`AL-H4`!)
    if engine == "R3_monolithic":
        if can_trit:
            assert slot.block_scales is not None
            tn = 64 if d_idx <= 128 else 32
            _triton_r3_monolithic_score_radix_compact_kernel[(1,)](
                qf, slot.block_keys[0], slot.block_scales[0, :, 0], device_pos,
                fws.key64_buf, fws.out_cb_buf, b_cap, k_eff,
                BLOCK_R=int(block_size), d_idx=d_idx, inv_sqrt_d=inv_sqrt_d, TILE_N=tn, num_warps=8,
            )
            return fws.out_cb_buf[:k_eff], True
        raw_sc = score_int8_block_indexer_fast(inc_cache, l_idx, q_idx, use_triton=False, num_blocks_override=b_cap)
        self_blk = torch.div(device_pos, block_size, rounding_mode="floor")
        blk_ids = workspace_blk_ids[:b_cap]
        k64 = build_exact_key64_pytorch(raw_sc, blk_ids, blk_ids <= self_blk, blk_ids == self_blk)
        return exact_radix_select_from_key64_reference(k64, k_eff), False

    # R4_hierarchical: 2-stage exact parallel tile Top-K (`K_loc = min(tile, K)`) + exact global merge!
    if engine == "R4_hierarchical":
        if can_trit:
            assert slot.block_scales is not None
            bb = 128 if d_idx <= 128 else 64
            _triton_r2_fused_score_key64_kernel[((b_cap + bb - 1) // bb,)](
                qf, slot.block_keys[0], slot.block_scales[0, :, 0], device_pos,
                fws.key64_buf, fws.hist_buf, b_cap,
                BLOCK_R=int(block_size), d_idx=d_idx, inv_sqrt_d=inv_sqrt_d, BLOCK_B=bb, WRITE_HIST=False, num_warps=4,
            )
            k64 = fws.key64_buf[:b_cap]
        else:
            raw_sc = score_int8_block_indexer_fast(inc_cache, l_idx, q_idx, use_triton=False, num_blocks_override=b_cap)
            self_blk = torch.div(device_pos, block_size, rounding_mode="floor")
            blk_ids = workspace_blk_ids[:b_cap]
            k64 = build_exact_key64_pytorch(raw_sc, blk_ids, blk_ids <= self_blk, blk_ids == self_blk)
        # Exact mathematical tiling: each partition of size `tile` keeps `min(tile, k_eff)` local winners!
        tile = max(k_eff * 2, 1024)
        n_tiles = (b_cap + tile - 1) // tile
        if n_tiles <= 1:
            return torch.topk(k64, k=k_eff, dim=-1).indices, can_trit
        pad_n = n_tiles * tile - b_cap
        k64_pad = torch.cat([k64, torch.full((pad_n,), -1, device=k64.device, dtype=torch.int64)]) if pad_n > 0 else k64
        loc_vals, loc_idx = torch.topk(k64_pad.view(n_tiles, tile), k=k_eff, dim=-1)
        glob_idx = (loc_idx + (torch.arange(n_tiles, device=k64.device, dtype=torch.long).unsqueeze(1) * tile)).reshape(-1)
        fin_sel = torch.topk(loc_vals.reshape(-1), k=k_eff, dim=-1).indices
        return glob_idx.index_select(0, fin_sel), can_trit

    # R5_exact_radix: 2-kernel exact parallel score+key64+1024-bin hist + 1-CTA exact radix threshold & compact!
    if engine == "R5_exact_radix":
        if can_trit:
            assert slot.block_scales is not None
            bb = 128 if d_idx <= 128 else 64
            _triton_r2_fused_score_key64_kernel[((b_cap + bb - 1) // bb,)](
                qf, slot.block_keys[0], slot.block_scales[0, :, 0], device_pos,
                fws.key64_buf, fws.hist_buf, b_cap,
                BLOCK_R=int(block_size), d_idx=d_idx, inv_sqrt_d=inv_sqrt_d, BLOCK_B=bb, WRITE_HIST=True, num_warps=4,
            )
            _triton_r5_radix_threshold_compact_kernel[(1,)](
                fws.key64_buf, fws.hist_buf, fws.out_cb_buf, b_cap, k_eff, TILE_N=512, num_warps=8,
            )
            return fws.out_cb_buf[:k_eff], True
        raw_sc = score_int8_block_indexer_fast(inc_cache, l_idx, q_idx, use_triton=False, num_blocks_override=b_cap)
        self_blk = torch.div(device_pos, block_size, rounding_mode="floor")
        blk_ids = workspace_blk_ids[:b_cap]
        k64 = build_exact_key64_pytorch(raw_sc, blk_ids, blk_ids <= self_blk, blk_ids == self_blk)
        return exact_radix_select_from_key64_reference(k64, k_eff), False

    # R5b_exact_radix: Production 4096-bin top-12-bit histogram + low-register 2-bit exact radix select & compact!
    if engine == "R5b_exact_radix":
        if can_trit:
            assert slot.block_scales is not None
            bb = 128 if d_idx <= 128 else 64
            _triton_r5b_score_key64_hist4096_kernel[((b_cap + bb - 1) // bb,)](
                qf, slot.block_keys[0], slot.block_scales[0, :, 0], device_pos,
                fws.key64_buf, fws.hist4096_buf, b_cap,
                BLOCK_R=int(block_size), d_idx=d_idx, inv_sqrt_d=inv_sqrt_d, BLOCK_B=bb, num_warps=4,
            )
            _triton_r5b_radix_4096_compact_kernel[(1,)](
                fws.key64_buf, fws.hist4096_buf, fws.out_cb_buf, b_cap, k_eff, TILE_N=1024, num_warps=8,
            )
            return fws.out_cb_buf[:k_eff], True
        raw_sc = score_int8_block_indexer_fast(inc_cache, l_idx, q_idx, use_triton=False, num_blocks_override=b_cap)
        self_blk = torch.div(device_pos, block_size, rounding_mode="floor")
        blk_ids = workspace_blk_ids[:b_cap]
        k64 = build_exact_key64_pytorch(raw_sc, blk_ids, blk_ids <= self_blk, blk_ids == self_blk)
        return exact_radix_select_from_key64_reference(k64, k_eff), False

    # R6_approx_2x: EXPLICITLY APPROXIMATE 2x superblock stride selection (selects top K//2 pairs -> expands to K blocks)
    assert engine == "R6_approx_2x"
    if can_trit:
        assert slot.block_scales is not None
        bb = 128 if d_idx <= 128 else 64
        _triton_r2_fused_score_key64_kernel[((b_cap + bb - 1) // bb,)](
            qf, slot.block_keys[0], slot.block_scales[0, :, 0], device_pos,
            fws.key64_buf, fws.hist_buf, b_cap,
            BLOCK_R=int(block_size), d_idx=d_idx, inv_sqrt_d=inv_sqrt_d, BLOCK_B=bb, WRITE_HIST=False, num_warps=4,
        )
        k64 = fws.key64_buf[:b_cap]
    else:
        raw_sc = score_int8_block_indexer_fast(inc_cache, l_idx, q_idx, use_triton=False, num_blocks_override=b_cap)
        self_blk = torch.div(device_pos, block_size, rounding_mode="floor")
        blk_ids = workspace_blk_ids[:b_cap]
        k64 = build_exact_key64_pytorch(raw_sc, blk_ids, blk_ids <= self_blk, blk_ids == self_blk)
    n_pairs = b_cap // 2
    k_pairs = max(1, min(n_pairs, (k_eff + 1) // 2))
    pair_max = k64[: n_pairs * 2].view(n_pairs, 2).amax(dim=1)
    top_p = torch.topk(pair_max, k=k_pairs, dim=-1).indices
    exp = torch.stack([top_p * 2, top_p * 2 + 1], dim=-1).reshape(-1)[:k_eff]
    return exp, can_trit
