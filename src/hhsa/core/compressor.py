"""Model-agnostic QSA-style micro-block compression and teacher aggregation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hhsa.core.indexer import IndexerRMSNorm, apply_rope_from_positions, rms_normalize_no_weight


def is_contiguous_arange(key_positions: torch.Tensor) -> bool:
    """Return True if every batch item has logical key positions [0, 1, ..., Tk-1]."""
    tk = key_positions.shape[1]
    if tk == 0:
        return True
    expected = torch.arange(tk, device=key_positions.device, dtype=key_positions.dtype)
    return bool((key_positions == expected.unsqueeze(0)).all().item())


def _segment_packed_keys_cpu(
    valid_key_mask_row: torch.Tensor,
    k_pos_row: torch.Tensor,
    eff_mask_row: torch.Tensor,
) -> list[int]:
    """Assign each key index 0..Tk-1 a segment ID separating packed sequences.

    Valid keys with non-overlapping attending queries cannot belong to the same
    packed document segment and therefore never share a compressed micro-block.
    """
    tk = int(valid_key_mask_row.shape[0])
    seg_ids = [-1] * tk
    valid_indices = torch.nonzero(valid_key_mask_row, as_tuple=False).squeeze(-1).tolist()
    if not valid_indices:
        return seg_ids

    k_pos_list = [int(k_pos_row[j].item()) for j in valid_indices]
    # Single document (even with left/right padding or key permutation) has unique positions.
    if len(set(k_pos_list)) == len(k_pos_list):
        for j in valid_indices:
            seg_ids[j] = 0
        return seg_ids

    # Packed documents: connect valid keys that co-occur in at least one query row.
    sub_mask = eff_mask_row[:, valid_indices].to(torch.int32)  # [Tq, V]
    co_attend = sub_mask.transpose(0, 1) @ sub_mask  # [V, V]
    v_cnt = len(valid_indices)
    visited = [False] * v_cnt
    comp_id = 0
    for start in range(v_cnt):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        while stack:
            cur = stack.pop()
            seg_ids[valid_indices[cur]] = comp_id
            nbrs = torch.nonzero(co_attend[cur] > 0, as_tuple=False).squeeze(-1).tolist()
            for nb in nbrs:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        comp_id += 1
    return seg_ids


@dataclass(frozen=True)
class BlockCompressionResult:
    """Compressed Indexer keys and causal block-to-token mappings."""

    block_keys: torch.Tensor
    block_positions: torch.LongTensor
    block_eligible_mask: torch.BoolTensor
    token_to_block: torch.LongTensor
    is_contiguous_blocks: bool
    num_blocks: int
    block_segment_ids: torch.LongTensor | None = None


def compress_keys_to_blocks(
    raw_keys: torch.Tensor,
    query_positions: torch.LongTensor,
    key_positions: torch.LongTensor,
    effective_mask: torch.BoolTensor,
    block_size: int,
    *,
    k_norm: IndexerRMSNorm | None = None,
    rope_theta: float = 1_000_000.0,
    rotary_dim: int | None = None,
    pre_pool_k_norm: bool = False,
    rms_norm_eps: float = 1e-6,
) -> BlockCompressionResult:
    """Pool pre-RoPE `raw_keys` `[B, Hk, Tk, D]` into complete micro-blocks and apply Norm + RoPE.

    Incomplete/tail tokens inside the query's current block (`k_blk == q_blk`) are excluded
    from `block_eligible_mask` so future tail tokens never leak into completed block keys or scores.
    Packed documents with reset logical positions are segmented before grouping.
    """
    b, hk, tk, d = raw_keys.shape
    tq = query_positions.shape[1]
    device = raw_keys.device
    r = int(block_size)

    if r == 1:
        k_normed = k_norm(raw_keys) if k_norm is not None else raw_keys
        k_roped = apply_rope_from_positions(
            k_normed, key_positions, rope_theta, rotary_dim=rotary_dim
        )
        tok2blk = torch.arange(tk, device=device, dtype=torch.long).unsqueeze(0).expand(b, tk).clone()
        return BlockCompressionResult(
            block_keys=k_roped,
            block_positions=key_positions,
            block_eligible_mask=effective_mask,
            token_to_block=tok2blk,
            is_contiguous_blocks=True,
            num_blocks=tk,
        )

    if tk == 0:
        return BlockCompressionResult(
            block_keys=raw_keys.new_empty((b, hk, 0, d)),
            block_positions=torch.empty((b, 0), dtype=torch.long, device=device),
            block_eligible_mask=torch.zeros((b, tq, 0), dtype=torch.bool, device=device),
            token_to_block=torch.empty((b, 0), dtype=torch.long, device=device),
            is_contiguous_blocks=True,
            num_blocks=0,
        )

    q_blk = torch.div(query_positions, r, rounding_mode="floor")
    k_blk = torch.div(key_positions, r, rounding_mode="floor")
    comp_valid = effective_mask & (k_blk[:, None, :] < q_blk[:, :, None])
    key_ever_valid = effective_mask.any(dim=1)  # [B, Tk]

    if is_contiguous_arange(key_positions):
        n_complete = tk // r
        if n_complete == 0:
            return BlockCompressionResult(
                block_keys=raw_keys.new_empty((b, hk, 0, d)),
                block_positions=torch.empty((b, 0), dtype=torch.long, device=device),
                block_eligible_mask=torch.zeros((b, tq, 0), dtype=torch.bool, device=device),
                token_to_block=torch.full((b, tk), -1, dtype=torch.long, device=device),
                is_contiguous_blocks=True,
                num_blocks=0,
            )

        used = n_complete * r
        raw_used = raw_keys[:, :, :used, :].view(b, hk, n_complete, r, d).to(torch.float32)
        if pre_pool_k_norm:
            raw_used = rms_normalize_no_weight(raw_used, eps=rms_norm_eps)
        valid_used = key_ever_valid[:, :used].view(b, 1, n_complete, r, 1).to(torch.float32)
        sums = (raw_used * valid_used).sum(dim=3)
        cnts = valid_used.sum(dim=3).clamp_min(1.0)
        pooled = (sums / cnts).to(raw_keys.dtype)

        blk_normed = k_norm(pooled) if k_norm is not None else pooled
        blk_pos = (
            (torch.arange(n_complete, device=device, dtype=torch.long) * r)
            .unsqueeze(0)
            .expand(b, n_complete)
            .clone()
        )
        blk_roped = apply_rope_from_positions(
            blk_normed, blk_pos, rope_theta, rotary_dim=rotary_dim
        )

        blk_elig = comp_valid[:, :, :used].view(b, tq, n_complete, r).any(dim=-1)
        tok2blk = torch.arange(tk, device=device, dtype=torch.long) // r
        tok2blk = torch.where(
            torch.arange(tk, device=device) < used, tok2blk, torch.full_like(tok2blk, -1)
        )
        tok2blk_b = tok2blk.unsqueeze(0).expand(b, tk).clone()
        return BlockCompressionResult(
            block_keys=blk_roped,
            block_positions=blk_pos,
            block_eligible_mask=blk_elig,
            token_to_block=tok2blk_b,
            is_contiguous_blocks=True,
            num_blocks=n_complete,
        )

    # General path: handles packed sequences, left-padding, and physically permuted keys
    kv_cpu = key_ever_valid.detach().cpu()
    kp_cpu = key_positions.detach().cpu()
    em_cpu = effective_mask.detach().cpu()

    tok2blk_rows: list[list[int]] = []
    blk_pos_rows: list[list[int]] = []
    blk_seg_rows: list[list[int]] = []
    max_blks = 0
    for bi in range(b):
        segs = _segment_packed_keys_cpu(kv_cpu[bi], kp_cpu[bi], em_cpu[bi])
        group_map: dict[tuple[int, int], list[int]] = {}
        for j in range(tk):
            if not bool(kv_cpu[bi, j].item()):
                continue
            pos_val = int(kp_cpu[bi, j].item())
            if pos_val < 0:
                continue
            group_map.setdefault((segs[j], pos_val // r), []).append(j)

        sorted_groups = sorted(group_map.keys())
        row_t2b = [-1] * tk
        row_bpos: list[int] = []
        row_bseg: list[int] = []
        for grp_key in sorted_groups:
            j_list = group_map[grp_key]
            # Only form a block if it has r tokens or can causally precede a query block later
            u_idx = len(row_bpos)
            row_bseg.append(int(grp_key[0]))
            row_bpos.append(grp_key[1] * r)
            for j in j_list:
                row_t2b[j] = u_idx
        max_blks = max(max_blks, len(row_bpos))
        tok2blk_rows.append(row_t2b)
        blk_pos_rows.append(row_bpos)
        blk_seg_rows.append(row_bseg)

    if max_blks == 0:
        return BlockCompressionResult(
            block_keys=raw_keys.new_empty((b, hk, 0, d)),
            block_positions=torch.empty((b, 0), dtype=torch.long, device=device),
            block_eligible_mask=torch.zeros((b, tq, 0), dtype=torch.bool, device=device),
            token_to_block=torch.full((b, tk), -1, dtype=torch.long, device=device),
            is_contiguous_blocks=False,
            num_blocks=0,
            block_segment_ids=torch.empty((b, 0), dtype=torch.long, device=device),
        )

    for bi in range(b):
        while len(blk_pos_rows[bi]) < max_blks:
            blk_pos_rows[bi].append(-1)
            blk_seg_rows[bi].append(-1)

    tok2blk_t = torch.tensor(tok2blk_rows, dtype=torch.long, device=device)  # [B, Tk]
    blk_pos_t = torch.tensor(blk_pos_rows, dtype=torch.long, device=device)  # [B, U]
    blk_seg_t = torch.tensor(blk_seg_rows, dtype=torch.long, device=device)  # [B, U]
    valid_mapped = tok2blk_t >= 0

    safe_idx_k = tok2blk_t.clamp_min(0).view(b, 1, tk, 1).expand(b, hk, tk, d).contiguous()
    raw_fp32 = raw_keys.to(torch.float32)
    if pre_pool_k_norm:
        raw_fp32 = rms_normalize_no_weight(raw_fp32, eps=rms_norm_eps)
    raw_masked = torch.where(
        valid_mapped.view(b, 1, tk, 1), raw_fp32, 0.0
    )
    blk_sums = torch.zeros((b, hk, max_blks, d), dtype=torch.float32, device=device)
    blk_sums.scatter_add_(dim=2, index=safe_idx_k, src=raw_masked)

    safe_idx_cnt = tok2blk_t.clamp_min(0)
    cnts = torch.zeros((b, max_blks), dtype=torch.float32, device=device)
    cnts.scatter_add_(dim=1, index=safe_idx_cnt, src=valid_mapped.to(torch.float32))
    pooled = (blk_sums / cnts.view(b, 1, max_blks, 1).clamp_min(1.0)).to(raw_keys.dtype)

    blk_normed = k_norm(pooled) if k_norm is not None else pooled
    blk_roped = apply_rope_from_positions(
        blk_normed, blk_pos_t, rope_theta, rotary_dim=rotary_dim
    )

    comp_valid_mapped = comp_valid & valid_mapped[:, None, :]
    idx_q = tok2blk_t.clamp_min(0)[:, None, :].expand(b, tq, tk).contiguous()
    elig_cnt = torch.zeros((b, tq, max_blks), dtype=torch.int32, device=device)
    elig_cnt.scatter_add_(dim=2, index=idx_q, src=comp_valid_mapped.to(torch.int32))
    blk_elig = (elig_cnt > 0) & (blk_pos_t[:, None, :] >= 0)

    return BlockCompressionResult(
        block_keys=blk_roped,
        block_positions=blk_pos_t,
        block_eligible_mask=blk_elig,
        token_to_block=tok2blk_t,
        is_contiguous_blocks=False,
        num_blocks=max_blks,
        block_segment_ids=blk_seg_t,
    )


@torch.no_grad()
def aggregate_teacher_to_blocks(
    teacher_probs: torch.Tensor,
    comp_valid: torch.BoolTensor,
    token_to_block: torch.LongTensor,
    num_blocks: int,
    block_eligible_mask: torch.BoolTensor,
    *,
    block_size: int,
    is_contiguous: bool,
    mode: str = "sum",
) -> torch.Tensor:
    """Aggregate token-level causal teacher probabilities `[B, Tq_c, Tk]` onto blocks `[B, Tq_c, U]`.

    Only tokens in `comp_valid` (strictly completed blocks `k_blk < q_blk`) participate, and the
    resulting per-block targets are normalized over valid blocks so KL distillation stays well-defined.
    """
    b, tq_c, tk = teacher_probs.shape
    device = teacher_probs.device
    if num_blocks == 0:
        return torch.zeros((b, tq_c, 0), dtype=torch.float32, device=device)
    if block_size == 1:
        p = teacher_probs.to(torch.float32).masked_fill(~block_eligible_mask, 0.0)
        p_sum = p.sum(dim=-1, keepdim=True)
        return torch.where(p_sum > 0.0, p / p_sum.clamp_min(1e-12), torch.zeros_like(p))

    if mode not in ("sum", "max"):
        raise ValueError(f"Unsupported teacher aggregation mode={mode!r}, expected 'sum' or 'max'")

    p_fp32 = teacher_probs.to(torch.float32)
    if is_contiguous:
        used = num_blocks * block_size
        p_used = p_fp32[:, :, :used].view(b, tq_c, num_blocks, block_size)
        c_used = comp_valid[:, :, :used].view(b, tq_c, num_blocks, block_size)
        if mode == "sum":
            blk_raw = (p_used * c_used.to(torch.float32)).sum(dim=-1)
        else:
            blk_raw = p_used.masked_fill(~c_used, -1.0).amax(dim=-1).clamp_min(0.0)
    else:
        valid_mapped = comp_valid & (token_to_block[:, None, :] >= 0)
        idx = token_to_block.clamp_min(0)[:, None, :].expand(b, tq_c, tk).contiguous()
        if mode == "sum":
            blk_raw = torch.zeros((b, tq_c, num_blocks), dtype=torch.float32, device=device)
            blk_raw.scatter_add_(dim=-1, index=idx, src=p_fp32.masked_fill(~valid_mapped, 0.0))
        else:
            blk_raw = torch.full((b, tq_c, num_blocks), -1.0, dtype=torch.float32, device=device)
            blk_raw.scatter_reduce_(
                dim=-1,
                index=idx,
                src=p_fp32.masked_fill(~valid_mapped, -1.0),
                reduce="amax",
                include_self=True,
            )
            blk_raw = blk_raw.clamp_min(0.0)

    blk_masked = blk_raw.masked_fill(~block_eligible_mask, 0.0)
    blk_sum = blk_masked.sum(dim=-1, keepdim=True)
    return torch.where(blk_sum > 0.0, blk_masked / blk_sum.clamp_min(1e-12), torch.zeros_like(blk_masked))
