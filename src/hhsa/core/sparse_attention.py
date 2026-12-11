"""Learned Indexer Sparse Attention backend and evaluation diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from hhsa.core.compressor import (
    aggregate_teacher_to_blocks,
    compress_keys_to_blocks,
    is_contiguous_arange,
)
from hhsa.core.contracts import AttentionInputs, AttentionOutput, validate_attention_inputs
from hhsa.core.indexer import IndexerBank, IndexerKVCache, TokenIndexer, compute_indexer_kl_loss
from hhsa.core.observer import AttentionObserver
from hhsa.core.selector import select_topk_blocks_from_scores, select_topk_tokens_from_scores
from hhsa.kernels.torch_reference import dense_attention_reference, repeat_kv
from hhsa.kernels.triton_sparse import triton_available, triton_sparse_attention


@dataclass(frozen=True)
class PreparedIndexerState:
    """Block/token keys, logical positions, and causal eligibility masks for an AttentionInputs call."""

    block_keys: torch.Tensor
    block_positions: torch.LongTensor
    block_eligible_mask: torch.BoolTensor | None
    token_to_block: torch.LongTensor | None
    block_segment_ids: torch.LongTensor | None
    is_contiguous_blocks: bool
    num_blocks: int


def prepare_indexer_block_state(
    inputs: AttentionInputs,
    layer_indexer: TokenIndexer,
    effective_mask: torch.BoolTensor,
    *,
    block_size: int,
    assume_all_valid: bool = False,
) -> PreparedIndexerState:
    """Prepare Indexer keys (r=1 tokens or r>1 micro-blocks) using cache or stateless compression."""
    assert inputs.hidden_states is not None
    layer_idx = int(inputs.layer_idx)
    r = int(block_size)
    b, _hq, tq, _d = inputs.query.shape
    tk = inputs.key.shape[2]
    device = inputs.query.device

    if r == 1:
        if inputs.indexer_state is not None:
            if not isinstance(inputs.indexer_state, IndexerKVCache):
                raise TypeError(f"Expected IndexerKVCache, got {type(inputs.indexer_state)}")
            if tq == tk:
                k_new = layer_indexer.project_k(inputs.hidden_states, inputs.key_positions)
            else:
                k_new = layer_indexer.project_k(inputs.hidden_states, inputs.query_positions)
            blk_keys = inputs.indexer_state.update(layer_idx, k_new, expected_tk=tk)
        else:
            if inputs.hidden_states.shape[1] != tk:
                raise ValueError(
                    f"hidden_states length {inputs.hidden_states.shape[1]} != Tk {tk} without indexer_state"
                )
            blk_keys = layer_indexer.project_k(inputs.hidden_states, inputs.key_positions)
        return PreparedIndexerState(
            block_keys=blk_keys,
            block_positions=inputs.key_positions,
            block_eligible_mask=None,
            token_to_block=None,
            block_segment_ids=None,
            is_contiguous_blocks=is_contiguous_arange(inputs.key_positions),
            num_blocks=tk,
        )

    raw_k = layer_indexer.project_k_raw(inputs.hidden_states)
    if inputs.indexer_state is None:
        if inputs.hidden_states.shape[1] != tk:
            raise ValueError(
                f"hidden_states length {inputs.hidden_states.shape[1]} != Tk {tk} without indexer_state"
            )
        comp = compress_keys_to_blocks(
            raw_k,
            inputs.query_positions,
            inputs.key_positions,
            effective_mask,
            r,
            k_norm=layer_indexer.k_norm,
            rope_theta=layer_indexer.config.rope_theta,
            rotary_dim=layer_indexer.config.rotary_dim,
            pre_pool_k_norm=layer_indexer.config.pre_pool_k_norm,
            rms_norm_eps=layer_indexer.config.rms_norm_eps,
        )
        return PreparedIndexerState(
            block_keys=comp.block_keys,
            block_positions=comp.block_positions,
            block_eligible_mask=comp.block_eligible_mask,
            token_to_block=comp.token_to_block,
            block_segment_ids=comp.block_segment_ids,
            is_contiguous_blocks=comp.is_contiguous_blocks,
            num_blocks=comp.num_blocks,
        )

    if not isinstance(inputs.indexer_state, IndexerKVCache):
        raise TypeError(f"Expected IndexerKVCache, got {type(inputs.indexer_state)}")
    if tq == tk:
        new_pos = inputs.key_positions
        new_valid_k = effective_mask.any(dim=1)
    else:
        new_pos = inputs.query_positions
        new_valid_k = (inputs.query_positions >= 0) & effective_mask.any(dim=-1)
    blk_keys, blk_pos, blk_valid = inputs.indexer_state.update_blocks(
        layer_idx,
        raw_k,
        new_pos,
        new_valid_k,
        block_size=r,
        k_norm=layer_indexer.k_norm,
        rope_theta=layer_indexer.config.rope_theta,
        rotary_dim=layer_indexer.config.rotary_dim,
        pre_pool_k_norm=layer_indexer.config.pre_pool_k_norm,
        rms_norm_eps=layer_indexer.config.rms_norm_eps,
        expected_tk=tk,
        assume_all_valid=assume_all_valid,
    )
    n_blk = blk_keys.shape[2]
    q_blk = torch.div(inputs.query_positions, r, rounding_mode="floor")
    k_blk = torch.div(inputs.key_positions, r, rounding_mode="floor")
    key_ever_valid = effective_mask.any(dim=1)
    comp_valid_full = effective_mask & (k_blk[:, None, :] < q_blk[:, :, None])
    is_contig = is_contiguous_arange(inputs.key_positions)
    if is_contig and n_blk > 0:
        expected_bpos = torch.arange(n_blk, device=device, dtype=torch.long) * r
        is_contig = bool(blk_valid.all().item()) and bool(
            (blk_pos == expected_bpos.unsqueeze(0)).all().item()
        )

    if n_blk == 0:
        token_to_block = torch.full_like(k_blk, -1)
        blk_elig_full = torch.zeros((b, tq, 0), dtype=torch.bool, device=device)
    elif is_contig:
        in_range = (
            key_ever_valid & (inputs.key_positions >= 0) & (k_blk >= 0) & (k_blk < n_blk)
        )
        token_to_block = torch.where(in_range, k_blk, torch.full_like(k_blk, -1))
        used = n_blk * r
        blk_elig_full = (
            comp_valid_full[:, :, :used].view(b, tq, n_blk, r).any(dim=-1)
            & blk_valid[:, None, :]
        )
    else:
        blk_id_slot = torch.div(blk_pos, r, rounding_mode="floor")
        valid_slot = blk_valid & (blk_pos >= 0)
        max_bid = int(blk_id_slot.masked_fill(~valid_slot, 0).max().item()) if n_blk > 0 else 0
        if max_bid <= 131072:
            lut_buf = torch.full((b, max_bid + 2), -1, dtype=torch.long, device=device)
            rev_slots = (
                torch.arange(n_blk - 1, -1, -1, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(b, n_blk)
            )
            rev_bids = torch.flip(blk_id_slot, dims=[1]).clamp(0, max_bid)
            rev_valid = torch.flip(valid_slot, dims=[1])
            rev_idx = torch.where(rev_valid, rev_bids, max_bid + 1)
            lut_buf.scatter_(dim=1, index=rev_idx, src=rev_slots)
            lut = lut_buf[:, : max_bid + 1]
            in_lut = (
                key_ever_valid
                & (inputs.key_positions >= 0)
                & (k_blk >= 0)
                & (k_blk <= max_bid)
            )
            gathered_slot = torch.gather(lut, dim=1, index=k_blk.clamp(0, max_bid))
            has_match = in_lut & (gathered_slot >= 0)
            token_to_block = torch.where(has_match, gathered_slot, torch.full_like(k_blk, -1))
        else:
            matches = (
                (k_blk[:, :, None] == blk_id_slot[:, None, :])
                & valid_slot[:, None, :]
                & key_ever_valid[:, :, None]
                & (inputs.key_positions[:, :, None] >= 0)
            )
            has_match = matches.any(dim=-1)
            token_to_block = torch.where(
                has_match, matches.to(torch.int32).argmax(dim=-1), torch.full_like(k_blk, -1)
            )
        comp_mapped = comp_valid_full & has_match[:, None, :]
        idx_q = token_to_block.clamp_min(0)[:, None, :].expand(b, tq, tk).contiguous()
        elig_cnt = torch.zeros((b, tq, n_blk), dtype=torch.int32, device=device)
        elig_cnt.scatter_add_(dim=2, index=idx_q, src=comp_mapped.to(torch.int32))
        blk_elig_full = (elig_cnt > 0) & blk_valid[:, None, :]

    return PreparedIndexerState(
        block_keys=blk_keys,
        block_positions=blk_pos,
        block_eligible_mask=blk_elig_full,
        token_to_block=token_to_block,
        block_segment_ids=None,
        is_contiguous_blocks=is_contig,
        num_blocks=n_blk,
    )


def extract_unique_slot_indices(
    sel_mask: torch.BoolTensor,
    *,
    max_slots: int | None = None,
) -> torch.IntTensor:
    """Pack boolean selection mask `[B, Tq, Tk]` into unique physical slot indices `[B, Tq, Ksel]` padded with -1."""
    b, tq, tk = sel_mask.shape
    device = sel_mask.device
    if tk == 0 or tq == 0 or b == 0:
        return torch.empty((b, tq, 0), dtype=torch.int32, device=device)

    counts = sel_mask.sum(dim=-1)
    k_actual = int(counts.max().item())
    if k_actual == 0:
        return torch.full((b, tq, 1), -1, dtype=torch.int32, device=device)
    ksel = min(k_actual, int(max_slots)) if (max_slots is not None and max_slots > 0) else k_actual

    # Fast exact decode path (B==1, Tq==1) avoiding O(Tk) sort/topk overhead.
    if b == 1 and tq == 1:
        idx = torch.nonzero(sel_mask[0, 0], as_tuple=False).squeeze(-1).to(torch.int32)
        if idx.numel() > ksel:
            idx = idx[:ksel]
        if idx.numel() < ksel:
            pad = torch.full((ksel - idx.numel(),), -1, dtype=torch.int32, device=device)
            idx = torch.cat((idx, pad), dim=0)
        return idx.view(1, 1, ksel)

    # Vectorized pack preserving ascending slot order: True entries get small key (pos), False get (Tk + pos).
    pos = torch.arange(tk, device=device, dtype=torch.int32)[None, None, :].expand(b, tq, tk)
    rank_key = torch.where(sel_mask, pos, pos + tk)
    _, top_idx = torch.topk(rank_key, k=ksel, dim=-1, largest=False, sorted=True)
    valid = torch.gather(sel_mask, dim=-1, index=top_idx)
    return torch.where(valid, top_idx.to(torch.int32), torch.full_like(top_idx, -1, dtype=torch.int32))


# Wave 1 Step 1e: `(device.type, device.index, r) -> int32 block offsets` cache shared by the
# single-token Decode expansion. A plain dict, never an `nn.Module` buffer, so no checkpoint
# keys are added and existing checkpoints keep loading with `strict=True`.
_BLOCK_OFFSET_CACHE: dict[tuple[str, int | None, int], torch.Tensor] = {}


@torch.no_grad()
def _block_offsets_int32(r: int, device: torch.device) -> torch.Tensor:
    """Wave 1 Step 1e: cached `[r]` int32 `0..r-1` block-offset vector for `device`.

    `expand_unique_block_slots_decode` runs once per sparse layer per Decode token, so the
    tiny `torch.arange` was one avoidable launch per layer. The cache is a plain module-level
    `dict` (deliberately **not** an `nn.Module` buffer/parameter): `state_dict()` keys and
    checkpoint compatibility are unchanged. The returned tensor is shared and must be treated
    as read-only by callers.
    """
    key = (device.type, device.index, int(r))
    offsets = _BLOCK_OFFSET_CACHE.get(key)
    if offsets is None:
        offsets = torch.arange(int(r), dtype=torch.int32, device=device)
        _BLOCK_OFFSET_CACHE[key] = offsets
    return offsets


@torch.no_grad()
def expand_unique_block_slots_decode(
    sel_slots: torch.IntTensor,
    *,
    q_blk_int: int,
    tail_len_int: int,
    tk: int,
    block_size: int,
    sort_blocks: bool = True,
) -> torch.IntTensor:
    """Expand unique completed-block slots for a single-token Decode into token slots.

    Wave 1 Step 1d ultra-low-launch Decode fast path. The caller has already reduced a B=1,
    Tq=1 query to *unique valid* completed block slots in `[0, q_blk_int)` (no `-1` padding)
    and knows the mandatory causal tail length as pure Python ints, so this path needs no
    host-visible reduction, no `argsort`, no `where`, and no `[B, Tq, Tk]` tensor. It only
    sorts the small block-id vector (ascending), expands each block by `block_size`, and
    concatenates the ascending causal tail `q_blk_int * r .. tk - 1`.

    Args:
        sel_slots: `[1, 1, M]` unique completed block slots, every one in `[0, q_blk_int)`.
        q_blk_int: `(tk - 1) // block_size`, the query's own (incomplete) micro-block.
        tail_len_int: `tk - q_blk_int * block_size`, the mandatory tail length `>= 1`.
        tk: total key length.
        block_size: micro-block size `r >= 2`.
        sort_blocks: sort the selected block ids before expansion (ascending output).

    Returns:
        `[1, 1, M*r + tail_len_int]` int32 token slots. They are strictly ascending when
        `sort_blocks=True`; otherwise completed blocks follow the input block order and the
        causal tail remains ascending.

    The caller must guarantee the preconditions (they are enforced for the fast runtime by
    `Phase5ReuseBackend._forward_fast_decode`); malformed inputs raise `ValueError` using only
    Python-level checks so no GPU synchronization is introduced.
    """
    r = max(1, int(block_size))
    tk_int = int(tk)
    q_blk = int(q_blk_int)
    tail_len = int(tail_len_int)
    if q_blk < 0:
        raise ValueError(f"q_blk_int must be >= 0, got {q_blk_int}")
    if tail_len != tk_int - q_blk * r:
        raise ValueError(
            f"tail_len_int must equal tk - q_blk*r = {tk_int - q_blk * r}, got {tail_len_int}"
        )
    if tk_int <= 0:
        raise ValueError(f"tk must be >= 1, got {tk}")
    if sel_slots.ndim != 3 or int(sel_slots.shape[0]) != 1 or int(sel_slots.shape[1]) != 1:
        raise ValueError(
            f"expected sel_slots [1, 1, M], got {tuple(sel_slots.shape)}"
        )

    device = sel_slots.device
    # Wave 1 Step 1e: `sel_slots` is already int32 on the fast Decode path, so the cast is a
    # redundant kernel launch; only cast when the caller used a wider integer dtype.
    blocks = sel_slots if sel_slots.dtype == torch.int32 else sel_slots.to(torch.int32)
    if sort_blocks and int(blocks.shape[-1]) > 1:
        blocks = blocks.sort(dim=-1).values
    tail_start = q_blk * r
    tail = torch.arange(tail_start, tk_int, dtype=torch.int32, device=device).view(
        1, 1, -1
    )
    if int(blocks.shape[-1]) == 0:
        return tail
    offsets = _block_offsets_int32(r, device)
    expanded = (blocks.unsqueeze(-1) * r + offsets).reshape(
        1, 1, int(blocks.shape[-1]) * r
    )
    return torch.cat((expanded, tail), dim=-1)


@torch.no_grad()
def expand_block_slots_to_token_slots(
    block_slots: torch.LongTensor,
    query_positions: torch.LongTensor,
    tk: int,
    block_size: int,
    token_budget: int,
) -> torch.IntTensor:
    """Expand compact completed-block slots into compact physical token slots.

    Args:
        block_slots: `[B, Tq_c, M]` unique selected *completed* micro-block slot ids
            (`s` covers logical tokens `s*r .. s*r+r-1`), `-1` for padding. Every valid slot
            must satisfy `s < q_pos // r` (the caller's causal guard is re-applied here).
        query_positions: `[B, Tq_c]` logical absolute query positions.
        tk: total key length.
        block_size: micro-block size `r >= 2`.
        token_budget: total key token budget `K`.

    Returns:
        `[B, Tq_c, Ksel]` int32 physical key slots, ascending, `-1` padded, `Ksel <= K`.

    The mandatory causal tail `q_blk*r .. q_pos` is always appended (deduplicated by
    construction because `q_blk` is never a completed block), and queries in the dense limit
    (`q + 1 <= K`) select exactly `0..q`. Purely device-side: allocates no `[B, Tq, Tk]`
    tensor and never calls `.item()` / `.any()` / `torch.equal`.
    """
    b, tq_c, m = block_slots.shape
    r = max(1, int(block_size))
    device = block_slots.device
    budget = int(token_budget)
    empty = torch.empty((b, tq_c, 0), dtype=torch.int32, device=device)
    if budget <= 0 or tk <= 0 or tq_c <= 0 or b <= 0:
        return empty

    positions = query_positions.to(device=device, dtype=torch.long)
    q_blk = torch.div(positions, r, rounding_mode="floor")

    tail_len = positions - q_blk * r + 1
    # Dense limit: every causal key `0..q` fits the budget (`num_valid == q_pos + 1`).
    num_valid = positions + 1
    dense = num_valid <= budget
    width = min(budget, m * r + r)
    if width <= 0:
        return empty

    if m > 0:
        valid_blk = block_slots >= 0
        causal_blk = valid_blk & (block_slots < q_blk[:, :, None])
        base = torch.where(
            valid_blk, block_slots.clamp_min(0) * r, torch.zeros_like(block_slots)
        )
        offsets = torch.arange(r, device=device, dtype=torch.long)
        blk_tokens = base[:, :, :, None] + offsets
        blk_tokens = torch.where(
            causal_blk[:, :, :, None],
            blk_tokens,
            torch.full_like(blk_tokens, -1),
        ).reshape(b, tq_c, m * r)
    else:
        blk_tokens = torch.empty((b, tq_c, 0), dtype=torch.long, device=device)

    offsets = torch.arange(r, device=device, dtype=torch.long)
    tail = q_blk[:, :, None] * r + offsets
    tail_ok = (offsets[None, None, :] < tail_len[:, :, None]) & (tail < int(tk))
    tail = torch.where(tail_ok, tail, torch.full_like(tail, -1))

    candidates = torch.cat([blk_tokens, tail], dim=-1)
    # Sort ascending by slot; the `tk` sentinel pushes `-1` padding past every real slot.
    order_key = torch.where(
        candidates >= 0, candidates, torch.full_like(candidates, int(tk))
    )
    order = torch.argsort(order_key, dim=-1, stable=True)[..., :width]
    picked = torch.gather(candidates, dim=-1, index=order)
    picked = torch.where(picked >= 0, picked, torch.full_like(picked, -1))

    dense_slots = torch.where(
        torch.arange(width, device=device, dtype=torch.long)[None, None, :]
        < num_valid[:, :, None],
        torch.arange(width, device=device, dtype=torch.long)[None, None, :],
        torch.full((b, tq_c, width), -1, dtype=torch.long, device=device),
    )
    picked = torch.where(dense[:, :, None], dense_slots, picked)
    return picked.to(torch.int32)


def _as_out_dtype(tensor: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Wave 1 Step 1e: return `tensor` unchanged when it already has `out_dtype`.

    The accepted Triton branch ended with `.to(out_dtype)`; for the common BF16 Decode case
    the kernel already returns that dtype, so the conversion (and its ATen dispatch) is
    skipped instead of relying on `Tensor.to` to short-circuit internally.
    """
    if tensor.dtype == out_dtype:
        return tensor
    return tensor.to(out_dtype)


def _select_triton_decode_schedule(
    tq_c: int,
    ksel: int,
    n_rep_c: int,
    head_dim: int,
    *,
    is_hip: bool,
    rocm_single_kernel_decode: bool = False,
) -> tuple[bool, bool, int | None]:
    """Select `(split_k, grouped, block_k)` for the Triton sparse core kernel.

    Phase 7 default (the branch accepted for Gate 7):

    * `split_k = tq_c == 1 and ksel >= 64` (one-token Decode parallelizes key tiles).
    * `grouped = (not split_k) and n_rep_c <= 2 and head_dim <= 128` (share K/V tile loads
      only when the query-head group stays small enough to avoid VGPR spills).
    * `block_k = None` (the kernel derives its own key-tile width).

    Phase 8A opt-in (`rocm_single_kernel_decode=True`) on CDNA3/HIP: a one-token Decode whose
    selection is short (`ksel <= 512`) runs as ONE kernel with no split-K partial merge and no
    grouping, using a 128-wide key tile (`W1.5m` measured `block_k=128, split_k=False` as the
    best CDNA3 Decode shape). The flag defaults to False, so callers that do not opt in keep
    the exact Phase 7 schedule and therefore strict=True checkpoint/parity behavior.
    """
    if rocm_single_kernel_decode and is_hip and int(tq_c) == 1 and int(ksel) <= 512:
        return False, False, 128
    split_k = int(tq_c) == 1 and int(ksel) >= 64
    grouped = (not split_k) and int(n_rep_c) <= 2 and int(head_dim) <= 128
    return split_k, grouped, None


def run_sparse_core_chunk(
    *,
    q_chunk: torch.Tensor,
    k_rep_t: torch.Tensor | None,
    v_rep: torch.Tensor | None,
    scaling: float,
    sel_mask: torch.BoolTensor | None,
    mask_chunk: torch.BoolTensor | None,
    q_pos_chunk: torch.LongTensor,
    key_positions: torch.LongTensor,
    layer_idx: int,
    out_dtype: torch.dtype,
    dropout_p: float,
    training: bool,
    return_attn_probs: bool,
    observer: AttentionObserver | None,
    compute_teacher: bool,
    core_kernel: str = "dense_mask",
    k_raw: torch.Tensor | None = None,
    v_raw: torch.Tensor | None = None,
    max_slots: int | None = None,
    sel_slots: torch.IntTensor | None = None,
    rocm_single_kernel_decode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Execute reference dense-mask softmax OR real Triton sparse gather/split-K kernel.

    `sel_slots` is an opt-in Wave 1 B1 fast-runtime input: compact `[B, Tq_c, Ksel]` physical
    key slots padded with `-1`. When `core_kernel == "triton"` it is forwarded to
    `triton_sparse_attention` directly, skipping the `[B, Tq_c, Tk]` -> slot extraction
    (`extract_unique_slot_indices`, which needs a host-visible maximum count). When
    `core_kernel == "dense_mask"` and `sel_mask` is None it is scattered into a chunk-local
    `[B, Tq_c, Tk]` mask, never a full-prefill `[B, Tq, Tk]` one.

    `rocm_single_kernel_decode` is a Phase 8A opt-in (default False): on HIP it selects the
    single-kernel `block_k=128, split_k=False, grouped=False` Decode schedule via
    `_select_triton_decode_schedule`. With the default False the Phase 7 schedule is unchanged.
    """
    if sel_mask is None and sel_slots is None:
        raise ValueError("run_sparse_core_chunk requires either sel_mask or sel_slots")

    # The Triton gather branch runs *before* the dense-mask fallback below so a Decode call
    # passing compact `sel_slots` never allocates or scatters into a `[B, Tq, Tk + 1]` mask
    # (Wave 1 Step 1d: the ~3 ms wasted scatter observed on MI300X).
    if (
        core_kernel == "triton"
        and k_raw is not None
        and v_raw is not None
        and observer is None
        and not compute_teacher
        and not return_attn_probs
        and not training
        and triton_available()
        and q_chunk.is_cuda
        and q_chunk.dtype in (torch.float32, torch.bfloat16)
    ):
        slots = (
            sel_slots
            if sel_slots is not None
            else extract_unique_slot_indices(sel_mask, max_slots=max_slots)
        )
        if slots is None:
            raise ValueError("run_sparse_core_chunk requires either sel_mask or sel_slots")
        tq_c = int(q_chunk.shape[2])
        n_rep_c = int(q_chunk.shape[1]) // int(k_raw.shape[1])
        use_split_k, use_grouped, block_k = _select_triton_decode_schedule(
            tq_c,
            int(slots.shape[-1]),
            n_rep_c,
            int(q_chunk.shape[-1]),
            is_hip=torch.version.hip is not None,
            rocm_single_kernel_decode=rocm_single_kernel_decode,
        )
        chunk_out = triton_sparse_attention(
            q_chunk,
            k_raw,
            v_raw,
            slots,
            scaling,
            grouped=use_grouped,
            split_k=use_split_k,
            block_k=block_k,
        )
        # Wave 1 Step 1e: skip the `.to()` dispatch entirely when the kernel already returned
        # the requested output dtype (the common BF16 Decode case).
        chunk_out = _as_out_dtype(chunk_out, out_dtype)
        return chunk_out, None, None

    if sel_mask is None:
        if sel_slots is None:
            raise ValueError("run_sparse_core_chunk requires either sel_mask or sel_slots")
        slots = sel_slots.to(torch.long)
        b_s, tq_s = int(slots.shape[0]), int(slots.shape[1])
        tk_s = int(key_positions.shape[1])
        build = torch.zeros((b_s, tq_s, tk_s + 1), dtype=torch.bool, device=slots.device)
        safe_idx = torch.where(
            slots >= 0, slots, torch.full_like(slots, tk_s)
        )
        build.scatter_(dim=-1, index=safe_idx, src=slots >= 0)
        sel_mask = build[..., :tk_s]

    assert k_rep_t is not None and v_rep is not None
    scores = torch.matmul(q_chunk, k_rep_t) * scaling
    sparse_scores_fp32 = scores.to(torch.float32).masked_fill(
        ~sel_mask[:, None, :, :], float("-inf")
    )
    has_sel = sel_mask[:, None, :, :].any(dim=-1, keepdim=True)
    out_probs_fp32 = torch.softmax(sparse_scores_fp32, dim=-1)
    out_probs_fp32 = torch.where(has_sel, out_probs_fp32, torch.zeros_like(out_probs_fp32))

    if observer is not None:
        observer.on_attention_chunk(layer_idx, q_pos_chunk, key_positions, out_probs_fp32, sel_mask)

    teacher_a: torch.Tensor | None = None
    if compute_teacher:
        if mask_chunk is None:
            raise ValueError("compute_teacher=True requires mask_chunk")
        dense_scores_fp32 = scores.to(torch.float32).masked_fill(
            ~mask_chunk[:, None, :, :], float("-inf")
        )
        has_valid = mask_chunk[:, None, :, :].any(dim=-1, keepdim=True)
        dense_probs_fp32 = torch.softmax(dense_scores_fp32, dim=-1)
        dense_probs_fp32 = torch.where(
            has_valid, dense_probs_fp32, torch.zeros_like(dense_probs_fp32)
        )
        teacher_a = dense_probs_fp32.mean(dim=1)

    probs = out_probs_fp32.to(out_dtype)
    if training and dropout_p > 0.0:
        probs = F.dropout(probs, p=dropout_p, training=True)

    chunk_out = torch.matmul(probs, v_rep)
    return chunk_out, teacher_a, (probs if return_attn_probs else None)


@dataclass
class _SparseLayerStats:
    query_count: int = 0
    eligible_count: int = 0
    active_kl_count: int = 0
    mass_recall_sum: float = 0.0
    mass_recall_eligible_sum: float = 0.0
    candidate_recall_eligible_sum: float = 0.0
    token_oracle_recall_eligible_sum: float = 0.0
    scored_candidates_sum: float = 0.0
    scored_candidates_eligible_sum: float = 0.0
    valid_tokens_eligible_sum: float = 0.0
    kl_sum: float = 0.0
    effective_tokens_sum: float = 0.0
    effective_tokens_eligible_sum: float = 0.0
    effective_tokens_min: int | None = None
    effective_tokens_max: int | None = None
    elig_mass_chunks: list[np.ndarray] = field(default_factory=list)
    elig_cand_chunks: list[np.ndarray] = field(default_factory=list)
    elig_tok_cand_chunks: list[np.ndarray] = field(default_factory=list)


class SparseEvalDiagnostics:
    """Device-reduced accumulator for Mass Recall, Block/Token Oracle Candidate Recall, KL, and scored targets."""

    def __init__(
        self,
        token_budget: int,
        *,
        block_size: int = 1,
        teacher_pool: str = "sum",
        collect_quantiles: bool = True,
    ) -> None:
        self.token_budget = int(token_budget)
        self.block_size = int(block_size)
        self.teacher_pool = str(teacher_pool)
        self.collect_quantiles = collect_quantiles
        self._layers: dict[int, _SparseLayerStats] = {}

    def reset(self) -> None:
        self._layers.clear()

    @torch.no_grad()
    def record_chunk(
        self,
        layer_idx: int,
        indexer_scores: torch.Tensor,
        teacher_probs: torch.Tensor,
        effective_mask: torch.BoolTensor,
        sel_mask: torch.BoolTensor,
        *,
        block_eligible_mask: torch.BoolTensor | None = None,
        selected_blocks_mask: torch.BoolTensor | None = None,
        token_to_block: torch.LongTensor | None = None,
        is_contiguous_blocks: bool = False,
        query_positions: torch.LongTensor | None = None,
        key_positions: torch.LongTensor | None = None,
    ) -> None:
        b, tq_c, tk = effective_mask.shape
        valid_queries = effective_mask.any(dim=-1)
        num_valid = effective_mask.sum(dim=-1)
        eff_tok = sel_mask.sum(dim=-1)

        teacher_fp32 = teacher_probs.to(torch.float32)
        mass_rec = (teacher_fp32 * sel_mask.to(torch.float32)).sum(dim=-1)

        # Token-level Oracle (r=1, full attention causal teacher) overlap on device
        if self.token_budget > 0 and tk > 0:
            k_top = min(self.token_budget, tk)
            oracle_scores = teacher_fp32.masked_fill(~effective_mask, -1.0)
            _, oracle_idx = torch.topk(oracle_scores, k=k_top, dim=-1)
            oracle_mask = torch.zeros_like(effective_mask, dtype=torch.bool)
            oracle_mask.scatter_(dim=-1, index=oracle_idx, value=True)
            oracle_mask = oracle_mask & effective_mask
            oracle_mask = torch.where(
                (num_valid <= self.token_budget).unsqueeze(-1), effective_mask, oracle_mask
            )
            tok_overlap = (sel_mask & oracle_mask).sum(dim=-1).to(torch.float32)
            tok_oracle_cnt = oracle_mask.sum(dim=-1).clamp_min(1).to(torch.float32)
            tok_cand_rec = tok_overlap / tok_oracle_cnt
        else:
            tok_cand_rec = torch.zeros((b, tq_c), dtype=torch.float32, device=effective_mask.device)

        if self.block_size <= 1 or block_eligible_mask is None:
            scored_cnt = num_valid
            cand_rec = tok_cand_rec
            kl_sum_t, active_cnt = compute_indexer_kl_loss(indexer_scores, teacher_fp32, effective_mask)
        else:
            scored_cnt = block_eligible_mask.sum(dim=-1)
            num_blks = block_eligible_mask.shape[-1]
            if query_positions is None or key_positions is None or token_to_block is None:
                raise ValueError("Block diagnostics require query_positions, key_positions, and token_to_block")
            q_blk = torch.div(query_positions, self.block_size, rounding_mode="floor")
            k_blk = torch.div(key_positions, self.block_size, rounding_mode="floor")
            tail_mask = effective_mask & (k_blk[:, None, :] == q_blk[:, :, None])
            tail_count = tail_mask.sum(dim=-1).clamp(max=self.token_budget)
            n_blocks_q = (self.token_budget - tail_count).clamp_min(0) // self.block_size
            comp_valid = effective_mask & (k_blk[:, None, :] < q_blk[:, :, None])

            teacher_blk = aggregate_teacher_to_blocks(
                teacher_fp32,
                comp_valid,
                token_to_block,
                num_blks,
                block_eligible_mask,
                block_size=self.block_size,
                is_contiguous=is_contiguous_blocks,
                mode=self.teacher_pool,
            )
            kl_sum_t, active_cnt = compute_indexer_kl_loss(
                indexer_scores, teacher_blk, block_eligible_mask
            )

            max_nb = int(n_blocks_q.max().item())
            if max_nb > 0 and num_blks > 0 and selected_blocks_mask is not None:
                k_blk_top = min(max_nb, num_blks)
                blk_oracle_scores = teacher_blk.masked_fill(~block_eligible_mask, -1.0)
                top_vals, oracle_bidx = torch.topk(blk_oracle_scores, k=k_blk_top, dim=-1)
                ranks = torch.arange(k_blk_top, device=effective_mask.device, dtype=torch.long).view(
                    1, 1, k_blk_top
                )
                take_blk = (ranks < n_blocks_q.unsqueeze(-1)) & (top_vals >= 0.0)
                oracle_blk_mask = torch.zeros_like(block_eligible_mask, dtype=torch.bool)
                oracle_blk_mask.scatter_(dim=-1, index=oracle_bidx, src=take_blk)
                oracle_blk_mask = oracle_blk_mask & block_eligible_mask
                oracle_blk_mask = torch.where(
                    (num_valid <= self.token_budget).unsqueeze(-1), block_eligible_mask, oracle_blk_mask
                )
                blk_overlap = (selected_blocks_mask & oracle_blk_mask).sum(dim=-1).to(torch.float32)
                blk_oracle_cnt = oracle_blk_mask.sum(dim=-1)
                cand_rec = torch.where(
                    blk_oracle_cnt > 0,
                    blk_overlap / blk_oracle_cnt.clamp_min(1).to(torch.float32),
                    torch.ones_like(blk_overlap),
                )
            else:
                cand_rec = torch.ones((b, tq_c), dtype=torch.float32, device=effective_mask.device)

        kl_sum_val = float(kl_sum_t.detach().item())

        # Move compact 2D [B, Tq_c] tensors off device before boolean indexing (XPU safety rule)
        if valid_queries.device.type != "cpu":
            valid_queries = valid_queries.detach().cpu()
            num_valid = num_valid.detach().cpu()
            eff_tok = eff_tok.detach().cpu()
            mass_rec = mass_rec.detach().cpu()
            cand_rec = cand_rec.detach().cpu()
            tok_cand_rec = tok_cand_rec.detach().cpu()
            scored_cnt = scored_cnt.detach().cpu()

        if not valid_queries.any():
            return

        vq = valid_queries
        m_all = mass_rec[vq]
        e_all = eff_tok[vq]
        nv_all = num_valid[vq]
        c_all = cand_rec[vq]
        tc_all = tok_cand_rec[vq]
        sc_all = scored_cnt[vq]

        stats = self._layers.setdefault(layer_idx, _SparseLayerStats())
        stats.query_count += int(m_all.numel())
        stats.active_kl_count += active_cnt
        stats.kl_sum += kl_sum_val
        stats.mass_recall_sum += float(m_all.sum().item())
        stats.effective_tokens_sum += float(e_all.sum().item())
        stats.scored_candidates_sum += float(sc_all.sum().item())

        cur_min = int(e_all.min().item())
        cur_max = int(e_all.max().item())
        stats.effective_tokens_min = (
            cur_min if stats.effective_tokens_min is None else min(stats.effective_tokens_min, cur_min)
        )
        stats.effective_tokens_max = (
            cur_max if stats.effective_tokens_max is None else max(stats.effective_tokens_max, cur_max)
        )

        elig = nv_all >= self.token_budget
        if elig.any():
            m_el = m_all[elig]
            c_el = c_all[elig]
            tc_el = tc_all[elig]
            e_el = e_all[elig]
            sc_el = sc_all[elig]
            nv_el = nv_all[elig]
            stats.eligible_count += int(m_el.numel())
            stats.mass_recall_eligible_sum += float(m_el.sum().item())
            stats.candidate_recall_eligible_sum += float(c_el.sum().item())
            stats.token_oracle_recall_eligible_sum += float(tc_el.sum().item())
            stats.effective_tokens_eligible_sum += float(e_el.sum().item())
            stats.scored_candidates_eligible_sum += float(sc_el.sum().item())
            stats.valid_tokens_eligible_sum += float(nv_el.sum().item())
            if self.collect_quantiles:
                stats.elig_mass_chunks.append(m_el.numpy().astype(np.float32, copy=False))
                stats.elig_cand_chunks.append(c_el.numpy().astype(np.float32, copy=False))
                stats.elig_tok_cand_chunks.append(tc_el.numpy().astype(np.float32, copy=False))

    def summary(self) -> dict[str, Any]:
        per_layer: dict[str, Any] = {}
        tot_q = 0
        tot_el = 0
        tot_kl_cnt = 0
        tot_kl = 0.0
        tot_mr = 0.0
        tot_mr_el = 0.0
        tot_cr_el = 0.0
        tot_tcr_el = 0.0
        tot_sc = 0.0
        tot_sc_el = 0.0
        tot_nv_el = 0.0
        tot_eff = 0.0
        tot_eff_el = 0.0
        g_min: int | None = None
        g_max: int | None = None
        all_mass_el: list[np.ndarray] = []
        all_cand_el: list[np.ndarray] = []
        all_tok_cand_el: list[np.ndarray] = []

        for l_idx in sorted(self._layers):
            s = self._layers[l_idx]
            if s.query_count == 0:
                continue
            tot_q += s.query_count
            tot_el += s.eligible_count
            tot_kl_cnt += s.active_kl_count
            tot_kl += s.kl_sum
            tot_mr += s.mass_recall_sum
            tot_mr_el += s.mass_recall_eligible_sum
            tot_cr_el += s.candidate_recall_eligible_sum
            tot_tcr_el += s.token_oracle_recall_eligible_sum
            tot_sc += s.scored_candidates_sum
            tot_sc_el += s.scored_candidates_eligible_sum
            tot_nv_el += s.valid_tokens_eligible_sum
            tot_eff += s.effective_tokens_sum
            tot_eff_el += s.effective_tokens_eligible_sum
            if s.effective_tokens_min is not None:
                g_min = s.effective_tokens_min if g_min is None else min(g_min, s.effective_tokens_min)
            if s.effective_tokens_max is not None:
                g_max = s.effective_tokens_max if g_max is None else max(g_max, s.effective_tokens_max)

            m_p05: float | None = None
            c_p05: float | None = None
            tc_p05: float | None = None
            if self.collect_quantiles and s.elig_mass_chunks:
                m_vec = np.concatenate(s.elig_mass_chunks)
                c_vec = np.concatenate(s.elig_cand_chunks)
                tc_vec = np.concatenate(s.elig_tok_cand_chunks)
                m_p05 = float(np.percentile(m_vec, 5))
                c_p05 = float(np.percentile(c_vec, 5))
                tc_p05 = float(np.percentile(tc_vec, 5))
                all_mass_el.append(m_vec)
                all_cand_el.append(c_vec)
                all_tok_cand_el.append(tc_vec)

            sc_el_mean = s.scored_candidates_eligible_sum / s.eligible_count if s.eligible_count > 0 else None
            nv_el_mean = s.valid_tokens_eligible_sum / s.eligible_count if s.eligible_count > 0 else None
            per_layer[str(l_idx)] = {
                "query_count": s.query_count,
                "eligible_count": s.eligible_count,
                "active_kl_count": s.active_kl_count,
                "kl_mean": (s.kl_sum / s.active_kl_count) if s.active_kl_count > 0 else None,
                "mass_recall_all_mean": s.mass_recall_sum / s.query_count,
                "mass_recall_eligible_mean": (
                    s.mass_recall_eligible_sum / s.eligible_count if s.eligible_count > 0 else None
                ),
                "mass_recall_eligible_p05": m_p05,
                "candidate_recall_eligible_mean": (
                    s.candidate_recall_eligible_sum / s.eligible_count if s.eligible_count > 0 else None
                ),
                "candidate_recall_eligible_p05": c_p05,
                "token_oracle_recall_eligible_mean": (
                    s.token_oracle_recall_eligible_sum / s.eligible_count if s.eligible_count > 0 else None
                ),
                "token_oracle_recall_eligible_p05": tc_p05,
                "scored_candidates_mean": s.scored_candidates_sum / s.query_count,
                "scored_candidates_eligible_mean": sc_el_mean,
                "token_level_candidates_eligible_mean": nv_el_mean,
                "score_target_reduction_ratio": (
                    (nv_el_mean / sc_el_mean) if (nv_el_mean and sc_el_mean and sc_el_mean > 0) else None
                ),
                "total_scored_candidates": int(round(s.scored_candidates_sum)),
                "effective_tokens_mean": s.effective_tokens_sum / s.query_count,
                "effective_tokens_eligible_mean": (
                    s.effective_tokens_eligible_sum / s.eligible_count if s.eligible_count > 0 else None
                ),
                "effective_tokens_min": s.effective_tokens_min,
                "effective_tokens_max": s.effective_tokens_max,
            }

        global_dict: dict[str, Any] | None = None
        if tot_q > 0:
            gm_p05 = (
                float(np.percentile(np.concatenate(all_mass_el), 5))
                if self.collect_quantiles and all_mass_el
                else None
            )
            gc_p05 = (
                float(np.percentile(np.concatenate(all_cand_el), 5))
                if self.collect_quantiles and all_cand_el
                else None
            )
            gtc_p05 = (
                float(np.percentile(np.concatenate(all_tok_cand_el), 5))
                if self.collect_quantiles and all_tok_cand_el
                else None
            )
            g_sc_el = (tot_sc_el / tot_el) if tot_el > 0 else None
            g_nv_el = (tot_nv_el / tot_el) if tot_el > 0 else None
            global_dict = {
                "query_count": tot_q,
                "eligible_count": tot_el,
                "active_kl_count": tot_kl_cnt,
                "kl_mean": (tot_kl / tot_kl_cnt) if tot_kl_cnt > 0 else None,
                "mass_recall_all_mean": tot_mr / tot_q,
                "mass_recall_eligible_mean": (tot_mr_el / tot_el) if tot_el > 0 else None,
                "mass_recall_eligible_p05": gm_p05,
                "candidate_recall_eligible_mean": (tot_cr_el / tot_el) if tot_el > 0 else None,
                "candidate_recall_eligible_p05": gc_p05,
                "token_oracle_recall_eligible_mean": (tot_tcr_el / tot_el) if tot_el > 0 else None,
                "token_oracle_recall_eligible_p05": gtc_p05,
                "scored_candidates_mean": tot_sc / tot_q,
                "scored_candidates_eligible_mean": g_sc_el,
                "token_level_candidates_eligible_mean": g_nv_el,
                "score_target_reduction_ratio": (
                    (g_nv_el / g_sc_el) if (g_nv_el and g_sc_el and g_sc_el > 0) else None
                ),
                "total_scored_candidates": int(round(tot_sc)),
                "effective_tokens_mean": tot_eff / tot_q,
                "effective_tokens_eligible_mean": (tot_eff_el / tot_el) if tot_el > 0 else None,
                "effective_tokens_min": g_min,
                "effective_tokens_max": g_max,
            }
        return {
            "token_budget": self.token_budget,
            "block_size": self.block_size,
            "teacher_pool": self.teacher_pool,
            "global": global_dict,
            "layers": per_layer,
        }


class IndexedSparseAttentionBackend:
    """Adapter backend executing causal Top-K attention (r=1 token or r>1 micro-block Indexers).

    Uses PyTorch dense-mask sparse attention math (AGENTS.md Section 3.3 reference correctness;
    does NOT omit compute).
    """

    def __init__(
        self,
        indexer_bank: IndexerBank,
        token_budget: int,
        *,
        diagnostics: SparseEvalDiagnostics | None = None,
        return_selected_positions: bool = False,
        record_last_scores: bool = False,
        core_kernel: str = "dense_mask",
        rocm_single_kernel_decode: bool = False,
    ) -> None:
        if core_kernel not in ("dense_mask", "triton"):
            raise ValueError(f"core_kernel must be 'dense_mask' or 'triton', got {core_kernel!r}")
        self.indexer_bank = indexer_bank
        self.token_budget = int(token_budget)
        self.diagnostics = diagnostics
        self.return_selected_positions = return_selected_positions
        self.record_last_scores = record_last_scores
        self.core_kernel = core_kernel
        # Phase 8A opt-in (default False): HIP single-kernel Decode schedule for `core_kernel="triton"`.
        self.rocm_single_kernel_decode = bool(rocm_single_kernel_decode)
        self.last_scores: dict[int, torch.Tensor] = {}
        self.last_selected_positions: dict[int, torch.LongTensor] = {}

    @torch.no_grad()
    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        validate_attention_inputs(inputs)
        if not self.indexer_bank.has_layer(inputs.layer_idx):
            return dense_attention_reference(
                inputs, query_chunk_size=query_chunk_size, observer=observer
            )
        if inputs.hidden_states is None:
            raise ValueError("IndexedSparseAttentionBackend requires inputs.hidden_states.")

        layer_idx = int(inputs.layer_idx)
        layer_indexer = self.indexer_bank.get_layer(layer_idx)
        r = int(self.indexer_bank.config.block_size)
        b, hq, tq, _d = inputs.query.shape
        _bk, hkv, tk, _dk = inputs.key.shape
        dv = inputs.value.shape[-1]
        n_rep = hq // hkv

        logical_causal = (
            (inputs.query_positions[:, :, None] >= 0)
            & (inputs.key_positions[:, None, :] >= 0)
            & (inputs.key_positions[:, None, :] <= inputs.query_positions[:, :, None])
        )
        effective_mask = inputs.valid_mask & logical_causal

        prepared = prepare_indexer_block_state(
            inputs, layer_indexer, effective_mask, block_size=r
        )
        blk_keys = prepared.block_keys
        blk_pos = prepared.block_positions
        blk_elig_full = prepared.block_eligible_mask
        token_to_block = prepared.token_to_block
        is_contig = prepared.is_contiguous_blocks
        n_blk = prepared.num_blocks

        use_triton_fast = (
            self.core_kernel == "triton"
            and self.diagnostics is None
            and observer is None
            and not inputs.return_attn_probs
            and not inputs.training
            and triton_available()
            and inputs.query.is_cuda
            and inputs.query.dtype in (torch.float32, torch.bfloat16)
        )
        if use_triton_fast:
            k_rep_t = None
            v_rep = None
        else:
            k_rep = repeat_kv(inputs.key, n_rep)
            v_rep = repeat_kv(inputs.value, n_rep)
            k_rep_t = k_rep.transpose(2, 3)

        if query_chunk_size is None or query_chunk_size <= 0 or tq <= query_chunk_size:
            chunk_bounds = [(0, tq)]
        else:
            chunk_bounds = [
                (start, min(start + query_chunk_size, tq))
                for start in range(0, tq, query_chunk_size)
            ]

        out_full = torch.empty((b, hq, tq, dv), dtype=inputs.query.dtype, device=inputs.query.device)
        attn_chunks: list[torch.Tensor] | None = [] if inputs.return_attn_probs else None
        score_chunks: list[torch.Tensor] | None = [] if self.record_last_scores else None
        pos_chunks: list[torch.Tensor] | None = [] if self.return_selected_positions else None

        for start, end in chunk_bounds:
            q_chunk = inputs.query[:, :, start:end, :]
            h_chunk = inputs.hidden_states[:, start:end, :]
            q_pos_chunk = inputs.query_positions[:, start:end]
            mask_chunk = effective_mask[:, start:end, :]

            if r == 1:
                idx_scores = layer_indexer.score_chunk(h_chunk, q_pos_chunk, blk_keys)
                sel_mask, sel_pos = select_topk_tokens_from_scores(
                    idx_scores,
                    inputs.key_positions,
                    mask_chunk,
                    self.token_budget,
                    return_positions=self.return_selected_positions,
                )
                blk_elig_chunk = None
                sel_blocks_chunk = None
            else:
                assert blk_pos is not None and blk_elig_full is not None and token_to_block is not None
                blk_elig_chunk = blk_elig_full[:, start:end, :]
                if n_blk > 0:
                    idx_scores = layer_indexer.score_chunk(h_chunk, q_pos_chunk, blk_keys)
                else:
                    idx_scores = torch.empty(
                        (b, end - start, 0), dtype=torch.float32, device=inputs.query.device
                    )
                sel_mask, sel_blocks_chunk, sel_pos = select_topk_blocks_from_scores(
                    idx_scores,
                    blk_pos,
                    blk_elig_chunk,
                    q_pos_chunk,
                    inputs.key_positions,
                    mask_chunk,
                    token_to_block,
                    self.token_budget,
                    r,
                    is_contiguous_blocks=is_contig,
                    return_positions=self.return_selected_positions,
                )

            chunk_out, teacher_a, probs_out = run_sparse_core_chunk(
                q_chunk=q_chunk,
                k_rep_t=k_rep_t,
                v_rep=v_rep,
                scaling=inputs.scaling,
                sel_mask=sel_mask,
                mask_chunk=mask_chunk,
                q_pos_chunk=q_pos_chunk,
                key_positions=inputs.key_positions,
                layer_idx=layer_idx,
                out_dtype=inputs.query.dtype,
                dropout_p=inputs.dropout_p,
                training=inputs.training,
                return_attn_probs=inputs.return_attn_probs,
                observer=observer,
                compute_teacher=(self.diagnostics is not None),
                core_kernel=self.core_kernel,
                k_raw=inputs.key,
                v_raw=inputs.value,
                max_slots=self.token_budget,
                rocm_single_kernel_decode=self.rocm_single_kernel_decode,
            )

            if self.diagnostics is not None:
                assert teacher_a is not None
                self.diagnostics.record_chunk(
                    layer_idx,
                    idx_scores,
                    teacher_a,
                    mask_chunk,
                    sel_mask,
                    block_eligible_mask=blk_elig_chunk,
                    selected_blocks_mask=sel_blocks_chunk,
                    token_to_block=token_to_block,
                    is_contiguous_blocks=is_contig,
                    query_positions=q_pos_chunk,
                    key_positions=inputs.key_positions,
                )

            if score_chunks is not None:
                score_chunks.append(idx_scores.detach().cpu())
            if pos_chunks is not None and sel_pos is not None:
                pos_chunks.append(sel_pos)

            out_full[:, :, start:end, :] = chunk_out
            if attn_chunks is not None and probs_out is not None:
                attn_chunks.append(probs_out)

        if score_chunks is not None:
            self.last_scores[layer_idx] = torch.cat(score_chunks, dim=1)
        selected_positions = torch.cat(pos_chunks, dim=1) if pos_chunks is not None else None
        if selected_positions is not None and self.record_last_scores:
            self.last_selected_positions[layer_idx] = selected_positions.detach().cpu()

        return AttentionOutput(
            output=out_full,
            selected_positions=selected_positions,
            diagnostics={"attn_weights": torch.cat(attn_chunks, dim=2) if attn_chunks is not None else None},
        )


# Descriptive Phase 8A contract name for the learned-Indexer sparse backend; the class keeps its
# historical `IndexedSparseAttentionBackend` name, so this alias must not become a second class.
LearnedIndexerSparseBackend = IndexedSparseAttentionBackend
