"""PyTorch dense-mask reference attention kernels.

IMPORTANT (AGENTS.md Section 3.3):
    This module is a reference implementation for mathematical and causal correctness ONLY.
    It does NOT omit compute or reduce runtime/memory complexity. Real sparse gather/block
    kernels must be validated against this reference before measuring speedups.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hhsa.core.contracts import AttentionInputs, AttentionOutput, validate_attention_inputs
from hhsa.core.observer import AttentionObserver


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads along the head dimension for GQA/MHA/MQA: [B, Hkv, T, D] -> [B, Hq, T, D]."""
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return expanded.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def selected_positions_to_mask(
    selected_positions: torch.LongTensor,
    key_positions: torch.LongTensor,
    valid_mask: torch.BoolTensor,
) -> torch.BoolTensor:
    """Convert logical selected_positions [B, Tq, K] (-1 = empty) into a [B, Tq, Tk] boolean mask.

    Handles duplicates, empty selections (K == 0 or all -1), K >= Tk, and arbitrary physical key ordering.
    """
    if selected_positions.ndim != 3:
        raise ValueError(
            f"Expected 3D selected_positions [B, Tq, K], got {tuple(selected_positions.shape)}"
        )
    if selected_positions.shape[:2] != valid_mask.shape[:2]:
        raise ValueError(
            f"selected_positions batch/query shape {tuple(selected_positions.shape[:2])} "
            f"!= valid_mask {tuple(valid_mask.shape[:2])}"
        )

    if selected_positions.shape[-1] == 0:
        return torch.zeros_like(valid_mask, dtype=torch.bool)

    sel = selected_positions.unsqueeze(-1)  # [B, Tq, K, 1]
    k_pos = key_positions[:, None, None, :]  # [B, 1, 1, Tk]
    match = (sel >= 0) & (k_pos >= 0) & (sel == k_pos)
    return match.any(dim=2) & valid_mask


def dense_attention_reference(
    inputs: AttentionInputs,
    query_chunk_size: int | None = None,
    observer: AttentionObserver | None = None,
) -> AttentionOutput:
    """Exact causal dense-mask reference attention matching eager Transformer math.

    Computes softmax in FP32 and casts probabilities back to query.dtype before multiplying by V,
    matching Hugging Face eager_attention_forward. Queries with no valid keys produce zero output
    (no NaNs).
    """
    validate_attention_inputs(inputs)

    b, hq, tq, _d = inputs.query.shape
    _bk, hkv, _tk, _dk = inputs.key.shape
    dv = inputs.value.shape[-1]
    n_rep = hq // hkv

    # Enforce strict logical causality unless caller explicitly forwards a native multimodal 4D mask
    non_pad = (inputs.query_positions[:, :, None] >= 0) & (inputs.key_positions[:, None, :] >= 0)
    if inputs.honor_bidirectional_valid_mask:
        effective_mask = inputs.valid_mask & non_pad
    else:
        logical_causal = non_pad & (inputs.key_positions[:, None, :] <= inputs.query_positions[:, :, None])
        effective_mask = inputs.valid_mask & logical_causal

    k_rep = repeat_kv(inputs.key, n_rep)
    v_rep = repeat_kv(inputs.value, n_rep)
    k_rep_t = k_rep.transpose(2, 3)

    if query_chunk_size is None or query_chunk_size <= 0 or tq <= query_chunk_size:
        chunk_starts = [(0, tq)]
    else:
        chunk_starts = [
            (start, min(start + query_chunk_size, tq)) for start in range(0, tq, query_chunk_size)
        ]

    if len(chunk_starts) == 1:
        q_chunk = inputs.query
        mask_chunk = effective_mask
        scores = torch.matmul(q_chunk, k_rep_t) * inputs.scaling
        scores_fp32 = scores.float().masked_fill(~mask_chunk[:, None, :, :], float("-inf"))
        has_valid = mask_chunk[:, None, :, :].any(dim=-1, keepdim=True)
        probs_fp32 = torch.softmax(scores_fp32, dim=-1)
        probs_fp32 = torch.where(has_valid, probs_fp32, torch.zeros_like(probs_fp32))

        if observer is not None:
            observer.on_attention_chunk(
                inputs.layer_idx,
                inputs.query_positions,
                inputs.key_positions,
                probs_fp32,
                mask_chunk,
            )

        probs = probs_fp32.to(inputs.query.dtype)
        if inputs.training and inputs.dropout_p > 0.0:
            probs = F.dropout(probs, p=inputs.dropout_p, training=True)

        out = torch.matmul(probs, v_rep)
        diagnostics = {"attn_weights": probs if inputs.return_attn_probs else None}
        return AttentionOutput(output=out, selected_positions=None, diagnostics=diagnostics)

    out_full = torch.empty((b, hq, tq, dv), dtype=inputs.query.dtype, device=inputs.query.device)
    attn_chunks: list[torch.Tensor] | None = [] if inputs.return_attn_probs else None

    for start, end in chunk_starts:
        q_chunk = inputs.query[:, :, start:end, :]
        q_pos_chunk = inputs.query_positions[:, start:end]
        mask_chunk = effective_mask[:, start:end, :]

        scores = torch.matmul(q_chunk, k_rep_t) * inputs.scaling
        scores_fp32 = scores.float().masked_fill(~mask_chunk[:, None, :, :], float("-inf"))
        has_valid = mask_chunk[:, None, :, :].any(dim=-1, keepdim=True)
        probs_fp32 = torch.softmax(scores_fp32, dim=-1)
        probs_fp32 = torch.where(has_valid, probs_fp32, torch.zeros_like(probs_fp32))

        if observer is not None:
            observer.on_attention_chunk(
                inputs.layer_idx,
                q_pos_chunk,
                inputs.key_positions,
                probs_fp32,
                mask_chunk,
            )

        probs = probs_fp32.to(inputs.query.dtype)
        if inputs.training and inputs.dropout_p > 0.0:
            probs = F.dropout(probs, p=inputs.dropout_p, training=True)

        out_full[:, :, start:end, :] = torch.matmul(probs, v_rep)
        if attn_chunks is not None:
            attn_chunks.append(probs)

    diagnostics = {
        "attn_weights": torch.cat(attn_chunks, dim=2) if attn_chunks is not None else None
    }
    return AttentionOutput(output=out_full, selected_positions=None, diagnostics=diagnostics)


def sparse_attention_reference(
    inputs: AttentionInputs,
    selected_positions: torch.LongTensor | None = None,
    query_chunk_size: int | None = None,
    observer: AttentionObserver | None = None,
) -> AttentionOutput:
    """Reference attention restricted to logical selected_positions (or dense when None)."""
    if selected_positions is None:
        return dense_attention_reference(
            inputs, query_chunk_size=query_chunk_size, observer=observer
        )

    sel_mask = selected_positions_to_mask(
        selected_positions, inputs.key_positions, inputs.valid_mask
    )
    masked_inputs = AttentionInputs(
        query=inputs.query,
        key=inputs.key,
        value=inputs.value,
        query_positions=inputs.query_positions,
        key_positions=inputs.key_positions,
        valid_mask=sel_mask,
        scaling=inputs.scaling,
        layer_idx=inputs.layer_idx,
        hidden_states=inputs.hidden_states,
        doc_ids=inputs.doc_ids,
        indexer_state=inputs.indexer_state,
        candidate_state=inputs.candidate_state,
        dropout_p=inputs.dropout_p,
        training=inputs.training,
        return_attn_probs=inputs.return_attn_probs,
    )
    res = dense_attention_reference(
        masked_inputs, query_chunk_size=query_chunk_size, observer=observer
    )
    res.selected_positions = selected_positions
    return res
