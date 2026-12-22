"""Model-agnostic contracts separating Transformer adapters from HHSA Core."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass(frozen=True)
class ModelSpec:
    """Architecture metadata extracted dynamically by an Adapter (never hardcoded in Core)."""

    model_family: str
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    max_position_embeddings: int
    rope_theta: float | None
    vocab_size: int
    sliding_window: int | None = None


@dataclass
class AttentionInputs:
    """Canonical inputs passed from a model Adapter into HHSA Core / reference kernels.

    Shapes:
        query: [B, Hq, Tq, D]
        key: [B, Hkv, Tk, D]
        value: [B, Hkv, Tk, Dv]
        query_positions: [B, Tq] logical absolute positions (>= 0, or -1 for padding)
        key_positions: [B, Tk] logical absolute positions (>= 0, or -1 for padding)
        valid_mask: [B, Tq, Tk] boolean mask where True permits attention
        hidden_states: optional [B, Tq, hidden_size] for downstream Phase 2+ Indexer projections
        kivi_cache: optional Phase 6 Step 3b `HHSAKiviCache`-compatible store owned by the
            adapter for this layer. When set together with `total_kv_len`, `key`/`value` hold
            only the current incoming slice `[B, Hkv, Tq, D]` while `key_positions` and
            `valid_mask` still describe the full logical history `Tk = total_kv_len`.
        total_kv_len: optional logical cached history length `Tk`. Only consulted when
            `kivi_cache` is not None; `None` keeps the exact pre-Step-3b semantics.
        all_valid_mask: opt-in hint (default False) that every `(query, key)` pair in
            `valid_mask` is True, i.e. `valid_mask` carries no padding information and is
            purely a causal-processed broadcast (Wave 1 B1 fast runtime). Backends must keep
            consuming `valid_mask` unchanged when this is False. It is only ever set by an
            adapter that proved the mask is an all-True broadcast view, so a backend may use
            it to skip materializing `[B, Tq, Tk]` logical/causal masks without changing
            results.
        shared_proj_p: optional raw shared K/V projection `p = k_proj(hidden_states)` of
            shape `[B, Hkv, Tq, D]` taken **before** `k_norm`/`v_norm`/RoPE on Gemma 4
            `attention_k_eq_v=True` full-attention layers. Adapters emit it only when the
            active backend opts in (`requires_shared_proj_p = True`); `key`/`value` remain
            the final post-norm/post-RoPE tensors. Backends that cache or reconstruct the
            shared projection (e.g. Shared-Projection KV) must consume `shared_proj_p`
            instead of reusing `key` as `p`, otherwise norm/RoPE would be applied twice.
    """

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    query_positions: torch.LongTensor
    key_positions: torch.LongTensor
    valid_mask: torch.BoolTensor
    scaling: float
    layer_idx: int
    hidden_states: torch.Tensor | None = None
    doc_ids: torch.LongTensor | None = None
    indexer_state: Any | None = None
    candidate_state: Any | None = None
    request_id: str | None = None
    dropout_p: float = 0.0
    training: bool = False
    return_attn_probs: bool = False
    all_valid_mask: bool = False
    kivi_cache: Any | None = None
    total_kv_len: int | None = None
    shared_proj_p: torch.Tensor | None = None
    k_norm_weight: torch.Tensor | None = None
    honor_bidirectional_valid_mask: bool = False
    universal_static_cache: Any | None = None
    universal_cache_bridge: Any | None = None


@dataclass
class AttentionOutput:
    """Canonical output returned by HHSA Core / reference kernels.

    Shapes:
        output: [B, Hq, Tq, Dv]
        selected_positions: optional [B, Tq, K] logical absolute positions (-1 for empty slots)
    """

    output: torch.Tensor
    selected_positions: torch.LongTensor | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def validate_attention_inputs(inputs: AttentionInputs) -> None:
    """Validate tensor shapes, dtypes, and GQA head divisibility of AttentionInputs."""
    q, k, v = inputs.query, inputs.key, inputs.value
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D tensors for Q/K/V, got shapes {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )

    b, hq, tq, d = q.shape
    bk, hkv, tk, dk = k.shape
    bv, hkv_v, tk_v, _dv = v.shape

    if b != bk or b != bv:
        raise ValueError(f"Batch size mismatch: Q={b}, K={bk}, V={bv}")
    if hkv != hkv_v:
        raise ValueError(f"KV head mismatch: K={hkv}, V={hkv_v}")
    if hq % hkv != 0:
        raise ValueError(f"Hq ({hq}) must be divisible by Hkv ({hkv}) for GQA/MHA/MQA")
    if tk != tk_v:
        raise ValueError(f"Key/Value sequence length mismatch: K={tk}, V={tk_v}")
    if d != dk:
        raise ValueError(f"Q/K head_dim mismatch: Q={d}, K={dk}")

    if inputs.query_positions.shape != (b, tq):
        raise ValueError(
            f"query_positions shape {tuple(inputs.query_positions.shape)} != expected {(b, tq)}"
        )

    # Phase 6 Step 3b: a KIVI-backed cache holds the logical history while `key`/`value` may
    # carry only the current incoming slice. Validation then sizes positions/masks against
    # `total_kv_len`; with no `kivi_cache`/`total_kv_len` the original `Tk = key.shape[2]`
    # contract is unchanged.
    if inputs.kivi_cache is not None and inputs.total_kv_len is not None:
        tk_logical = int(inputs.total_kv_len)
        if tk_logical < tq:
            raise ValueError(
                f"total_kv_len ({tk_logical}) must be >= query length ({tq})"
            )
        if tk not in (tq, tk_logical):
            raise ValueError(
                f"KIVI-backed key length must be the incoming query length ({tq}) or the "
                f"logical history length ({tk_logical}), got {tk}"
            )
        expected_key_length = tk_logical
    else:
        expected_key_length = tk

    if inputs.key_positions.shape != (b, expected_key_length):
        raise ValueError(
            f"key_positions shape {tuple(inputs.key_positions.shape)} != "
            f"expected {(b, expected_key_length)}"
        )
    if inputs.query_positions.dtype.is_floating_point or inputs.key_positions.dtype.is_floating_point:
        raise TypeError("query_positions and key_positions must be integer tensors")

    if inputs.valid_mask.shape != (b, tq, expected_key_length):
        raise ValueError(
            f"valid_mask shape {tuple(inputs.valid_mask.shape)} != "
            f"expected {(b, tq, expected_key_length)}"
        )
    if inputs.valid_mask.dtype != torch.bool:
        raise TypeError(f"valid_mask must have dtype torch.bool, got {inputs.valid_mask.dtype}")

    if inputs.shared_proj_p is not None:
        proj = inputs.shared_proj_p
        if proj.ndim != 4:
            raise ValueError(
                f"Expected 4D shared_proj_p [B, Hkv, Tq, D], got shape {tuple(proj.shape)}"
            )
        if tuple(int(x) for x in proj.shape) != (b, hkv, tq, d):
            raise ValueError(
                f"shared_proj_p shape {tuple(proj.shape)} != expected {(b, hkv, tq, d)}"
            )
    if inputs.k_norm_weight is not None:
        knw = inputs.k_norm_weight
        if knw.ndim != 1 or int(knw.shape[0]) != d:
            raise ValueError(
                f"k_norm_weight shape {tuple(knw.shape)} != expected {(d,)}"
            )
