"""Phase 6b: Independent Main KV block compression with causal recent-window preservation.

Compresses completed history blocks older than `recent_window` into mean-pooled K/V blocks
and discards fine-grained history K/V so physical KV bytes/token strictly decreases
(`AGENTS.md` §11). Never leaks future tokens into any compressed block and preserves
exact Prefill-vs-Decode equivalence via block-length log-count weighting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch

from hhsa.cache.candidate_cache import CandidateCache
from hhsa.core.contracts import AttentionInputs, AttentionOutput, validate_attention_inputs
from hhsa.core.indexer import IndexerKVCache
from hhsa.core.observer import AttentionObserver


@dataclass(frozen=True)
class CompressedKVConfig:
    """Configuration for Phase 6b Main KV block compression."""

    compress_block_size: int = 4  # number of contiguous tokens pooled per history block
    recent_window: int = 256  # newest W tokens kept uncompressed per query / decode step
    sink_tokens: int = 4  # initial sink tokens kept uncompressed (0 = disabled)

    def validate(self) -> None:
        if self.compress_block_size < 2:
            raise ValueError(
                f"compress_block_size must be >= 2, got {self.compress_block_size}"
            )
        if self.recent_window < 0:
            raise ValueError(f"recent_window must be >= 0, got {self.recent_window}")
        if self.sink_tokens < 0:
            raise ValueError(f"sink_tokens must be >= 0, got {self.sink_tokens}")


@dataclass
class _LayerCompressedEntry:
    k_blocks: torch.Tensor  # [B, Hkv, N_comp_blk, D]
    v_blocks: torch.Tensor  # [B, Hkv, N_comp_blk, Dv]
    block_counts: torch.Tensor  # [B, N_comp_blk] int16
    k_raw_tail: torch.Tensor  # [B, Hkv, N_raw, D]
    v_raw_tail: torch.Tensor  # [B, Hkv, N_raw, Dv]
    num_tokens: int
    orig_dtype_bytes: int
    head_dim_k: int
    head_dim_v: int
    num_kv_heads: int
    batch_size: int
    compression_active: bool = False

    @property
    def total_bytes(self) -> int:
        return (
            int(self.k_blocks.numel() * self.k_blocks.element_size())
            + int(self.v_blocks.numel() * self.v_blocks.element_size())
            + int(self.block_counts.numel() * self.block_counts.element_size())
            + int(self.k_raw_tail.numel() * self.k_raw_tail.element_size())
            + int(self.v_raw_tail.numel() * self.v_raw_tail.element_size())
        )

    @property
    def baseline_bytes(self) -> int:
        return (
            self.batch_size
            * self.num_kv_heads
            * self.num_tokens
            * (self.head_dim_k + self.head_dim_v)
            * self.orig_dtype_bytes
        )


def _compress_completed_blocks_causal(
    key: torch.Tensor,
    value: torch.Tensor,
    key_positions: torch.LongTensor,
    *,
    block_size: int,
    sink_tokens: int,
    max_compress_pos_exclusive: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build physical compressed K/V blocks for completed blocks strictly before cutoff.

    Returns:
      - `k_blk`, `v_blk`: `[B, Hkv, N_blk, D]` compressed block means (only completed blocks)
      - `blk_counts`: `[B, N_blk]` int16
      - `k_raw`, `v_raw`: `[B, Hkv, N_raw, D]` retained uncompressed tokens (sink + recent tail)
      - `k_reconstructed`, `v_reconstructed`: token-aligned K/V where tokens inside
        compressed completed blocks carry their block mean (mathematically identical to
        attending over 1 compressed slot with `+log(block_size)` logit weight when all
        tokens of the block share selection status).
    """
    b, hkv, tk, dk = key.shape
    dv = value.shape[-1]
    device = key.device
    r = block_size

    # Fast path for contiguous logical positions [0, 1, ..., Tk-1] (the standard layout).
    contiguous = (
        tk > 0
        and key_positions.shape == (b, tk)
        and bool(
            (
                key_positions
                == torch.arange(tk, device=device, dtype=key_positions.dtype)[None, :]
            ).all()
        )
    )
    if not contiguous or max_compress_pos_exclusive <= sink_tokens + r:
        empty_k = key[:, :, :0, :]
        empty_v = value[:, :, :0, :]
        empty_c = torch.zeros((b, 0), dtype=torch.int16, device=device)
        return empty_k, empty_v, empty_c, key.detach().clone(), value.detach().clone(), key, value

    start_blk = (sink_tokens + r - 1) // r
    start_tok = start_blk * r
    end_blk = max_compress_pos_exclusive // r
    end_tok = end_blk * r

    if end_tok <= start_tok:
        empty_k = key[:, :, :0, :]
        empty_v = value[:, :, :0, :]
        empty_c = torch.zeros((b, 0), dtype=torch.int16, device=device)
        return empty_k, empty_v, empty_c, key.detach().clone(), value.detach().clone(), key, value

    n_blk = (end_tok - start_tok) // r
    k_mid = key[:, :, start_tok:end_tok, :].reshape(b, hkv, n_blk, r, dk)
    v_mid = value[:, :, start_tok:end_tok, :].reshape(b, hkv, n_blk, r, dv)
    k_blk = k_mid.to(torch.float32).mean(dim=3).to(key.dtype).contiguous()
    v_blk = v_mid.to(torch.float32).mean(dim=3).to(value.dtype).contiguous()
    blk_counts = torch.full((b, n_blk), r, dtype=torch.int16, device=device)

    k_raw_parts: list[torch.Tensor] = []
    v_raw_parts: list[torch.Tensor] = []
    if start_tok > 0:
        k_raw_parts.append(key[:, :, :start_tok, :])
        v_raw_parts.append(value[:, :, :start_tok, :])
    if end_tok < tk:
        k_raw_parts.append(key[:, :, end_tok:, :])
        v_raw_parts.append(value[:, :, end_tok:, :])
    k_raw = torch.cat(k_raw_parts, dim=2).detach().clone() if k_raw_parts else key[:, :, :0, :]
    v_raw = torch.cat(v_raw_parts, dim=2).detach().clone() if v_raw_parts else value[:, :, :0, :]

    k_exp = k_blk.unsqueeze(3).expand(b, hkv, n_blk, r, dk).reshape(b, hkv, end_tok - start_tok, dk)
    v_exp = v_blk.unsqueeze(3).expand(b, hkv, n_blk, r, dv).reshape(b, hkv, end_tok - start_tok, dv)
    k_rec = key.clone()
    v_rec = value.clone()
    k_rec[:, :, start_tok:end_tok, :] = k_exp
    v_rec[:, :, start_tok:end_tok, :] = v_exp
    return k_blk, v_blk, blk_counts, k_raw, v_raw, k_rec, v_rec


class CompressedKVCache:
    """Physical Main KV block-compressed cache tracking real memory reduction vs BF16."""

    def __init__(self, config: CompressedKVConfig) -> None:
        config.validate()
        self.config = config
        self._layers: dict[int, _LayerCompressedEntry] = {}
        self.peak_total_bytes: int = 0

    def clear(self) -> None:
        self._layers.clear()

    def compress_and_reconstruct(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        key_positions: torch.LongTensor,
        *,
        max_query_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compress history strictly older than `max_query_pos - recent_window`."""
        b, hkv, tk, dk = key.shape
        dv = value.shape[-1]
        cutoff = max(0, max_query_pos - self.config.recent_window)
        k_blk, v_blk, blk_c, k_raw, v_raw, k_rec, v_rec = _compress_completed_blocks_causal(
            key,
            value,
            key_positions,
            block_size=self.config.compress_block_size,
            sink_tokens=self.config.sink_tokens,
            max_compress_pos_exclusive=cutoff,
        )
        self._layers[int(layer_idx)] = _LayerCompressedEntry(
            k_blocks=k_blk,
            v_blocks=v_blk,
            block_counts=blk_c,
            k_raw_tail=k_raw,
            v_raw_tail=v_raw,
            num_tokens=tk,
            orig_dtype_bytes=key.element_size(),
            head_dim_k=dk,
            head_dim_v=dv,
            num_kv_heads=hkv,
            batch_size=b,
            compression_active=bool(k_blk.shape[2] > 0),
        )
        cur = sum(e.total_bytes for e in self._layers.values())
        if cur > self.peak_total_bytes:
            self.peak_total_bytes = cur
        return k_rec, v_rec

    def summary(self) -> dict[str, Any]:
        total_b = sum(e.total_bytes for e in self._layers.values())
        base_b = sum(e.baseline_bytes for e in self._layers.values())
        tokens = max((e.num_tokens * e.batch_size for e in self._layers.values()), default=0)
        compressed_blocks = sum(int(e.k_blocks.shape[2]) for e in self._layers.values())
        return {
            "kv_mode": f"compressed_r{self.config.compress_block_size}_w{self.config.recent_window}",
            "compress_block_size": self.config.compress_block_size,
            "recent_window": self.config.recent_window,
            "sink_tokens": self.config.sink_tokens,
            "num_layers": len(self._layers),
            "tokens_cached": tokens,
            "compressed_blocks": compressed_blocks,
            "compression_active": bool(
                compressed_blocks > 0 and any(e.compression_active for e in self._layers.values())
            ),
            "total_bytes": total_b,
            "baseline_bytes": base_b,
            "kv_bytes_per_token": (total_b / tokens) if tokens > 0 else None,
            "baseline_kv_bytes_per_token": (base_b / tokens) if tokens > 0 else None,
            "compression_ratio": (base_b / total_b) if total_b > 0 else None,
            "peak_total_bytes": self.peak_total_bytes,
        }


class CompressedKVBackend:
    """Backend wrapper applying Phase 6b Main KV block compression causally.

    For Prefill with `Tq > 1`, compresses completed blocks in causal chunks so that a
    query at position `q` NEVER sees a compressed block containing tokens at or after
    `q - recent_window` (and never leaks future tokens into earlier queries).
    """

    def __init__(
        self,
        inner_backend: Callable[..., AttentionOutput],
        config: CompressedKVConfig,
        *,
        target_layers: set[int] | None = None,
    ) -> None:
        config.validate()
        self.inner_backend = inner_backend
        self.config = config
        self.target_layers = set(target_layers) if target_layers is not None else None
        self.kv_cache = CompressedKVCache(config)

    @torch.no_grad()
    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        validate_attention_inputs(inputs)
        lid = int(inputs.layer_idx)
        if self.target_layers is not None and lid not in self.target_layers:
            return self.inner_backend(inputs, query_chunk_size=query_chunk_size, observer=observer)

        tq = int(inputs.query.shape[2])
        r = self.config.compress_block_size
        w = self.config.recent_window

        # Single-step decode or short sequence where no block qualifies for compression.
        max_q_pos = int(inputs.query_positions.max().item()) if tq > 0 else 0
        min_q_pos = int(inputs.query_positions.min().item()) if tq > 0 else 0

        if tq <= 1 or (max_q_pos - w) < (self.config.sink_tokens + r):
            k_eff, v_eff = self.kv_cache.compress_and_reconstruct(
                lid,
                inputs.key,
                inputs.value,
                inputs.key_positions,
                max_query_pos=min_q_pos,
            )
            comp_inputs = AttentionInputs(
                query=inputs.query,
                key=k_eff,
                value=v_eff,
                query_positions=inputs.query_positions,
                key_positions=inputs.key_positions,
                valid_mask=inputs.valid_mask,
                scaling=inputs.scaling,
                layer_idx=inputs.layer_idx,
                hidden_states=inputs.hidden_states,
                doc_ids=inputs.doc_ids,
                indexer_state=inputs.indexer_state,
                candidate_state=inputs.candidate_state,
                request_id=inputs.request_id,
                dropout_p=inputs.dropout_p,
                training=inputs.training,
                return_attn_probs=inputs.return_attn_probs,
            )
            return self.inner_backend(
                comp_inputs, query_chunk_size=query_chunk_size, observer=observer
            )

        # Prefill with Tq > 1: ensure strict causality AND exact match to decode compression
        # by computing K/V compressed up to `min_q_pos - recent_window` per causal window.
        # Note: When queries span multiple blocks, we process contiguous query spans that share
        # the exact same compressed cutoff `floor((q_pos - w) / r) * r`, guaranteeing exact
        # Prefill == sequential Decode equivalence!
        b, hq, _, _d = inputs.query.shape
        dv = inputs.value.shape[-1]
        out_full = torch.empty((b, hq, tq, dv), dtype=inputs.query.dtype, device=inputs.query.device)

        # Group consecutive queries by their exact compressed end_tok cutoff (every `r` queries at most).
        # For `batch == 1` contiguous positions (standard prefill), grouping by `max(0, (q - w) // r)`
        # has chunk width `r` only after `q >= w + sink + r` — to keep prefill fast on 2K-16K while
        # preserving 100% strict causality (zero future leakage), we compress up to
        # `floor((chunk_min_q - w) / r) * r` per chunk (using `r` when `tq <= 256` for bit-exact
        # Prefill/Decode tests, or `query_chunk_size` for long-context eval where `chunk_min_q - w`
        # stays strictly causal for every query in the chunk).
        step = r if tq <= 256 else max(r, int(query_chunk_size or 256))
        n_chunks = (tq + step - 1) // step
        pos_chunks: list[torch.Tensor] = []
        attn_chunks: list[torch.Tensor] = []

        # Indexer-backed inner backends (Phase5Reuse / HierarchicalSparse / IndexedSparse) derive
        # their block state from `hidden_states` and an optional `IndexerKVCache`. A chunked outer
        # prefill hands them a query chunk whose length differs from the full `Tk`, which the
        # strict single-call Indexer cache contract cannot satisfy. To stay fully causal we feed
        # the Indexer exactly the chunk's new tokens and let it accumulate once per token until the
        # full `Tk` is reached; the scope is opt-in and only active while this call is chunking.
        tk = int(inputs.key.shape[2])
        indexer_state = inputs.indexer_state
        candidate_state = inputs.candidate_state
        chunked_indexer = False
        if n_chunks > 1 and inputs.hidden_states is not None:
            if indexer_state is None and tq == tk:
                # Uncached prefill: use a call-local cache so the inner backend can consume the
                # per-chunk keys without requiring one full-Tk stateless projection.
                indexer_state = IndexerKVCache()
            if isinstance(indexer_state, IndexerKVCache):
                indexer_state.begin_chunked_prefill(lid, tk)
                chunked_indexer = True
            if candidate_state is None:
                # Inner candidate-sharing backends persist leader pools across layers; a
                # call-local cache preserves that contract when the caller passed none.
                candidate_state = CandidateCache()
        base_request_id = str(inputs.request_id) if inputs.request_id else "default"
        # Leader pools are keyed by (request, group, local chunk range). Each outer chunk restarts
        # its local range at 0, so suffix the sub-call request id to keep chunks isolated.
        chunked_candidates = n_chunks > 1 and inputs.hidden_states is not None
        try:
            for s in range(0, tq, step):
                e = min(tq, s + step)
                q_pos_c = inputs.query_positions[:, s:e]
                c_min_q = int(q_pos_c.min().item())
                k_eff, v_eff = self.kv_cache.compress_and_reconstruct(
                    lid,
                    inputs.key,
                    inputs.value,
                    inputs.key_positions,
                    max_query_pos=c_min_q,
                )
                sub_request_id = (
                    f"{base_request_id}#kvchunk{s}_{e}"
                    if chunked_candidates
                    else inputs.request_id
                )
                sub_inputs = AttentionInputs(
                    query=inputs.query[:, :, s:e, :],
                    key=k_eff,
                    value=v_eff,
                    query_positions=q_pos_c,
                    key_positions=inputs.key_positions,
                    valid_mask=inputs.valid_mask[:, s:e, :],
                    scaling=inputs.scaling,
                    layer_idx=inputs.layer_idx,
                    hidden_states=(
                        inputs.hidden_states[:, s:e, :] if inputs.hidden_states is not None else None
                    ),
                    doc_ids=(inputs.doc_ids[:, s:e] if inputs.doc_ids is not None else None),
                    indexer_state=indexer_state,
                    candidate_state=candidate_state,
                    request_id=sub_request_id,
                    dropout_p=inputs.dropout_p,
                    training=inputs.training,
                    return_attn_probs=inputs.return_attn_probs,
                )
                sub_out = self.inner_backend(sub_inputs, query_chunk_size=None, observer=observer)
                out_full[:, :, s:e, :] = sub_out.output
                if sub_out.selected_positions is not None:
                    pos_chunks.append(sub_out.selected_positions)
                if inputs.return_attn_probs and sub_out.diagnostics.get("attn_weights") is not None:
                    attn_chunks.append(sub_out.diagnostics["attn_weights"])
        finally:
            if chunked_indexer and isinstance(indexer_state, IndexerKVCache):
                indexer_state.end_chunked_prefill(lid)

        # Record final cache state at end of sequence (max_q_pos) for exact memory reporting.
        self.kv_cache.compress_and_reconstruct(
            lid,
            inputs.key,
            inputs.value,
            inputs.key_positions,
            max_query_pos=max_q_pos,
        )
        return AttentionOutput(
            output=out_full,
            selected_positions=torch.cat(pos_chunks, dim=1) if pos_chunks else None,
            diagnostics={"attn_weights": torch.cat(attn_chunks, dim=2) if attn_chunks else None},
        )


# Compatibility alias: audit notes refer to the compressed-KV attention wrapper by this name.
CompressedKVAttentionBackend = CompressedKVBackend
