"""Phase 6a: Independent cross-layer Main KV cache sharing.

Stores Main K/V only on designated donor layers and reuses the donor's K/V on follower
layers, reducing physical KV bytes/token proportionally to `num_donors / num_layers`
(`AGENTS.md` §11). Enforces strict layer causality (`donor_layer < follower_layer`) and
per-request isolation.

`share_keys` / `share_values` allow K-only or V-only sharing: the follower keeps its own
unshared tensor but physically stores only the shared donor tensor, so exact byte accounting
reflects e.g. 100% K + 50% V for a g=2 V-only configuration (~1.33x compression).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Callable

import torch

from hhsa.core.contracts import AttentionInputs, AttentionOutput, validate_attention_inputs
from hhsa.core.observer import AttentionObserver


@dataclass(frozen=True)
class SharedKVConfig:
    """Configuration for Phase 6a cross-layer Main KV sharing."""

    share_group_size: int = 2
    warmup_independent_layers: int = 0
    follower_to_donor: dict[int, int] | None = None
    share_keys: bool = True
    share_values: bool = True

    def validate(self) -> None:
        if self.share_group_size < 1:
            raise ValueError(f"share_group_size must be >= 1, got {self.share_group_size}")
        if self.warmup_independent_layers < 0:
            raise ValueError(
                f"warmup_independent_layers must be >= 0, got {self.warmup_independent_layers}"
            )
        if not self.share_keys and not self.share_values:
            raise ValueError("At least one of share_keys/share_values must be True")
        if self.follower_to_donor is not None:
            norm = {int(f): int(d) for f, d in self.follower_to_donor.items()}
            for f, d in norm.items():
                if d < 0 or f < 0 or d >= f:
                    raise ValueError(
                        f"follower_to_donor must satisfy 0 <= donor < follower, got {f}<-{d}"
                    )
                if d in norm:
                    raise ValueError(f"donor layer {d} cannot itself be a follower")


def build_kv_donor_map(
    layer_indices: Iterable[int],
    config: SharedKVConfig,
) -> dict[int, int]:
    """Return mapping `layer_idx -> donor_layer_idx` (donor maps to itself)."""
    config.validate()
    ordered = sorted({int(i) for i in layer_indices})
    ordered_set = set(ordered)
    if config.follower_to_donor is not None:
        mapping = {int(f): int(d) for f, d in config.follower_to_donor.items()}
        for f, d in mapping.items():
            if f not in ordered_set or d not in ordered_set:
                raise ValueError(
                    f"follower_to_donor pair ({f}<-{d}) outside layer_indices={ordered}"
                )
        return {lid: mapping.get(lid, lid) for lid in ordered}

    g = config.share_group_size
    w = min(config.warmup_independent_layers, len(ordered))
    donor_map: dict[int, int] = {}
    for pos, lid in enumerate(ordered):
        if pos < w:
            donor_map[lid] = lid
        else:
            rel = pos - w
            leader_pos = w + (rel // g) * g
            donor_map[lid] = ordered[leader_pos]
    return donor_map


@dataclass
class _DonorKVEntry:
    key: torch.Tensor | None
    value: torch.Tensor | None
    key_positions: torch.LongTensor
    num_tokens: int
    orig_dtype_bytes: int
    head_dim_k: int
    head_dim_v: int
    num_kv_heads: int
    batch_size: int

    @property
    def total_bytes(self) -> int:
        total = 0
        if self.key is not None:
            total += int(self.key.numel() * self.key.element_size())
        if self.value is not None:
            total += int(self.value.numel() * self.value.element_size())
        return total


class SharedKVCache:
    """Stores Main KV tensors only for donor layers and serves followers by reference.

    With partial sharing the follower entry physically stores the tensor it does NOT share
    (e.g. its own K under V-only sharing), so `total_bytes` is the true resident KV size.
    """

    def __init__(
        self,
        donor_map: dict[int, int],
        *,
        share_keys: bool = True,
        share_values: bool = True,
    ) -> None:
        if not share_keys and not share_values:
            raise ValueError("At least one of share_keys/share_values must be True")
        self.donor_map = dict(donor_map)
        self.share_keys = bool(share_keys)
        self.share_values = bool(share_values)
        self._donors: dict[tuple[str, int], _DonorKVEntry] = {}
        self._all_layers_seen: set[int] = set()
        self.peak_total_bytes: int = 0

    def clear(self, request_id: str | None = None) -> None:
        if request_id is None:
            self._donors.clear()
        else:
            for k in [k for k in self._donors if k[0] == request_id]:
                del self._donors[k]

    def resolve_kv(
        self,
        *,
        request_id: str,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        key_positions: torch.LongTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lid = int(layer_idx)
        self._all_layers_seen.add(lid)
        donor = self.donor_map.get(lid, lid)
        is_donor = donor == lid
        donor_entry: _DonorKVEntry | None = None

        if not is_donor:
            donor_entry = self._donors.get((request_id, donor))
            if donor_entry is None:
                raise KeyError(
                    f"SharedKVCache missing donor layer {donor} for follower layer {lid} "
                    f"(request={request_id!r})"
                )
            if donor_entry.key_positions.shape != key_positions.shape or not torch.equal(
                donor_entry.key_positions, key_positions
            ):
                raise ValueError(
                    f"SharedKVCache position mismatch between donor layer {donor} and "
                    f"follower layer {lid}"
                )
            if self.share_keys:
                if donor_entry.key is None or donor_entry.key.shape != key.shape:
                    raise ValueError(
                        f"SharedKVCache donor layer {donor} Key is missing or shape-mismatched "
                        f"for follower layer {lid}"
                    )
            if self.share_values:
                if donor_entry.value is None or donor_entry.value.shape != value.shape:
                    raise ValueError(
                        f"SharedKVCache donor layer {donor} Value is missing or shape-mismatched "
                        f"for follower layer {lid}"
                    )

        b, hkv, tk, dk = key.shape
        dv = value.shape[-1]
        store_key = is_donor or not self.share_keys
        store_value = is_donor or not self.share_values
        if store_key or store_value:
            self._donors[(request_id, lid)] = _DonorKVEntry(
                key=key if store_key else None,
                value=value if store_value else None,
                key_positions=key_positions,
                num_tokens=tk,
                orig_dtype_bytes=key.element_size(),
                head_dim_k=dk,
                head_dim_v=dv,
                num_kv_heads=hkv,
                batch_size=b,
            )
            cur = sum(e.total_bytes for e in self._donors.values())
            if cur > self.peak_total_bytes:
                self.peak_total_bytes = cur

        if is_donor:
            return key, value
        assert donor_entry is not None
        k_eff = donor_entry.key if self.share_keys else key
        v_eff = donor_entry.value if self.share_values else value
        assert k_eff is not None and v_eff is not None
        return k_eff, v_eff

    def summary(self) -> dict[str, Any]:
        total_layers = max(len(self.donor_map), len(self._all_layers_seen))
        unique_donors = sorted({d for d in self.donor_map.values()})
        total_b = sum(e.total_bytes for e in self._donors.values())
        sample = next(iter(self._donors.values()), None)
        tokens = (sample.num_tokens * sample.batch_size) if sample is not None else 0
        base_b = (
            total_layers
            * sample.batch_size
            * sample.num_kv_heads
            * sample.num_tokens
            * (sample.head_dim_k + sample.head_dim_v)
            * sample.orig_dtype_bytes
            if sample is not None
            else 0
        )
        if self.share_keys and self.share_values:
            kv_share_mode = "kv"
        elif self.share_keys:
            kv_share_mode = "k_only"
        else:
            kv_share_mode = "v_only"
        return {
            "kv_mode": "shared_kv",
            "kv_share_mode": kv_share_mode,
            "share_keys": self.share_keys,
            "share_values": self.share_values,
            "total_layers": total_layers,
            "num_donor_layers": len(unique_donors),
            "num_stored_key_layers": sum(1 for e in self._donors.values() if e.key is not None),
            "num_stored_value_layers": sum(
                1 for e in self._donors.values() if e.value is not None
            ),
            "donor_layers": unique_donors,
            "tokens_cached": tokens,
            "total_bytes": total_b,
            "baseline_bytes": base_b,
            "kv_bytes_per_token": (total_b / tokens) if tokens > 0 else None,
            "baseline_kv_bytes_per_token": (base_b / tokens) if tokens > 0 else None,
            "compression_ratio": (base_b / total_b) if total_b > 0 else None,
            "peak_total_bytes": self.peak_total_bytes,
        }


class SharedKVBackend:
    """Backend wrapper applying Phase 6a cross-layer Main KV sharing."""

    def __init__(
        self,
        inner_backend: Callable[..., AttentionOutput],
        layer_indices: Iterable[int],
        config: SharedKVConfig,
    ) -> None:
        config.validate()
        self.inner_backend = inner_backend
        self.config = config
        self.layer_indices = sorted({int(i) for i in layer_indices})
        self.donor_map = build_kv_donor_map(self.layer_indices, config)
        self.kv_cache = SharedKVCache(
            self.donor_map,
            share_keys=config.share_keys,
            share_values=config.share_values,
        )

    @torch.no_grad()
    def __call__(
        self,
        inputs: AttentionInputs,
        query_chunk_size: int | None = None,
        observer: AttentionObserver | None = None,
    ) -> AttentionOutput:
        validate_attention_inputs(inputs)
        lid = int(inputs.layer_idx)
        req_id = str(inputs.request_id) if inputs.request_id else "default"
        if self.layer_indices and lid == self.layer_indices[0]:
            self.kv_cache.clear(req_id)
        if lid not in self.donor_map:
            return self.inner_backend(inputs, query_chunk_size=query_chunk_size, observer=observer)

        k_eff, v_eff = self.kv_cache.resolve_kv(
            request_id=req_id,
            layer_idx=lid,
            key=inputs.key,
            value=inputs.value,
            key_positions=inputs.key_positions,
        )
        shared_inputs = AttentionInputs(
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
        return self.inner_backend(shared_inputs, query_chunk_size=query_chunk_size, observer=observer)
