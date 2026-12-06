"""Phase 6 Step 3a/3b: KIVI quantized history with Candidate E3 on-demand dequantization.

This module addresses two items of `docs/hhsa_optimization_roadmap.md` at once:

* **Contradiction C-2 (real KV replacement without a duplicate BF16 cache)**
  The existing Phase 6c path (`QuantizedKVCache`) receives the full BF16 K/V tensor from the
  caller and stores a quantized copy next to the caller's `DynamicCache`, so generation keeps
  the BF16 KV *and* the quantized payload. `HHSAKiviCache` is the standalone replacement: it
  owns the only copy of the history and never keeps a full-length BF16 K or V tensor.
* **Candidate E3 (on-demand selected-slot dequantization)**
  `gather_dequantize_slots` reconstructs only the `Ksel` physical slots selected by an
  Indexer, without materialising the dense `[B, Hkv, Tk, D]` dequantized tensor. The dense
  reconstruction remains available as the numerical reference in `dequantize_full`.

Per-layer storage layout (KIVI: per-channel Keys, per-token Values)
-------------------------------------------------------------------
Let `S` be the sink length, `G = group_size`, `w = quantize_recent_window`, `T` the number of
appended tokens and `Nq` the number of quantized (completed) tokens:

    sink_k / sink_v      [B, Hkv, S, D]        original dtype (BF16), S <= config.sink_tokens
    k_quant.payload      [B, Hkv, Ng, G, Dk]   INT8, Ng = Nq // G
                         [B, Hkv, Ng, G/2, Dk] INT4 (two time-adjacent values per byte)
    k_quant.scale        [B, Hkv, Ng, 1, Dk]   per-channel, per time group (scale_dtype)
    k_quant.zero_point   [B, Hkv, Ng, 1, Dk]   asymmetric zero point
    v_quant.payload      [B, Hkv, Nq, Dv]      INT8
                         [B, Hkv, Nq, Dv/G, G/2] INT4 (two head-dim-adjacent values per byte)
    v_quant.scale        [B, Hkv, Nq, 1]       INT8 (one scale per token)
                         [B, Hkv, Nq, Dv/G]    INT4 (one scale per head-dim group)
    v_quant.zero_point   [B, Hkv, Nq, ...]     INT4 only
    residual_k / _v      [B, Hkv, R, D]        unquantized tail, R < w + G
    S + Nq + R == T

Completed time groups are flushed as soon as they are strictly older than the recent window
(`token_index < T - w`) and the flushed BF16 slices are dropped, so live memory shrinks instead
of being retained for the whole sequence. Per-channel Key scales are therefore computed only
from the group's own tokens and never change once flushed (strict causality). Value
quantization of `quantize_kv_tensor` is per token, so flushing time chunks is exact.

Byte accounting is exact: `live_bytes()` recomputes `numel() * element_size()` over every live
tensor (sink, payloads, scales, zero points, residual) and never includes an invented
"equivalent" buffer. `uncompressed_equivalent_bytes()` is the BF16 counterfactual used only to
derive the compression ratio.

All arithmetic follows the canonical `hhsa.cache.quantized_kv_cache` quantizers. The dequantized
values are produced in float32 and cast to the stored original dtype exactly like
`dequantize_kv_per_channel` / `dequantize_kv_tensor`, so E3 slot gathers are bit-identical to
indexing the dense reference reconstruction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterator

import torch

from hhsa.cache.quantized_kv_cache import (
    QuantizedKVConfig,
    QuantizedTensor,
    dequantize_kv_per_channel,
    dequantize_kv_tensor,
    quantize_kv_per_channel,
    quantize_kv_tensor,
)

__all__ = ["HHSAKiviCache", "sparse_attention_from_kivi_slots"]


@dataclass
class _LayerKiviState:
    """Physical, per-layer KIVI storage (see the module docstring for the layout)."""

    batch_size: int
    num_kv_heads: int
    head_dim_k: int
    head_dim_v: int
    orig_dtype: torch.dtype
    orig_element_size: int
    device: torch.device
    num_tokens: int = 0
    num_sink: int = 0
    num_quantized: int = 0
    sink_k: torch.Tensor | None = None
    sink_v: torch.Tensor | None = None
    residual_k: torch.Tensor | None = None
    residual_v: torch.Tensor | None = None
    k_quant: QuantizedTensor | None = None
    v_quant: QuantizedTensor | None = None

    @property
    def num_residual(self) -> int:
        return int(self.num_tokens - self.num_sink - self.num_quantized)

    def tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield `(name, tensor)` for every tensor that currently owns device memory."""
        if self.sink_k is not None:
            yield "sink_k", self.sink_k
        if self.sink_v is not None:
            yield "sink_v", self.sink_v
        if self.residual_k is not None:
            yield "residual_k", self.residual_k
        if self.residual_v is not None:
            yield "residual_v", self.residual_v
        for prefix, qt in (("k_quant", self.k_quant), ("v_quant", self.v_quant)):
            if qt is None:
                continue
            yield f"{prefix}.payload", qt.payload
            yield f"{prefix}.scale", qt.scale
            if qt.zero_point is not None:
                yield f"{prefix}.zero_point", qt.zero_point


def _merge_quantized(old: QuantizedTensor | None, new: QuantizedTensor) -> QuantizedTensor:
    """Append `new`'s time/groups to `old` by concatenating the group/token axis.

    Every quantizer call is independent along the concatenated axis (per-channel Key scales
    are per time group; per-token Value scales are per token), so concatenating already
    quantized chunks is exactly equal to quantizing the union in one call.
    """
    if old is None:
        return new
    if old.bits != new.bits or old.group_size != new.group_size:
        raise RuntimeError(
            f"incompatible quantized layouts: bits {old.bits}->{new.bits}, "
            f"group_size {old.group_size}->{new.group_size}"
        )
    if old.quant_axis != new.quant_axis:
        raise RuntimeError(
            f"incompatible quantized axes: {old.quant_axis!r} vs {new.quant_axis!r}"
        )
    b, h, t_new, d = new.orig_shape
    t_old = int(old.orig_shape[2])
    if int(old.orig_shape[0]) != b or int(old.orig_shape[1]) != h or int(old.orig_shape[3]) != d:
        raise RuntimeError(
            f"incompatible quantized shapes: old {old.orig_shape} vs new {new.orig_shape}"
        )
    old_zp, new_zp = old.zero_point, new.zero_point
    if (old_zp is None) != (new_zp is None):
        raise RuntimeError("incompatible quantized zero-point presence")
    zero_point = None if old_zp is None else torch.cat((old_zp, new_zp), dim=2)
    return QuantizedTensor(
        payload=torch.cat((old.payload, new.payload), dim=2),
        scale=torch.cat((old.scale, new.scale), dim=2),
        zero_point=zero_point,
        bits=new.bits,
        group_size=new.group_size,
        orig_shape=(b, h, t_old + t_new, d),
        orig_dtype=new.orig_dtype,
        quant_axis=new.quant_axis,
    )


def _gather_time(src: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Gather `index` `[B, Q]` from the time/group axis of `src` `[B, H, N, *tail]`.

    Returns `[B, H, Q, *tail]`. The expanded index is a stride-0 view, so no dense index tensor
    is allocated; only the requested entries are read from `src`.
    """
    b, h, _n = src.shape[:3]
    tail = tuple(src.shape[3:])
    if not tail:
        raise ValueError("_gather_time expects src with at least one trailing dimension")
    q = int(index.shape[1])
    idx = index.reshape(b, 1, q, *([1] * len(tail))).expand(b, h, q, *tail)
    return torch.gather(src, 2, idx)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA expand `[B, Hkv, ...]` by `n_rep` (query head h uses kv head h // n_rep)."""
    if n_rep == 1:
        return x
    b, h = int(x.shape[0]), int(x.shape[1])
    expanded = x[:, :, None].expand(b, h, n_rep, *x.shape[2:])
    return expanded.reshape(b, h * n_rep, *x.shape[2:])


def _dedupe_valid(sel_slots: torch.Tensor) -> torch.Tensor:
    """Valid-slot mask with later duplicates of the same physical slot removed.

    Attention over a physical slot set must match a dense boolean mask, which counts a repeated
    selection once. The gather itself intentionally keeps duplicates (it is a pure gather);
    the attention helper applies set semantics.
    """
    valid = sel_slots >= 0
    k = int(sel_slots.shape[-1])
    if k <= 1:
        return valid
    equal = sel_slots.unsqueeze(-1) == sel_slots.unsqueeze(-2)  # [..., j, i] == (slot_j == slot_i)
    lower = torch.ones((k, k), dtype=torch.bool, device=sel_slots.device).tril(diagonal=-1)
    duplicate = (equal & lower).any(dim=-1)
    return valid & ~duplicate


class HHSAKiviCache:
    """Standalone KIVI KV cache with E3 on-demand selected-slot dequantization.

    Parameters
    ----------
    config:
        `QuantizedKVConfig` with `key_quant_axis='per_channel'`, `value_quant_axis='per_token'`,
        the desired `key_bits` / `value_bits` (8 or 4), `group_size` (time groups for Keys and
        head-dim groups for INT4 Values), `quantize_recent_window` and `sink_tokens`.

    Notes
    -----
    * The cache owns the only copy of the history. `append` copies incoming slices, so later
      caller mutation cannot corrupt the cache.
    * There is no dense `[B, Hkv, Tk, D]` buffer: the sink is at most `sink_tokens`, the
      residual is at most `recent_window + group_size - 1` tokens, and everything else is
      quantized.
    * `dequantize_full` is the numerical reference path and materialises the dense tensor on
      purpose. `gather_dequantize_slots` is the E3 path and never calls it.
    """

    def __init__(self, config: QuantizedKVConfig) -> None:
        if not isinstance(config, QuantizedKVConfig):
            raise TypeError(
                f"config must be a QuantizedKVConfig, got {type(config).__name__}"
            )
        config.validate()
        if config.key_quant_axis != "per_channel":
            raise ValueError(
                "HHSAKiviCache requires key_quant_axis='per_channel' "
                f"(KIVI grouped Key quantization), got {config.key_quant_axis!r}"
            )
        if config.value_quant_axis != "per_token":
            raise ValueError(
                "HHSAKiviCache requires value_quant_axis='per_token' "
                f"(KIVI per-token Value quantization), got {config.value_quant_axis!r}"
            )
        self.config = config
        self.group_size = int(config.group_size)
        self.recent_window = int(config.quantize_recent_window)
        self.sink_capacity = int(config.sink_tokens)
        self.key_bits = int(config.effective_key_bits)
        self.value_bits = int(config.effective_value_bits)
        self._layers: dict[int, _LayerKiviState] = {}
        self._peak_live_bytes = 0

    # ------------------------------------------------------------------ introspection

    @property
    def layers(self) -> tuple[int, ...]:
        """Layer indices that currently hold state, ascending."""
        return tuple(sorted(self._layers))

    def clear(self) -> None:
        """Drop every layer. The peak counter is retained as a high-water mark."""
        self._layers.clear()

    def _state(self, layer_idx: int) -> _LayerKiviState:
        lid = int(layer_idx)
        state = self._layers.get(lid)
        if state is None:
            raise KeyError(
                f"layer {lid} has no KIVI state; append tokens for that layer first"
            )
        return state

    def tokens(self, layer_idx: int) -> int:
        return self._state(layer_idx).num_tokens

    def sink_tokens(self, layer_idx: int) -> int:
        """Number of full-precision sink tokens actually stored for `layer_idx`."""
        return self._state(layer_idx).num_sink

    def quantized_tokens(self, layer_idx: int) -> int:
        return self._state(layer_idx).num_quantized

    def residual_tokens(self, layer_idx: int) -> int:
        return self._state(layer_idx).num_residual

    def num_groups(self, layer_idx: int) -> int:
        state = self._state(layer_idx)
        return state.num_quantized // self.group_size

    def batch_size(self, layer_idx: int) -> int:
        return self._state(layer_idx).batch_size

    def live_tensors(self, layer_idx: int | None = None) -> dict[str, torch.Tensor]:
        """Every live tensor by name, for auditing memory claims.

        Names are prefixed with the layer (`layer{lid}.sink_k`, `layer{lid}.k_quant.payload`,
        ...). The returned tensors are references, not copies.
        """
        out: dict[str, torch.Tensor] = {}
        if layer_idx is not None:
            lid = int(layer_idx)
            state = self._state(lid)
            for name, tensor in state.tensors():
                out[f"layer{lid}.{name}"] = tensor
            return out
        for lid in sorted(self._layers):
            for name, tensor in self._layers[lid].tensors():
                out[f"layer{lid}.{name}"] = tensor
        return out

    # ------------------------------------------------------------------ mutation

    def _validate_append_shapes(
        self, new_k: torch.Tensor, new_v: torch.Tensor
    ) -> tuple[int, int, int, int, int]:
        if not torch.is_tensor(new_k) or not torch.is_tensor(new_v):
            raise TypeError("append expects torch.Tensor inputs for new_k and new_v")
        if new_k.ndim != 4 or new_v.ndim != 4:
            raise ValueError(
                "append expects 4D [B, Hkv, T, D] tensors, got "
                f"{tuple(new_k.shape)} and {tuple(new_v.shape)}"
            )
        b, h, t, dk = (int(x) for x in new_k.shape)
        bv, hv, tv, dv = (int(x) for x in new_v.shape)
        if (b, h, t) != (bv, hv, tv):
            raise ValueError(
                "new_k and new_v must agree on [B, Hkv, T], got "
                f"{tuple(new_k.shape[:3])} vs {tuple(new_v.shape[:3])}"
            )
        if t < 1:
            raise ValueError(f"append requires at least one new token, got T={t}")
        if new_k.dtype != new_v.dtype:
            raise ValueError(
                f"new_k and new_v must share a dtype, got {new_k.dtype} vs {new_v.dtype}"
            )
        if not new_k.is_floating_point():
            raise ValueError(f"KV tensors must be floating point, got {new_k.dtype}")
        if new_k.device != new_v.device:
            raise ValueError(
                "new_k and new_v must share a device, "
                f"got {new_k.device} vs {new_v.device}"
            )
        self._validate_head_dims(dk, dv)
        return b, h, t, dk, dv

    def _validate_head_dims(self, dk: int, dv: int) -> None:
        if self.value_bits == 4 and dv % self.group_size != 0:
            raise ValueError(
                "INT4 per-token Value quantization requires head_dim_v="
                f"{dv} to be divisible by group_size={self.group_size}"
            )
        if self.key_bits == 4 and self.group_size % 2 != 0:
            raise ValueError(
                f"INT4 per-channel Key quantization requires an even group_size, "
                f"got {self.group_size}"
            )

    @torch.no_grad()
    def append(self, layer_idx: int, new_k: torch.Tensor, new_v: torch.Tensor) -> None:
        """Append `T` new tokens and flush completed groups strictly older than the window.

        The sink grows until `config.sink_tokens`, then groups aligned at the sink start are
        quantized once their whole group is older than `quantize_recent_window`. Flushed BF16
        slices are released (copied tails only), so the residual stays below
        `recent_window + group_size` tokens.
        """
        b, h, t, dk, dv = self._validate_append_shapes(new_k, new_v)
        lid = int(layer_idx)
        state = self._layers.get(lid)
        if state is None:
            state = _LayerKiviState(
                batch_size=b,
                num_kv_heads=h,
                head_dim_k=dk,
                head_dim_v=dv,
                orig_dtype=new_k.dtype,
                orig_element_size=int(new_k.element_size()),
                device=new_k.device,
            )
            self._layers[lid] = state
        else:
            if (b, h, dk, dv) != (
                state.batch_size,
                state.num_kv_heads,
                state.head_dim_k,
                state.head_dim_v,
            ):
                raise ValueError(
                    "append shape changed for layer "
                    f"{lid}: expected [B={state.batch_size}, Hkv={state.num_kv_heads}, "
                    f"Dk={state.head_dim_k}, Dv={state.head_dim_v}], got "
                    f"[B={b}, Hkv={h}, Dk={dk}, Dv={dv}]"
                )
            if new_k.dtype != state.orig_dtype:
                raise ValueError(
                    f"append dtype changed for layer {lid}: "
                    f"{state.orig_dtype} -> {new_k.dtype}"
                )
            if new_k.device != state.device:
                raise ValueError(
                    f"append device changed for layer {lid}: {state.device} -> {new_k.device}"
                )

        # 1. Fill the full-precision sink first: tokens [0, sink_tokens) are never quantized.
        take = max(0, min(t, self.sink_capacity - state.num_sink))
        if take > 0:
            sink_piece_k = (
                new_k[:, :, :take, :].detach().clone(memory_format=torch.contiguous_format)
            )
            sink_piece_v = (
                new_v[:, :, :take, :].detach().clone(memory_format=torch.contiguous_format)
            )
            state.sink_k = (
                sink_piece_k
                if state.sink_k is None
                else torch.cat((state.sink_k, sink_piece_k), dim=2)
            )
            state.sink_v = (
                sink_piece_v
                if state.sink_v is None
                else torch.cat((state.sink_v, sink_piece_v), dim=2)
            )
            state.num_sink += take

        # 2. Everything past the sink goes to the unquantized residual tail.
        rest = t - take
        if rest > 0:
            piece_k = (
                new_k[:, :, take:, :].detach().clone(memory_format=torch.contiguous_format)
            )
            piece_v = (
                new_v[:, :, take:, :].detach().clone(memory_format=torch.contiguous_format)
            )
            state.residual_k = (
                piece_k
                if state.residual_k is None
                else torch.cat((state.residual_k, piece_k), dim=2)
            )
            state.residual_v = (
                piece_v
                if state.residual_v is None
                else torch.cat((state.residual_v, piece_v), dim=2)
            )

        state.num_tokens += t

        # 3. Flush completed groups strictly older than the recent window.
        n_flush = self._pending_flush_tokens(state)
        if n_flush > 0:
            self._flush(state, n_flush)

        residual = state.num_residual
        if residual < 0 or residual >= self.recent_window + self.group_size:
            raise RuntimeError(
                "KIVI residual invariant violated: "
                f"R={residual}, window={self.recent_window}, group_size={self.group_size}"
            )
        if state.num_tokens != state.num_sink + state.num_quantized + residual:
            raise RuntimeError(
                "KIVI token accounting mismatch: "
                f"T={state.num_tokens}, sink={state.num_sink}, "
                f"quantized={state.num_quantized}, residual={residual}"
            )
        self._peak_live_bytes = max(self._peak_live_bytes, self.live_bytes())

    def _pending_flush_tokens(self, state: _LayerKiviState) -> int:
        """Number of residual-prefix tokens that now form completed, past-window groups."""
        g = self.group_size
        eligible = state.num_tokens - self.recent_window - state.num_sink
        if eligible <= 0:
            return 0
        quantized_end = state.num_sink + (eligible // g) * g
        n_flush = quantized_end - state.num_sink - state.num_quantized
        if n_flush < 0:
            raise RuntimeError(
                "KIVI flush went backwards: "
                f"quantized_end={quantized_end}, sink={state.num_sink}, "
                f"quantized={state.num_quantized}"
            )
        if n_flush > state.num_residual:
            raise RuntimeError(
                f"KIVI flush of {n_flush} tokens exceeds residual {state.num_residual}"
            )
        return n_flush

    @torch.no_grad()
    def _flush(self, state: _LayerKiviState, n_flush: int) -> None:
        if n_flush % self.group_size != 0:
            raise RuntimeError(
                f"flush length {n_flush} is not a multiple of group_size={self.group_size}"
            )
        if state.residual_k is None or state.residual_v is None:
            raise RuntimeError("flush requested but the residual tail is empty")
        chunk_k = state.residual_k[:, :, :n_flush, :]
        chunk_v = state.residual_v[:, :, :n_flush, :]
        k_new = quantize_kv_per_channel(
            chunk_k,
            bits=self.key_bits,
            group_size=self.group_size,
            scale_dtype=self.config.torch_scale_dtype,
        )
        v_new = quantize_kv_tensor(
            chunk_v,
            bits=self.value_bits,
            group_size=self.group_size,
            scale_dtype=self.config.torch_scale_dtype,
        )
        state.k_quant = _merge_quantized(state.k_quant, k_new)
        state.v_quant = _merge_quantized(state.v_quant, v_new)
        state.num_quantized += n_flush

        # Drop the flushed slices: clone the tail so the old (larger) allocation can be freed.
        state.residual_k = self._drop_residual_prefix(state.residual_k, n_flush)
        state.residual_v = self._drop_residual_prefix(state.residual_v, n_flush)

    @staticmethod
    def _drop_residual_prefix(tensor: torch.Tensor | None, n: int) -> torch.Tensor | None:
        if tensor is None:
            return None
        if n <= 0:
            return tensor
        if n >= int(tensor.shape[2]):
            return None
        return tensor[:, :, n:, :].clone(memory_format=torch.contiguous_format)

    # ------------------------------------------------------------------ reconstruction

    @torch.no_grad()
    def dequantize_full(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the dense `(k, v)` reconstruction in token order (numerical reference).

        This materialises `[B, Hkv, T, D]` on purpose; `gather_dequantize_slots` is the sparse,
        memory-bounded path and never calls this method.
        """
        state = self._state(layer_idx)
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        if state.sink_k is not None and state.sink_v is not None:
            k_parts.append(state.sink_k)
            v_parts.append(state.sink_v)
        if state.k_quant is not None and state.v_quant is not None:
            k_parts.append(dequantize_kv_per_channel(state.k_quant))
            v_parts.append(dequantize_kv_tensor(state.v_quant))
        if state.residual_k is not None and state.residual_v is not None:
            k_parts.append(state.residual_k)
            v_parts.append(state.residual_v)
        if not k_parts:
            empty_k = torch.empty(
                (state.batch_size, state.num_kv_heads, 0, state.head_dim_k),
                dtype=state.orig_dtype,
                device=state.device,
            )
            empty_v = torch.empty(
                (state.batch_size, state.num_kv_heads, 0, state.head_dim_v),
                dtype=state.orig_dtype,
                device=state.device,
            )
            return empty_k, empty_v
        # `torch.cat` always allocates a fresh dense tensor, so callers cannot mutate the
        # cache's sink/residual storage through the reference reconstruction.
        k = torch.cat(k_parts, dim=2)
        v = torch.cat(v_parts, dim=2)
        if int(k.shape[2]) != state.num_tokens or int(v.shape[2]) != state.num_tokens:
            raise RuntimeError(
                f"reconstruction length mismatch: K={tuple(k.shape)}, V={tuple(v.shape)}, "
                f"tokens={state.num_tokens}"
            )
        return k, v

    @torch.no_grad()
    def gather_dequantize_slots(
        self, layer_idx: int, sel_slots: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """E3: dequantize only the selected physical slots.

        Parameters
        ----------
        sel_slots:
            `[B, Tq, Ksel]` integer tensor of physical token slots (`0 <= slot < T`). Negative
            entries are padding (conventionally `-1`); their outputs are zeros.

        Returns
        -------
        `(k_gathered, v_gathered)` with shapes `[B, Hkv, Tq, Ksel, Dk]` and
        `[B, Hkv, Tq, Ksel, Dv]` in the cache's original dtype. No dense
        `[B, Hkv, Tk, D]` tensor is materialised: each selected slot reads a single payload
        entry (plus its group/token scale and zero point) using
        `group_idx = (slot - sink) // group_size` and `offset = (slot - sink) % group_size`
        for Keys, and the per-token quantized location for Values.
        """
        state = self._state(layer_idx)
        if not torch.is_tensor(sel_slots):
            raise TypeError("sel_slots must be a torch.Tensor")
        if sel_slots.ndim != 3:
            raise ValueError(
                f"sel_slots must be [B, Tq, Ksel], got shape {tuple(sel_slots.shape)}"
            )
        if sel_slots.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"sel_slots must be int32 or int64, got {sel_slots.dtype}"
            )
        b, tq, ksel = (int(x) for x in sel_slots.shape)
        if b != state.batch_size:
            raise ValueError(
                f"sel_slots batch {b} != cache batch {state.batch_size}"
            )
        total = state.num_tokens
        sel = sel_slots.to(device=state.device, dtype=torch.long)
        if total > 0 and bool((sel >= total).any()):
            bad = int(sel[sel >= total].max())
            raise ValueError(f"sel_slots contains slot {bad} >= num_tokens {total}")

        h = state.num_kv_heads
        dk, dv = state.head_dim_k, state.head_dim_v
        out_k = torch.zeros(
            (b, h, tq, ksel, dk), dtype=state.orig_dtype, device=state.device
        )
        out_v = torch.zeros(
            (b, h, tq, ksel, dv), dtype=state.orig_dtype, device=state.device
        )
        if tq == 0 or ksel == 0 or total == 0:
            return out_k, out_v

        q = tq * ksel
        flat = sel.reshape(b, q)
        valid = flat >= 0
        slot = flat.clamp_min(0)
        sink = state.num_sink
        nq = state.num_quantized
        nr = state.num_residual

        # --- sink prefix ------------------------------------------------------------
        in_sink = valid & (slot < sink)
        if bool(in_sink.any()):
            if state.sink_k is None or state.sink_v is None:
                raise RuntimeError("sink slots selected but the sink prefix is empty")
            sink_idx = slot.clamp_max(sink - 1)
            vals_k = _gather_time(state.sink_k, sink_idx).reshape(b, h, tq, ksel, dk)
            vals_v = _gather_time(state.sink_v, sink_idx).reshape(b, h, tq, ksel, dv)
            mask = in_sink.reshape(b, 1, tq, ksel, 1)
            out_k = torch.where(mask, vals_k, out_k)
            out_v = torch.where(mask, vals_v, out_v)

        # --- quantized groups (Keys: per channel; Values: per token) -----------------
        in_quant = valid & (slot >= sink) & (slot < sink + nq)
        if bool(in_quant.any()):
            if state.k_quant is None or state.v_quant is None:
                raise RuntimeError("quantized slots selected but no quantized payload exists")
            rel = (slot - sink).clamp(0, nq - 1)
            mask = in_quant.reshape(b, 1, tq, ksel, 1)

            kq = state.k_quant
            g = int(kq.group_size)
            ng = nq // g
            if kq.scale.ndim != 5:
                raise RuntimeError(
                    f"per-channel Key scale must be 5D, got {tuple(kq.scale.shape)}"
                )
            if kq.zero_point is None:
                raise RuntimeError("per-channel Key quantization requires a zero point")
            group = rel // g
            offset = rel % g
            scale_g = kq.scale.squeeze(3)  # [B, H, Ng, Dk]
            zp_g = kq.zero_point.squeeze(3)
            scale_sel = _gather_time(scale_g, group)
            zp_sel = _gather_time(zp_g, group)

            if int(kq.bits) == 8:
                payload = kq.payload.reshape(b, h, ng * g, dk)
                code = _gather_time(payload, rel)
            elif int(kq.bits) == 4:
                half = g // 2
                payload = kq.payload.reshape(b, h, ng * half, dk)
                byte_index = group * half + (offset // 2)
                packed = _gather_time(payload, byte_index)
                lane = (offset % 2).reshape(b, 1, q, 1)
                low = packed & 0x0F
                high = (packed >> 4) & 0x0F
                code = torch.where(lane == 0, low, high)
            else:
                raise RuntimeError(f"unsupported Key bits={kq.bits}")

            k_vals = (
                code.to(torch.float32) * scale_sel.to(torch.float32)
                + zp_sel.to(torch.float32)
            )
            k_vals = k_vals.reshape(b, h, tq, ksel, dk).to(state.orig_dtype)
            out_k = torch.where(mask, k_vals, out_k)

            vq = state.v_quant
            if int(vq.bits) == 8:
                v_payload = _gather_time(vq.payload, rel)  # [B, H, Q, Dv]
                v_scale = _gather_time(vq.scale, rel)  # [B, H, Q, 1]
                v_vals = v_payload.to(torch.float32) * v_scale.to(torch.float32)
            elif int(vq.bits) == 4:
                if vq.zero_point is None:
                    raise RuntimeError("INT4 Value quantization requires a zero point")
                vg = int(vq.group_size)
                n_groups_d = dv // vg
                packed = _gather_time(vq.payload, rel).reshape(
                    b, h, q, n_groups_d, vg // 2
                )
                low = packed & 0x0F
                high = (packed >> 4) & 0x0F
                unpacked = torch.stack((low, high), dim=-1).reshape(
                    b, h, q, n_groups_d, vg
                )
                v_scale = _gather_time(vq.scale, rel)  # [B, H, Q, Dv/vg]
                v_zp = _gather_time(vq.zero_point, rel)
                v_vals = (
                    unpacked.to(torch.float32) * v_scale.unsqueeze(-1).to(torch.float32)
                    + v_zp.unsqueeze(-1).to(torch.float32)
                )
            else:
                raise RuntimeError(f"unsupported Value bits={vq.bits}")
            v_vals = v_vals.reshape(b, h, tq, ksel, dv).to(state.orig_dtype)
            out_v = torch.where(mask, v_vals, out_v)

        # --- unquantized residual tail ----------------------------------------------
        in_residual = valid & (slot >= sink + nq)
        if bool(in_residual.any()):
            if state.residual_k is None or state.residual_v is None:
                raise RuntimeError("residual slots selected but the residual tail is empty")
            residual_idx = (slot - (sink + nq)).clamp(0, nr - 1)
            vals_k = _gather_time(state.residual_k, residual_idx).reshape(
                b, h, tq, ksel, dk
            )
            vals_v = _gather_time(state.residual_v, residual_idx).reshape(
                b, h, tq, ksel, dv
            )
            mask = in_residual.reshape(b, 1, tq, ksel, 1)
            out_k = torch.where(mask, vals_k, out_k)
            out_v = torch.where(mask, vals_v, out_v)

        return out_k, out_v

    # ------------------------------------------------------------------ accounting

    def live_bytes(self) -> int:
        """Exact resident bytes: sum of `numel() * element_size()` over every live tensor."""
        return sum(
            int(tensor.numel() * tensor.element_size())
            for state in self._layers.values()
            for _name, tensor in state.tensors()
        )

    def uncompressed_equivalent_bytes(self) -> int:
        """BF16 (original dtype) size of the same token history, all layers included."""
        return sum(
            state.batch_size
            * state.num_kv_heads
            * state.num_tokens
            * (state.head_dim_k + state.head_dim_v)
            * state.orig_element_size
            for state in self._layers.values()
        )

    def compression_ratio(self) -> float:
        live = self.live_bytes()
        if live <= 0:
            return 0.0
        return float(self.uncompressed_equivalent_bytes()) / float(live)

    def _max_tokens(self) -> int:
        if not self._layers:
            return 0
        return max(state.num_tokens for state in self._layers.values())

    def kv_bytes_per_token(self) -> float | None:
        """Live bytes for every tracked layer divided by the per-sequence token count."""
        tokens = self._max_tokens()
        if tokens <= 0:
            return None
        return self.live_bytes() / tokens

    def summary(self) -> dict[str, Any]:
        layers = list(self._layers.values())
        quantized_payload = 0
        metadata = 0
        full_precision = 0
        for state in layers:
            for qt in (state.k_quant, state.v_quant):
                if qt is None:
                    continue
                quantized_payload += qt.payload_bytes
                metadata += qt.metadata_bytes
            for tensor in (
                state.sink_k,
                state.sink_v,
                state.residual_k,
                state.residual_v,
            ):
                if tensor is not None:
                    full_precision += int(tensor.numel() * tensor.element_size())
        payload = quantized_payload + full_precision
        live = payload + metadata
        baseline = self.uncompressed_equivalent_bytes()
        representative = (
            max(layers, key=lambda state: state.num_tokens) if layers else None
        )
        tokens = representative.num_tokens if representative is not None else 0
        quantized_tokens = representative.num_quantized if representative is not None else 0
        residual_tokens = representative.num_residual if representative is not None else 0
        sink_tokens = representative.num_sink if representative is not None else 0
        return {
            "kv_mode": f"kivi_e3_k{self.key_bits}v{self.value_bits}",
            "cache_kind": "hhsa_kivi_e3",
            "bits": self.config.bits,
            "key_bits": self.key_bits,
            "value_bits": self.value_bits,
            "key_quant_axis": "per_channel",
            "value_quant_axis": "per_token",
            "group_size": self.group_size,
            "scale_dtype": self.config.scale_dtype,
            "quantize_recent_window": self.recent_window,
            "sink_tokens": self.config.sink_tokens,
            "num_layers": len(layers),
            "tokens_cached": tokens,
            "sink_tokens_cached": sink_tokens,
            "quantized_tokens": quantized_tokens,
            "residual_tokens": residual_tokens,
            "num_quantized_groups": (
                quantized_tokens // self.group_size if tokens > 0 else 0
            ),
            "payload_bytes": payload,
            "quantized_payload_bytes": quantized_payload,
            "full_precision_bytes": full_precision,
            "residual_bytes": full_precision,
            "metadata_bytes": metadata,
            "total_bytes": live,
            "live_bytes": live,
            "uncompressed_kv_bytes": baseline,
            "baseline_bytes": baseline,
            "kv_bytes_per_token": (live / tokens) if tokens > 0 else None,
            "baseline_kv_bytes_per_token": (baseline / tokens) if tokens > 0 else None,
            "compression_ratio": (baseline / live) if live > 0 else None,
            "peak_live_bytes": self._peak_live_bytes,
            "hires_tokens": sink_tokens + residual_tokens,
            "full_length_bf16_retained": False,
        }


def sparse_attention_from_kivi_slots(
    query: torch.Tensor,
    kivi_cache: HHSAKiviCache,
    layer_idx: int,
    sel_slots: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Exact GQA sparse attention over E3 on-demand gathered KIVI slots.

    Parameters
    ----------
    query:
        `[B, Hq, Tq, Dk]` queries. `Hq` may differ from the cache's `Hkv` (GQA/MQA); query head
        `h` reads KV head `h // (Hq // Hkv)`, matching `hhsa.kernels.torch_reference.repeat_kv`.
    kivi_cache:
        Source `HHSAKiviCache`.
    layer_idx:
        Layer whose KIVI history is read.
    sel_slots:
        `[B, Tq, Ksel]` physical slots; negative entries are padding. Duplicate selections are
        collapsed so the result matches dense boolean-mask attention (set semantics).
    scaling:
        Softmax scale (typically `Dk ** -0.5`).

    Returns
    -------
    `[B, Hq, Tq, Dv]` attention output. No dense `[B, Hkv, Tk, *]` K/V tensor is dequantized:
    only the `Ksel` selected slots are reconstructed by `gather_dequantize_slots`.

    Math mirrors `dense_attention_reference`: scores are computed in the query/promoted dtype,
    softmax runs in float32, probabilities are cast back to the query dtype and multiplied by V.
    Queries with no valid slot produce zeros (no NaNs).
    """
    if not isinstance(kivi_cache, HHSAKiviCache):
        raise TypeError("kivi_cache must be an HHSAKiviCache")
    if not torch.is_tensor(query):
        raise TypeError("query must be a torch.Tensor")
    if query.ndim != 4:
        raise ValueError(f"query must be [B, Hq, Tq, Dk], got {tuple(query.shape)}")
    if not query.is_floating_point():
        raise ValueError(f"query must be floating point, got {query.dtype}")
    if not torch.is_tensor(sel_slots):
        raise TypeError("sel_slots must be a torch.Tensor")
    if sel_slots.ndim != 3:
        raise ValueError(
            f"sel_slots must be [B, Tq, Ksel], got shape {tuple(sel_slots.shape)}"
        )
    b, hq, tq, dk = (int(x) for x in query.shape)
    if int(sel_slots.shape[0]) != b or int(sel_slots.shape[1]) != tq:
        raise ValueError(
            f"sel_slots shape {tuple(sel_slots.shape)} is incompatible with query "
            f"{tuple(query.shape)}"
        )
    if int(sel_slots.shape[2]) < 0:
        raise ValueError("sel_slots Ksel must be non-negative")
    if b != kivi_cache.batch_size(layer_idx):
        raise ValueError(
            f"query batch {b} != cache batch {kivi_cache.batch_size(layer_idx)}"
        )
    scale = float(scaling.item()) if torch.is_tensor(scaling) else float(scaling)
    if not math.isfinite(scale):
        raise ValueError(f"scaling must be finite, got {scale}")

    k_gathered, v_gathered = kivi_cache.gather_dequantize_slots(layer_idx, sel_slots)
    if query.device != k_gathered.device:
        raise ValueError(
            f"query device {query.device} != cache device {k_gathered.device}"
        )
    hkv = int(k_gathered.shape[1])
    if hq % hkv != 0:
        raise ValueError(
            f"query heads {hq} must be a multiple of KV heads {hkv} (GQA)"
        )
    if int(k_gathered.shape[-1]) != dk:
        raise ValueError(
            f"query head_dim {dk} != cache Key head_dim {int(k_gathered.shape[-1])}"
        )

    n_rep = hq // hkv
    k_rep = _repeat_kv(k_gathered, n_rep)  # [B, Hq, Tq, Ksel, Dk]
    v_rep = _repeat_kv(v_gathered, n_rep)
    if k_rep.dtype != query.dtype:
        # Match the activation dtype like a fused attention kernel would. BF16 -> FP32 is exact.
        k_rep = k_rep.to(query.dtype)
        v_rep = v_rep.to(query.dtype)

    # Ksel lives per query row, so the query axis is part of the batch for this product.
    scores = torch.einsum("bhqd,bhqkd->bhqk", query, k_rep) * scale
    effective = _dedupe_valid(sel_slots)  # [B, Tq, Ksel]
    scores_fp32 = scores.float().masked_fill(~effective[:, None, :, :], float("-inf"))
    has_valid = effective.any(dim=-1, keepdim=True)  # [B, Tq, 1]
    probs = torch.softmax(scores_fp32, dim=-1)
    probs = torch.where(
        has_valid[:, None, :, :], probs, torch.zeros_like(probs)
    )
    probs = probs.to(query.dtype)
    return torch.einsum("bhqk,bhqkd->bhqd", probs, v_rep)
