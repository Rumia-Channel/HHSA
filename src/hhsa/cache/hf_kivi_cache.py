"""Phase 6 Step 3a/3b: KIVI quantized history with Candidate E3 on-demand dequantization.

This module addresses several items of `docs/hhsa_optimization_roadmap.md` at once:

* **Contradiction C-2 (real KV replacement without a duplicate BF16 cache)**
  The existing Phase 6c path (`QuantizedKVCache`) receives the full BF16 K/V tensor from the
  caller and stores a quantized copy next to the caller's `DynamicCache`, so generation keeps
  the BF16 KV *and* the quantized payload. `HHSAKiviCache` is the standalone replacement: it
  owns the only copy of the history and never keeps a full-length BF16 K or V tensor.
* **Candidate E3 (on-demand selected-slot dequantization)**
  `gather_dequantize_slots` reconstructs only the `Ksel` physical slots selected by an
  Indexer, without materialising the dense `[B, Hkv, Tk, D]` dequantized tensor. The dense
  reconstruction remains available as the numerical reference in `dequantize_full`.
* **HF Cache replacement (Phase 6 Step 3b)**
  `HFKiviDynamicCache` is a `transformers.cache_utils.Cache` subclass that owns an
  `HHSAKiviCache` and can replace `DynamicCache` in a real `Qwen3ForCausalLM` generation
  loop. Its `update` appends the incoming `[B, Hkv, Tq, D]` slice and returns exactly that
  slice, so no dense `[B, Hkv, Tk, D]` BF16 history is ever kept next to the KIVI payload.
  `Phase5ReuseBackend` then reads a Decode step's selected slots through
  `sparse_attention_from_kivi_slots` (E3) instead of the full BF16 key/value tensors.
* **Fused E3 + A1 Decode (optional)**
  For one batch element, one query token and certified-unique slots, `Tq == 1` dispatch goes
  to the single fused kernel in `hhsa.kernels.triton_kivi_sparse` when Triton and a GPU are
  present. That kernel reads the resident sink / quantized / residual tensors directly with
  native GQA, so it needs neither the `[B, Hkv, Tq, Ksel, D]` gather nor `repeat_kv`. Every
  other case keeps the PyTorch path, and neither path calls `dequantize_full`.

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
from transformers.cache_utils import Cache

from hhsa.cache.quantized_kv_cache import (
    QuantizedKVConfig,
    QuantizedTensor,
    dequantize_kv_per_channel,
    dequantize_kv_tensor,
    quantize_kv_per_channel,
    quantize_kv_tensor,
)

try:  # The fused Decode kernel is optional: it needs Triton plus a GPU at call time.
    from hhsa.kernels.triton_kivi_sparse import (
        triton_kivi_sparse_attention,
        triton_kivi_sparse_available,
    )
except ImportError:  # pragma: no cover - Triton is optional on non-GPU platforms
    triton_kivi_sparse_attention = None  # type: ignore[assignment]
    triton_kivi_sparse_available = None  # type: ignore[assignment]

__all__ = [
    "HFKiviDynamicCache",
    "HHSAKiviCache",
    "KIVI_CACHE_MODES",
    "KiviLayerDecodeView",
    "KiviLayerGeometry",
    "make_kivi_cache_for_mode",
    "sparse_attention_from_kivi_slots",
]

#: Supported `--kv-cache-mode` names mapped to `(key_bits, value_bits)`.
KIVI_CACHE_MODES: dict[str, tuple[int, int]] = {
    "kivi_k8v8": (8, 8),
    "kivi_k8v4": (8, 4),
    "kivi_k4v4": (4, 4),
}

#: Activation/cache dtypes the fused E3 + A1 Decode kernel reproduces exactly.
_TRITON_KIVI_DTYPES = (torch.float32, torch.bfloat16)
#: Largest head dimension the fused Decode kernel tiles over (CDNA3 register budget).
_TRITON_KIVI_MAX_HEAD_DIM = 256


@dataclass(frozen=True)
class KiviLayerGeometry:
    """Physical shape and stored dtype of one layer's KIVI history.

    Returned by `HHSAKiviCache.layer_geometry` so kernels and reporting code can read a
    layer's `(B, Hkv, Dk, Dv)` layout and stored dtype without touching the private
    `_LayerKiviState` or materialising a dense reconstruction.
    """

    batch_size: int
    num_kv_heads: int
    head_dim_k: int
    head_dim_v: int
    orig_dtype: torch.dtype


@dataclass(frozen=True)
class KiviLayerDecodeView:
    """Direct references to one layer's Decode-path tensors plus scalar lengths.

    Returned by `HHSAKiviCache.layer_decode_view`. Unlike `live_tensors`, it builds no
    `{f"layer{lid}.{name}": tensor}` dict and formats no key strings: every tensor field is
    the layer's own storage (a reference, never a copy) and every length is a Python `int`
    already held by the cache. A per-token Decode planner can therefore read a layer without
    an extra allocation and without any device synchronization.

    The length fields mirror `HHSAKiviCache.tokens` / `sink_tokens` / `quantized_tokens` /
    `residual_tokens`; `num_*` are aliases for kernel-side naming. `k_quant_*` / `v_quant_*`
    are aliases that mirror the `k_quant.payload` / `v_quant.payload` layout names.
    """

    layer_idx: int
    batch_size: int
    num_kv_heads: int
    head_dim_k: int
    head_dim_v: int
    orig_dtype: torch.dtype
    tokens: int
    sink_tokens: int
    quantized_tokens: int
    residual_tokens: int
    sink_k: torch.Tensor | None = None
    sink_v: torch.Tensor | None = None
    residual_k: torch.Tensor | None = None
    residual_v: torch.Tensor | None = None
    k_payload: torch.Tensor | None = None
    k_scale: torch.Tensor | None = None
    k_zero_point: torch.Tensor | None = None
    v_payload: torch.Tensor | None = None
    v_scale: torch.Tensor | None = None
    v_zero_point: torch.Tensor | None = None

    @property
    def num_tokens(self) -> int:
        """Alias of `tokens`."""
        return int(self.tokens)

    @property
    def num_sink(self) -> int:
        """Alias of `sink_tokens`."""
        return int(self.sink_tokens)

    @property
    def num_quantized(self) -> int:
        """Alias of `quantized_tokens`."""
        return int(self.quantized_tokens)

    @property
    def num_residual(self) -> int:
        """Alias of `residual_tokens`."""
        return int(self.residual_tokens)

    @property
    def k_quant_payload(self) -> torch.Tensor | None:
        return self.k_payload

    @property
    def k_quant_scale(self) -> torch.Tensor | None:
        return self.k_scale

    @property
    def k_quant_zero_point(self) -> torch.Tensor | None:
        return self.k_zero_point

    @property
    def v_quant_payload(self) -> torch.Tensor | None:
        return self.v_payload

    @property
    def v_quant_scale(self) -> torch.Tensor | None:
        return self.v_scale

    @property
    def v_quant_zero_point(self) -> torch.Tensor | None:
        return self.v_zero_point

    @property
    def geometry(self) -> KiviLayerGeometry:
        """`layer_geometry` equivalent built from the view (no cache lookup)."""
        return KiviLayerGeometry(
            batch_size=int(self.batch_size),
            num_kv_heads=int(self.num_kv_heads),
            head_dim_k=int(self.head_dim_k),
            head_dim_v=int(self.head_dim_v),
            orig_dtype=self.orig_dtype,
        )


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
    use_fast_decode_plan:
        Opt-in Phase 8A flag (default `False`). When `True`, `sparse_attention_from_kivi_slots`
        builds its single-token fused-Decode launch plan from `layer_decode_view` with
        `fast_plan=True` instead of the validated dict-based path, and only for callers that
        already pass `strict_validation=False`. `False` keeps the Phase 0-7 behavior exactly.
        A config object that exposes its own boolean `use_fast_decode_plan` field also
        enables it (the two are OR-ed), so a future `HHSAKiviConfig` can carry the flag.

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

    def __init__(
        self,
        config: QuantizedKVConfig,
        *,
        use_fast_decode_plan: bool = False,
    ) -> None:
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
        if not isinstance(use_fast_decode_plan, bool):
            raise TypeError(
                "use_fast_decode_plan must be a bool, got "
                f"{type(use_fast_decode_plan).__name__}"
            )
        config_fast_plan = getattr(config, "use_fast_decode_plan", False)
        if not isinstance(config_fast_plan, bool):
            raise TypeError(
                "config.use_fast_decode_plan must be a bool, got "
                f"{type(config_fast_plan).__name__}"
            )
        self.config = config
        self.group_size = int(config.group_size)
        self.recent_window = int(config.quantize_recent_window)
        self.sink_capacity = int(config.sink_tokens)
        self.key_bits = int(config.effective_key_bits)
        self.value_bits = int(config.effective_value_bits)
        #: Opt-in zero-dict fused-Decode plan (Phase 8A). `False` keeps the validated path.
        self.use_fast_decode_plan: bool = bool(use_fast_decode_plan or config_fast_plan)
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

    def layer_geometry(self, layer_idx: int) -> KiviLayerGeometry:
        """Physical `(B, Hkv, Dk, Dv)` and stored dtype of `layer_idx`'s history.

        Kernel and reporting callers need the layer's shape and stored dtype without a dense
        reconstruction; this is a pure metadata read (no tensor is materialised).
        """
        state = self._state(layer_idx)
        return KiviLayerGeometry(
            batch_size=int(state.batch_size),
            num_kv_heads=int(state.num_kv_heads),
            head_dim_k=int(state.head_dim_k),
            head_dim_v=int(state.head_dim_v),
            orig_dtype=state.orig_dtype,
        )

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

    def layer_decode_view(self, layer_idx: int) -> KiviLayerDecodeView:
        """Zero-dict, zero-sync view of `layer_idx`'s live Decode-path tensors.

        Unlike `live_tensors(layer_idx)`, this allocates no `{"layer0.sink_k": ...}` dict and
        formats no key strings: it returns one frozen `KiviLayerDecodeView` holding direct
        tensor references (never copies) and the layer's Python-int lengths. It does not
        touch device memory, so it never forces a GPU synchronization.

        This is the accessor the opt-in fast Decode plan uses
        (`triton_kivi_sparse.triton_kivi_sparse_attention(..., fast_plan=True)`); the default
        validated path keeps using `live_tensors`.
        """
        state = self._state(layer_idx)
        lid = int(layer_idx)
        kq = state.k_quant
        vq = state.v_quant
        return KiviLayerDecodeView(
            layer_idx=lid,
            batch_size=int(state.batch_size),
            num_kv_heads=int(state.num_kv_heads),
            head_dim_k=int(state.head_dim_k),
            head_dim_v=int(state.head_dim_v),
            orig_dtype=state.orig_dtype,
            tokens=int(state.num_tokens),
            sink_tokens=int(state.num_sink),
            quantized_tokens=int(state.num_quantized),
            residual_tokens=int(state.num_residual),
            sink_k=state.sink_k,
            sink_v=state.sink_v,
            residual_k=state.residual_k,
            residual_v=state.residual_v,
            k_payload=None if kq is None else kq.payload,
            k_scale=None if kq is None else kq.scale,
            k_zero_point=None if kq is None else kq.zero_point,
            v_payload=None if vq is None else vq.payload,
            v_scale=None if vq is None else vq.scale,
            v_zero_point=None if vq is None else vq.zero_point,
        )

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
        self,
        layer_idx: int,
        sel_slots: torch.Tensor,
        *,
        strict_validation: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """E3: dequantize only the selected physical slots.

        Parameters
        ----------
        sel_slots:
            `[B, Tq, Ksel]` integer tensor of physical token slots (`0 <= slot < T`). Negative
            entries are padding (conventionally `-1`); their outputs are zeros.
        strict_validation:
            When `True` (default), verify `sel_slots < num_tokens` on the device. Pass `False`
            only from fast runtime callers that already guarantee valid physical slots, to
            avoid a GPU->CPU synchronization per layer.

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
        if strict_validation:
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
        if strict_validation and b != state.batch_size:
            raise ValueError(
                f"sel_slots batch {b} != cache batch {state.batch_size}"
            )
        total = state.num_tokens
        sel = (
            sel_slots
            if (sel_slots.device == state.device and sel_slots.dtype == torch.long)
            else sel_slots.to(device=state.device, dtype=torch.long)
        )
        if strict_validation and total > 0 and bool((sel >= total).any()):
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

        # --- sink prefix (pure-Python presence check; zero GPU->CPU sync) -----------
        if sink > 0:
            if state.sink_k is None or state.sink_v is None:
                raise RuntimeError("sink slots expected but the sink prefix is empty")
            in_sink = valid & (slot < sink)
            sink_idx = slot.clamp_max(sink - 1)
            vals_k = _gather_time(state.sink_k, sink_idx).reshape(b, h, tq, ksel, dk)
            vals_v = _gather_time(state.sink_v, sink_idx).reshape(b, h, tq, ksel, dv)
            mask = in_sink.reshape(b, 1, tq, ksel, 1)
            out_k = torch.where(mask, vals_k, out_k)
            out_v = torch.where(mask, vals_v, out_v)

        # --- quantized groups (Keys: per channel; Values: per token) -----------------
        if nq > 0:
            if state.k_quant is None or state.v_quant is None:
                raise RuntimeError("quantized slots expected but no quantized payload exists")
            in_quant = valid & (slot >= sink) & (slot < sink + nq)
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
        if nr > 0:
            if state.residual_k is None or state.residual_v is None:
                raise RuntimeError("residual slots expected but the residual tail is empty")
            in_residual = valid & (slot >= sink + nq)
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


class HFKiviDynamicCache(Cache):
    """Hugging Face `Cache` replacement backed by `HHSAKiviCache` (Phase 6 Step 3b).

    The class implements the subset of the `transformers.cache_utils.Cache` contract that a
    Qwen3 decoder uses during Prefill and single-token Decode:

    * `update` appends the *incoming* `[B, Hkv, Tq, D]` Key/Value slice to the KIVI store and
      returns that same slice. Unlike `DynamicCache`, it never returns (or keeps) the dense
      `[B, Hkv, Tk, D]` history, so generation has zero BF16 history duplication.
    * `get_seq_length` exposes the logical cached length for mask sizing.
    * `get_mask_sizes` handles both the `int` query length used by transformers 5.x and the
      `cache_position` `torch.Tensor` used by 4.5x, without forcing a GPU synchronization
      beyond the Python integer the model itself needs.
    * `is_initialized`, `batch_size`, `reset`, `__len__` and the accounting helpers delegate
      to the KIVI store.

    Notes
    -----
    * `layers` stays empty: the KIVI store is the single source of truth and `Cache.layers`
      placeholders would be a second (dense) representation the class exists to avoid.
    * `is_sliding`, `is_linear` and `is_dummy` follow the transformers 5.x convention of
      returning one flag per cached layer (an all-`False` list), which is what
      `find_first_full_attention_index` iterates over; there are no sliding/linear/dummy
      layers in this cache. `is_compileable` is `False` because the KIVI store reshapes and
      flushes on every append.
    * `has_previous_state` is exposed as a property (`get_seq_length(0) > 0`), matching the
      transformers 4.5x contract. Qwen3 generation never calls the 5.x linear-attention
      helper of the same name, so the property is safe here.
    """

    def __init__(
        self,
        config: QuantizedKVConfig,
        *,
        use_fast_decode_plan: bool = False,
    ) -> None:
        # `Cache.__init__` requires a layer list or a replication class; this cache owns its
        # storage directly instead, so the base attributes are initialized explicitly.
        self.config = config
        self.kivi = HHSAKiviCache(
            config, use_fast_decode_plan=use_fast_decode_plan
        )
        self.layers: list[Any] = []
        self.layer_class_to_replicate = None
        self.offloading = False

    # ------------------------------------------------------------------ HF Cache contract

    @torch.no_grad()
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append the incoming slice and return it unchanged (no dense history buffer).

        `cache_kwargs` is the transformers 4.5x keyword form; transformers 5.x passes its
        decoder kwargs directly (`kwargs=...`), captured by `**kwargs`. Neither is used for
        the KIVI append, which only needs the Key/Value values and the layer index.
        """
        if key_states is None or value_states is None:
            raise ValueError("HFKiviDynamicCache.update requires Key and Value states")
        self.kivi.append(int(layer_idx), key_states, value_states)
        return key_states, value_states

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Logical cached length for `layer_idx`; 0 before that layer has seen a token."""
        try:
            return int(self.kivi.tokens(int(layer_idx)))
        except KeyError:
            return 0

    def get_mask_sizes(
        self, query_length: int | torch.Tensor, layer_idx: int
    ) -> tuple[int, int]:
        """Return `(kv_length, kv_offset)` for mask construction.

        transformers 4.5x passes `cache_position` (a tensor) here while 5.x passes the query
        length as an `int`; both are normalized without reading tensor values one by one.
        """
        if torch.is_tensor(query_length):
            if query_length.ndim == 0:
                q_len = int(query_length.item())
            else:
                q_len = int(query_length.shape[0])
        else:
            q_len = int(query_length)
        if q_len < 0:
            raise ValueError(f"query_length must be >= 0, got {q_len}")
        return self.get_seq_length(int(layer_idx)) + q_len, 0

    def get_max_length(self, layer_idx: int | None = None) -> None:
        """No fixed maximum: the KIVI store grows with the sequence."""
        return None

    def reset(self) -> None:
        """Drop every layer so the instance can be reused for a new sequence."""
        self.kivi.clear()

    def __len__(self) -> int:
        """Number of layers that currently hold KIVI state."""
        return len(self.kivi.layers)

    # ------------------------------------------------------------------ flags / shape

    @property
    def is_initialized(self) -> bool:
        return len(self.kivi.layers) > 0

    @property
    def is_sliding(self) -> list[bool]:
        return [False] * len(self.kivi.layers)

    @property
    def is_linear(self) -> list[bool]:
        return [False] * len(self.kivi.layers)

    @property
    def is_dummy(self) -> list[bool]:
        return [False] * len(self.kivi.layers)

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def has_previous_state(self) -> bool:  # type: ignore[override]
        """Whether any token has been appended (0 before the first layer update)."""
        return self.get_seq_length(0) > 0

    @property
    def batch_size(self) -> int:
        layers = self.kivi.layers
        if not layers:
            return 0
        return int(self.kivi.batch_size(layers[0]))

    @property
    def mode_name(self) -> str:
        """`kivi_k{key_bits}v{value_bits}`, matching `KIVI_CACHE_MODES`."""
        return f"kivi_k{self.kivi.key_bits}v{self.kivi.value_bits}"

    # ------------------------------------------------------------------ accounting

    def live_bytes(self) -> int:
        """Exact resident bytes of the KIVI payload, scales, zero points and residual."""
        return self.kivi.live_bytes()

    def uncompressed_equivalent_bytes(self) -> int:
        """BF16 (original dtype) size of the same token history, all layers included."""
        return self.kivi.uncompressed_equivalent_bytes()

    def summary(self) -> dict[str, Any]:
        """KIVI accounting summary (payload, metadata, ratio, no full-length BF16)."""
        return self.kivi.summary()


def make_kivi_cache_for_mode(
    mode: str,
    *,
    group_size: int = 64,
    recent_window: int = 128,
    sink_tokens: int = 4,
    use_fast_decode_plan: bool = False,
) -> HFKiviDynamicCache:
    """Build an `HFKiviDynamicCache` for a `--kv-cache-mode` name.

    `mode` must be one of `KIVI_CACHE_MODES` (`kivi_k8v8`, `kivi_k8v4`, `kivi_k4v4`).
    `group_size` is the KIVI time-group size for Keys and the head-dim group size for INT4
    Values, `recent_window` keeps the newest tokens in the original dtype, and `sink_tokens`
    keeps the first tokens exact. `use_fast_decode_plan` opts into the Phase 8A zero-dict
    fused-Decode plan (default `False`, i.e. the unchanged validated plan).
    """
    if mode not in KIVI_CACHE_MODES:
        raise ValueError(
            f"Unknown kv cache mode {mode!r}; expected one of {tuple(KIVI_CACHE_MODES)}"
        )
    key_bits, value_bits = KIVI_CACHE_MODES[mode]
    config = QuantizedKVConfig(
        bits=8,
        group_size=int(group_size),
        key_bits=int(key_bits),
        value_bits=int(value_bits),
        key_quant_axis="per_channel",
        value_quant_axis="per_token",
        quantize_recent_window=int(recent_window),
        sink_tokens=int(sink_tokens),
    )
    return HFKiviDynamicCache(config, use_fast_decode_plan=use_fast_decode_plan)


def _triton_kivi_decode(
    query: torch.Tensor,
    kivi_cache: HHSAKiviCache,
    layer_idx: int,
    sel_slots: torch.Tensor,
    scale: float,
    *,
    unique_slots: bool,
    strict_validation: bool,
) -> torch.Tensor | None:
    """Try the fused E3 + A1 Decode kernel; `None` means "keep the reference path".

    The fused kernel is used only for the exact contract it implements: one batch element,
    one query token, certified-unique slots, FP32/BF16 activations *and* cache, GQA-compatible
    head counts, matching Key head dims and `Dk, Dv <= 256`. Every other case (including an
    FP16 cache, a cached batch other than 1, duplicates and training mode) falls back to the
    unchanged PyTorch native-GQA path, so the fused path can never raise where the reference
    would have succeeded. Slots on another device or in another integer representation also
    fall back: the reference accepts them by copying/converting them itself.

    `fast_plan` is `cache.use_fast_decode_plan and not strict_validation`, i.e. the opt-in
    zero-dict launch plan is used only for callers that already certified the cache layout and
    the slot range. `strict_validation=True` always uses the validated planner.
    """
    if not torch.is_tensor(sel_slots):
        return None
    if (
        sel_slots.ndim != 3
        or int(sel_slots.shape[0]) != 1
        or int(sel_slots.shape[1]) != 1
        or sel_slots.dtype not in (torch.int32, torch.int64)
        or sel_slots.device != query.device
    ):
        return None
    if not unique_slots or torch.is_grad_enabled():
        return None
    if query.dtype not in _TRITON_KIVI_DTYPES or not query.is_cuda:
        return None
    if triton_kivi_sparse_available is None or not triton_kivi_sparse_available():
        return None
    if int(query.shape[0]) != 1 or int(query.shape[2]) != 1:
        return None
    hq = int(query.shape[1])
    dk = int(query.shape[3])
    ksel = int(sel_slots.shape[2])
    if ksel <= 0 or not 1 <= dk <= _TRITON_KIVI_MAX_HEAD_DIM:
        return None
    geometry = kivi_cache.layer_geometry(layer_idx)
    if (
        int(geometry.batch_size) != 1
        or geometry.orig_dtype not in _TRITON_KIVI_DTYPES
        or int(geometry.head_dim_k) != dk
        or not 1 <= int(geometry.head_dim_v) <= _TRITON_KIVI_MAX_HEAD_DIM
    ):
        return None
    if hq % int(geometry.num_kv_heads) != 0:
        return None
    total = int(kivi_cache.tokens(layer_idx))
    if total <= 0:
        return None
    if strict_validation and bool((sel_slots >= total).any()):
        # Strict callers own the reference helper's validation semantics even when the fused
        # kernel runs. This is the same device probe `gather_dequantize_slots` performs on
        # the fallback path; the zero-sync fast Decode path passes strict_validation=False.
        bad = int(sel_slots[sel_slots >= total].max())
        raise ValueError(f"sel_slots contains slot {bad} >= num_tokens {total}")
    kernel = triton_kivi_sparse_attention
    if kernel is None:  # pragma: no cover - excluded by the availability check above
        return None
    # Phase 8A: the zero-dict plan is opt-in on the cache and only for the zero-sync caller
    # (`strict_validation=False`), so the default path keeps the validated plan byte-for-byte.
    fast_plan = bool(kivi_cache.use_fast_decode_plan and not strict_validation)
    return kernel(
        query,
        kivi_cache,
        layer_idx,
        sel_slots,
        float(scale),
        unique_slots=True,
        fast_plan=fast_plan,
    )


def sparse_attention_from_kivi_slots(
    query: torch.Tensor,
    kivi_cache: HHSAKiviCache,
    layer_idx: int,
    sel_slots: torch.Tensor,
    scaling: float,
    *,
    unique_slots: bool = False,
    strict_validation: bool = True,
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
        collapsed so the result matches dense boolean-mask attention (set semantics), unless
        `unique_slots=True` certifies that non-negative slots are already unique.
    scaling:
        Softmax scale (typically `Dk ** -0.5`).
    unique_slots:
        Skip the `O(Ksel^2)` pairwise deduplication pass when the caller guarantees non-negative
        slots are unique (e.g. `expand_unique_block_slots_decode`).
    strict_validation:
        Forwarded to `gather_dequantize_slots` and input checks. `False` avoids host syncs on
        the verified fast Decode path.

    Returns
    -------
    `[B, Hq, Tq, Dv]` attention output. No dense `[B, Hkv, Tk, *]` K/V tensor is dequantized:
    only the `Ksel` selected slots are reconstructed by `gather_dequantize_slots`.

    Math mirrors `dense_attention_reference`: scores are computed in the query/promoted dtype,
    softmax runs in float32, probabilities are cast back to the query dtype and multiplied by V.
    Queries with no valid slot produce zeros (no NaNs).

    Notes
    -----
    A single-token Decode (`Tq == 1`, `B == 1`) with `unique_slots=True`, FP32/BF16
    activations and cache, `Hq % Hkv == 0` and `Dk, Dv <= 256` dispatches to the fused
    `hhsa.kernels.triton_kivi_sparse` kernel when Triton and a GPU are available. That kernel
    reads the resident KIVI tensors directly (one launch, no `[B, Hkv, Tq, Ksel, D]` gather);
    every other call keeps the PyTorch path below unchanged. Neither path ever calls
    `dequantize_full`.
    """
    if strict_validation:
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
    if strict_validation:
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
    if strict_validation and not math.isfinite(scale):
        raise ValueError(f"scaling must be finite, got {scale}")

    if tq == 1 and b == 1:
        # Candidate E3 + A1: one fused kernel reads the layer's resident KIVI tensors directly
        # (native GQA, no `[B, Hkv, Tq, Ksel, D]` gather). The helper returns None for any
        # input outside that exact contract, so the PyTorch path below stays the fallback.
        fused = _triton_kivi_decode(
            query,
            kivi_cache,
            layer_idx,
            sel_slots,
            scale,
            unique_slots=unique_slots,
            strict_validation=strict_validation,
        )
        if fused is not None:
            return fused

    k_gathered, v_gathered = kivi_cache.gather_dequantize_slots(
        layer_idx, sel_slots, strict_validation=strict_validation
    )
    if strict_validation and query.device != k_gathered.device:
        raise ValueError(
            f"query device {query.device} != cache device {k_gathered.device}"
        )
    hkv = int(k_gathered.shape[1])
    if strict_validation:
        if hq % hkv != 0:
            raise ValueError(
                f"query heads {hq} must be a multiple of KV heads {hkv} (GQA)"
            )
        if int(k_gathered.shape[-1]) != dk:
            raise ValueError(
                f"query head_dim {dk} != cache Key head_dim {int(k_gathered.shape[-1])}"
            )

    n_rep = hq // hkv
    ksel = int(sel_slots.shape[2])
    dv = int(v_gathered.shape[-1])
    sel_slots_dev = (
        sel_slots if sel_slots.device == query.device else sel_slots.to(query.device)
    )
    effective = (
        (sel_slots_dev >= 0) if unique_slots else _dedupe_valid(sel_slots_dev)
    )  # [B, Tq, Ksel]

    if tq == 1:
        # Native GQA single-token Decode: zero `repeat_kv` allocation, direct batched matmul
        # `[B, Hkv, n_rep, Dk] @ [B, Hkv, Dk, Ksel]` -> `[B, Hkv, n_rep, Ksel]`.
        k_g = k_gathered[:, :, 0, :, :]
        v_g = v_gathered[:, :, 0, :, :]
        if k_g.dtype != query.dtype:
            k_g = k_g.to(query.dtype)
            v_g = v_g.to(query.dtype)
        q_g = query[:, :, 0, :].reshape(b, hkv, n_rep, dk)
        scores = (torch.matmul(q_g, k_g.transpose(-1, -2)) * scale).reshape(b, hq, 1, ksel)
        scores_fp32 = scores.float().masked_fill(~effective[:, None, :, :], float("-inf"))
        has_valid = effective.any(dim=-1, keepdim=True)
        probs = torch.softmax(scores_fp32, dim=-1)
        probs = torch.where(has_valid[:, None, :, :], probs, torch.zeros_like(probs))
        probs_g = probs.to(query.dtype).reshape(b, hkv, n_rep, ksel)
        return torch.matmul(probs_g, v_g).reshape(b, hq, 1, dv)

    k_rep = _repeat_kv(k_gathered, n_rep)  # [B, Hq, Tq, Ksel, Dk]
    v_rep = _repeat_kv(v_gathered, n_rep)
    if k_rep.dtype != query.dtype:
        # Match the activation dtype like a fused attention kernel would. BF16 -> FP32 is exact.
        k_rep = k_rep.to(query.dtype)
        v_rep = v_rep.to(query.dtype)

    # Ksel lives per query row, so the query axis is part of the batch for this product.
    scores = torch.einsum("bhqd,bhqkd->bhqk", query, k_rep) * scale
    scores_fp32 = scores.float().masked_fill(~effective[:, None, :, :], float("-inf"))
    has_valid = effective.any(dim=-1, keepdim=True)  # [B, Tq, 1]
    probs = torch.softmax(scores_fp32, dim=-1)
    probs = torch.where(
        has_valid[:, None, :, :], probs, torch.zeros_like(probs)
    )
    probs = probs.to(query.dtype)
    return torch.einsum("bhqk,bhqkd->bhqd", probs, v_rep)
