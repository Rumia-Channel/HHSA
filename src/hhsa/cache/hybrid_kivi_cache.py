"""Hybrid KIVI DynamicCache for hybrid linear-attention + full-attention models (e.g. Qwen3.5).

Quantizes ONLY full-attention layers via `HHSAKiviCache` (K8V4 / K4V4 / K8V8, asymmetric
per-channel Key + per-token Value, BF16 recent window & sink tokens, zero duplicate BF16
KV history, Fused E3+A1 Triton Decode compatible), while preserving linear-attention / GDN
layers' Conv1d and Recurrent states via Transformers' native `LinearAttentionLayer`.
"""

from __future__ import annotations

from typing import Any

import torch
from transformers.cache_utils import (
    DYNAMIC_LAYER_TYPE_MAPPING,
    Cache,
    CacheLayerMixin,
    DynamicCache,
    LinearAttentionCacheLayerMixin,
    get_layer_types_and_kwargs,
)

from hhsa.cache.hf_kivi_cache import (
    HHSAKiviCache,
    KIVI_CACHE_MODES,
)
from hhsa.cache.quantized_kv_cache import QuantizedKVConfig

__all__ = [
    "HybridKiviDynamicCache",
    "KiviCacheLayer",
    "make_hybrid_kivi_cache_for_mode",
]


def _normalize_query_length(query_length: int | torch.Tensor) -> int:
    if torch.is_tensor(query_length):
        q_len = int(query_length.item()) if query_length.ndim == 0 else int(query_length.shape[0])
    else:
        q_len = int(query_length)
    if q_len < 0:
        raise ValueError(f"query_length must be >= 0, got {q_len}")
    return q_len


class KiviCacheLayer(CacheLayerMixin):
    """Transformers 5.x `CacheLayerMixin` backed by `HHSAKiviCache` for one full-attention layer.

    `update` appends the incoming `[B, Hkv, Tq, D]` slice into the shared `HHSAKiviCache`
    and returns that slice directly without materialising or retaining a dense BF16 history.
    Unsupported cache mutations (`crop`, `reorder_cache`, `batch_repeat_interleave`,
    `batch_select_indices`, `offload`, `prefetch`) raise `NotImplementedError` explicitly.
    """

    is_sliding = False
    is_compileable = False

    def __init__(self, kivi: HHSAKiviCache, layer_idx: int) -> None:
        super().__init__()
        self.kivi = kivi
        self.layer_idx = int(layer_idx)
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.dtype: torch.dtype | None = None
        self.device: torch.device | None = None

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.is_initialized = True

    @torch.no_grad()
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if key_states is None or value_states is None:
            raise ValueError("KiviCacheLayer.update requires Key and Value states")
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.kivi.append(self.layer_idx, key_states, value_states)
        # Never retain a dense history tensor on the layer object.
        self.keys = None
        self.values = None
        return key_states, value_states

    def get_seq_length(self) -> int:
        try:
            return int(self.kivi.tokens(self.layer_idx))
        except KeyError:
            return 0

    def get_max_length(self) -> int | None:
        return None

    def get_max_cache_shape(self) -> int:
        return -1

    def get_mask_sizes(self, cache_position: int | torch.Tensor) -> tuple[int, int]:
        q_len = _normalize_query_length(cache_position)
        return self.get_seq_length() + q_len, 0

    def reset(self) -> None:
        if hasattr(self.kivi, "_states"):
            self.kivi._states.pop(self.layer_idx, None)
        self.keys = None
        self.values = None
        self.is_initialized = False

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        raise NotImplementedError(
            "KiviCacheLayer does not support reorder_cache (beam search) on quantized KIVI history."
        )

    def crop(self, max_length: int) -> None:
        raise NotImplementedError(
            "KiviCacheLayer does not support crop on quantized KIVI history."
        )

    def batch_repeat_interleave(self, repeats: int) -> None:
        raise NotImplementedError(
            "KiviCacheLayer does not support batch_repeat_interleave on quantized KIVI history."
        )

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        raise NotImplementedError(
            "KiviCacheLayer does not support batch_select_indices on quantized KIVI history."
        )

    def offload(self) -> None:
        raise NotImplementedError(
            "KiviCacheLayer does not support CPU offloading."
        )

    def prefetch(self) -> None:
        raise NotImplementedError(
            "KiviCacheLayer does not support CPU prefetching."
        )


def _layer_state_bytes(layer: Any) -> int:
    """Exact resident bytes of a native linear-attention / sliding cache layer."""
    total = 0
    seen_ptrs: set[tuple[int, int]] = set()
    for attr in ("conv_states", "recurrent_states"):
        states = getattr(layer, attr, None)
        if isinstance(states, dict):
            iterable = states.values()
        elif isinstance(states, (list, tuple)):
            iterable = states
        elif torch.is_tensor(states):
            iterable = (states,)
        else:
            iterable = ()
        for t in iterable:
            if torch.is_tensor(t):
                key = (t.data_ptr(), int(t.numel() * t.element_size()))
                if key not in seen_ptrs:
                    seen_ptrs.add(key)
                    total += key[1]
    for attr in ("keys", "values"):
        t = getattr(layer, attr, None)
        if torch.is_tensor(t):
            key = (t.data_ptr(), int(t.numel() * t.element_size()))
            if key not in seen_ptrs:
                seen_ptrs.add(key)
                total += key[1]
    return total


class HybridKiviDynamicCache(DynamicCache):
    """DynamicCache subclass for hybrid GDN / linear-attention + full-attention models.

    Full-attention layers (`layer_type == 'full_attention'`) are backed by `KiviCacheLayer`
    sharing a single `HHSAKiviCache` instance (no duplicate BF16 history). Linear-attention /
    GDN layers keep Transformers' native `LinearAttentionLayer` (Conv1d + Recurrent states)
    completely untouched.
    """

    def __init__(
        self,
        kivi_config: QuantizedKVConfig,
        *,
        model_config: Any,
        use_fast_decode_plan: bool = False,
    ) -> None:
        if model_config is None:
            raise ValueError("HybridKiviDynamicCache requires model_config with layer_types")
        decoder_config = (
            model_config.get_text_config(decoder=True)
            if hasattr(model_config, "get_text_config")
            else model_config
        )
        layer_types, per_layer_kwargs = get_layer_types_and_kwargs(decoder_config)
        self.kivi_config = kivi_config
        self.kivi = HHSAKiviCache(
            kivi_config, use_fast_decode_plan=use_fast_decode_plan
        )
        self._layer_types: tuple[str, ...] = tuple(str(lt) for lt in layer_types)
        layers: list[Any] = []
        full_layers: list[int] = []
        linear_layers: list[int] = []
        for idx, (layer_type, layer_kwargs) in enumerate(zip(layer_types, per_layer_kwargs)):
            if str(layer_type) == "full_attention":
                layers.append(KiviCacheLayer(self.kivi, layer_idx=idx))
                full_layers.append(idx)
            else:
                layer_cls = DYNAMIC_LAYER_TYPE_MAPPING[layer_type]
                layer_obj = layer_cls(**layer_kwargs)
                layers.append(layer_obj)
                if isinstance(layer_obj, LinearAttentionCacheLayerMixin):
                    linear_layers.append(idx)
        self._full_attention_layers: tuple[int, ...] = tuple(full_layers)
        self._linear_attention_layers: tuple[int, ...] = tuple(linear_layers)
        Cache.__init__(self, layers=layers, offloading=False)

    @property
    def full_attention_layers(self) -> tuple[int, ...]:
        return self._full_attention_layers

    @property
    def linear_attention_layers(self) -> tuple[int, ...]:
        return self._linear_attention_layers

    @property
    def layer_types(self) -> tuple[str, ...]:
        return self._layer_types

    @property
    def mode_name(self) -> str:
        return f"kivi_k{self.kivi.key_bits}v{self.kivi.value_bits}"

    @property
    def is_compileable(self) -> bool:
        return False

    def get_seq_length(self, layer_idx: int | None = None) -> int:
        if layer_idx is None:
            if not self._full_attention_layers:
                return 0
            return int(self.layers[self._full_attention_layers[0]].get_seq_length())
        idx = int(layer_idx)
        layer = self.layers[idx]
        if isinstance(layer, LinearAttentionCacheLayerMixin):
            # Mirror Transformers' Cache.get_seq_length fallback to first attention layer
            if not self._full_attention_layers:
                return 0
            return int(self.layers[self._full_attention_layers[0]].get_seq_length())
        return int(layer.get_seq_length())

    def reset(self) -> None:
        self.kivi.clear()
        for layer in self.layers:
            if hasattr(layer, "reset"):
                layer.reset()

    def crop(self, tokens_to_remove: int) -> None:
        raise NotImplementedError(
            "HybridKiviDynamicCache does not support crop on quantized KIVI layers."
        )

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        raise NotImplementedError(
            "HybridKiviDynamicCache does not support reorder_cache (beam search)."
        )

    def batch_repeat_interleave(self, repeats: int) -> None:
        raise NotImplementedError(
            "HybridKiviDynamicCache does not support batch_repeat_interleave."
        )

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        raise NotImplementedError(
            "HybridKiviDynamicCache does not support batch_select_indices."
        )

    def offload(self, layer_idx: int, only_non_sliding: bool = True) -> None:
        raise NotImplementedError("HybridKiviDynamicCache does not support offloading.")

    def prefetch(self, layer_idx: int, only_non_sliding: bool = True) -> None:
        raise NotImplementedError("HybridKiviDynamicCache does not support prefetching.")

    # ------------------------------------------------------------------ accounting

    def live_bytes(self) -> int:
        """Exact resident bytes of the quantized full-attention KIVI layers."""
        return int(self.kivi.live_bytes())

    def gdn_state_bytes(self) -> int:
        """Exact resident bytes of all native linear-attention / GDN conv & recurrent states."""
        return sum(
            _layer_state_bytes(self.layers[idx]) for idx in self._linear_attention_layers
        )

    def other_layer_bytes(self) -> int:
        """Exact resident bytes of any non-full, non-linear layers (e.g. sliding window)."""
        tracked = set(self._full_attention_layers) | set(self._linear_attention_layers)
        return sum(
            _layer_state_bytes(layer)
            for idx, layer in enumerate(self.layers)
            if idx not in tracked
        )

    def total_live_bytes(self) -> int:
        """Total resident bytes across full-attention KIVI + GDN states + other layers."""
        return self.live_bytes() + self.gdn_state_bytes() + self.other_layer_bytes()

    def uncompressed_equivalent_bytes(self) -> int:
        """BF16 counterfactual bytes of the full-attention KV history."""
        return int(self.kivi.uncompressed_equivalent_bytes())

    def summary(self) -> dict[str, Any]:
        out = dict(self.kivi.summary())
        out["full_attention_layers"] = list(self._full_attention_layers)
        out["linear_attention_layers"] = list(self._linear_attention_layers)
        out["gdn_state_bytes"] = self.gdn_state_bytes()
        out["other_layer_bytes"] = self.other_layer_bytes()
        out["total_live_bytes"] = self.total_live_bytes()
        return out


def make_hybrid_kivi_cache_for_mode(
    mode: str,
    *,
    model_config: Any,
    group_size: int = 64,
    recent_window: int = 128,
    sink_tokens: int = 4,
    use_fast_decode_plan: bool = False,
) -> HybridKiviDynamicCache:
    """Build a `HybridKiviDynamicCache` for a `--kv-cache-mode` name."""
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
    return HybridKiviDynamicCache(
        config,
        model_config=model_config,
        use_fast_decode_plan=use_fast_decode_plan,
    )
