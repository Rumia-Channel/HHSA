"""CUDA-Graph-safe Hybrid KIVI StaticCache for Qwen3.5 / Hybrid GDN + Full-Attention models.

Replaces full-attention `StaticLayer` (BF16) with `KiviStaticCacheLayer` (pre-allocated
fixed-address Sink + Quantized K/V + Ring-Buffered Recent Window, zero BF16 full-KV
retention, zero dynamic allocation, zero CPU-GPU sync during Decode), while keeping
linear-attention / GDN layers on Transformers' native `LinearAttentionLayer` (Conv1d +
Recurrent states).
"""

from __future__ import annotations

from typing import Any

import torch
from transformers.cache_utils import (
    STATIC_LAYER_TYPE_MAPPING,
    Cache,
    CacheLayerMixin,
    LinearAttentionCacheLayerMixin,
    StaticCache,
    get_layer_types_and_kwargs,
)

from hhsa.cache.hf_kivi_cache import KIVI_CACHE_MODES
from hhsa.cache.hybrid_kivi_cache import _layer_state_bytes
from hhsa.cache.quantized_kv_cache import (
    QuantizedKVConfig,
    quantize_kv_per_channel,
    quantize_kv_tensor,
)
from hhsa.kernels.triton_kivi_static_graph import (
    compute_ring_capacity,
    static_kivi_decode_append_and_flush,
)

__all__ = [
    "HybridKiviStaticCache",
    "KiviStaticCacheLayer",
    "make_hybrid_kivi_static_cache_for_mode",
]


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


class KiviStaticCacheLayer(CacheLayerMixin):
    """Fixed-address, CUDA-Graph-safe KIVI K8V4/K4V4/K8V8 cache layer.

    Zero dual retention: `self.keys` and `self.values` stay `None` so no dense BF16
    history tensor is ever allocated or held.
    """

    is_sliding = False
    is_compileable = True

    def __init__(
        self,
        *,
        kivi_config: QuantizedKVConfig,
        layer_idx: int,
        max_cache_len: int,
    ) -> None:
        super().__init__()
        kivi_config.validate()
        g = int(kivi_config.group_size)
        if not _is_power_of_two(g) or g < 2:
            raise ValueError(f"KiviStaticCacheLayer requires power-of-2 group_size >= 2, got {g}")
        self.kivi_config = kivi_config
        self.layer_idx = int(layer_idx)
        self.max_cache_len = int(max_cache_len)
        self.key_bits = int(kivi_config.effective_key_bits)
        self.value_bits = int(kivi_config.effective_value_bits)
        self.group_size = g
        self.sink_tokens = int(kivi_config.sink_tokens)
        self.recent_window = int(kivi_config.quantize_recent_window)
        self.scale_dtype = kivi_config.torch_scale_dtype
        self.ring_capacity = compute_ring_capacity(self.recent_window, self.group_size)
        self.max_groups = max(1, (max(0, self.max_cache_len - self.sink_tokens) // self.group_size) + 1)
        self.max_quant_tokens = self.max_groups * self.group_size

        # Never retain dense BF16 history on the layer.
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.dtype: torch.dtype | None = None
        self.device: torch.device | None = None
        self.num_kv_heads: int = 0
        self.head_dim: int = 0

        # Pre-allocated fixed-address KIVI buffers (created on lazy_initialization)
        self.sink_k: torch.Tensor | None = None
        self.sink_v: torch.Tensor | None = None
        self.res_k: torch.Tensor | None = None
        self.res_v: torch.Tensor | None = None
        self.kq_p: torch.Tensor | None = None
        self.kq_s: torch.Tensor | None = None
        self.kq_z: torch.Tensor | None = None
        self.vq_p: torch.Tensor | None = None
        self.vq_s: torch.Tensor | None = None
        self.vq_z: torch.Tensor | None = None
        self.total_len_buf: torch.Tensor | None = None
        self.quant_len_buf: torch.Tensor | None = None

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        b, hkv, _, d = key_states.shape
        if b != 1:
            raise ValueError(f"KiviStaticCacheLayer supports batch_size=1, got {b}")
        if self.value_bits == 4 and d % self.group_size != 0:
            raise ValueError(
                f"head_dim={d} must be divisible by group_size={self.group_size} for V4"
            )
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.num_kv_heads = int(hkv)
        self.head_dim = int(d)

        sink_alloc = max(1, self.sink_tokens)
        self.sink_k = torch.zeros((1, hkv, sink_alloc, d), dtype=self.dtype, device=self.device)
        self.sink_v = torch.zeros((1, hkv, sink_alloc, d), dtype=self.dtype, device=self.device)
        self.res_k = torch.zeros((1, hkv, self.ring_capacity, d), dtype=self.dtype, device=self.device)
        self.res_v = torch.zeros((1, hkv, self.ring_capacity, d), dtype=self.dtype, device=self.device)

        k_time_dim = self.group_size if self.key_bits == 8 else (self.group_size // 2)
        self.kq_p = torch.zeros(
            (1, hkv, self.max_groups, k_time_dim, d), dtype=torch.uint8, device=self.device
        )
        self.kq_s = torch.zeros(
            (1, hkv, self.max_groups, 1, d), dtype=self.scale_dtype, device=self.device
        )
        self.kq_z = torch.zeros(
            (1, hkv, self.max_groups, 1, d), dtype=self.scale_dtype, device=self.device
        )

        if self.value_bits == 4:
            n_vg = d // self.group_size
            self.vq_p = torch.zeros(
                (1, hkv, self.max_quant_tokens, n_vg, self.group_size // 2),
                dtype=torch.uint8,
                device=self.device,
            )
            self.vq_s = torch.zeros(
                (1, hkv, self.max_quant_tokens, n_vg), dtype=self.scale_dtype, device=self.device
            )
            self.vq_z = torch.zeros(
                (1, hkv, self.max_quant_tokens, n_vg), dtype=self.scale_dtype, device=self.device
            )
        else:
            self.vq_p = torch.zeros(
                (1, hkv, self.max_quant_tokens, d), dtype=torch.int8, device=self.device
            )
            self.vq_s = torch.zeros(
                (1, hkv, self.max_quant_tokens, 1), dtype=self.scale_dtype, device=self.device
            )
            self.vq_z = None

        self.total_len_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.quant_len_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.is_initialized = True

    @torch.no_grad()
    def _prefill_update(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        """Populate static KIVI buffers directly from contiguous prefill `[1, Hkv, Tq, D]`."""
        assert self.sink_k is not None and self.sink_v is not None
        assert self.res_k is not None and self.res_v is not None
        assert self.kq_p is not None and self.kq_s is not None and self.kq_z is not None
        assert self.vq_p is not None and self.vq_s is not None
        assert self.total_len_buf is not None and self.quant_len_buf is not None

        tq = int(key_states.shape[2])
        if tq > self.max_cache_len:
            raise ValueError(f"Prefill length {tq} exceeds max_cache_len={self.max_cache_len}")

        s = min(self.sink_tokens, tq)
        if s > 0:
            self.sink_k[:, :, :s, :].copy_(key_states[:, :, :s, :])
            self.sink_v[:, :, :s, :].copy_(value_states[:, :, :s, :])

        rem = tq - s
        n_groups = max(0, (rem - self.recent_window) // self.group_size)
        q_len = n_groups * self.group_size

        if n_groups > 0:
            k_q_in = key_states[:, :, s : s + q_len, :]
            v_q_in = value_states[:, :, s : s + q_len, :]
            kq = quantize_kv_per_channel(
                k_q_in, bits=self.key_bits, group_size=self.group_size, scale_dtype=self.scale_dtype
            )
            self.kq_p[:, :, :n_groups, :, :].copy_(kq.payload)
            self.kq_s[:, :, :n_groups, :, :].copy_(kq.scale)
            assert kq.zero_point is not None
            self.kq_z[:, :, :n_groups, :, :].copy_(kq.zero_point)

            vq = quantize_kv_tensor(
                v_q_in, bits=self.value_bits, group_size=self.group_size, scale_dtype=self.scale_dtype
            )
            self.vq_p[:, :, :q_len, ...].copy_(vq.payload)
            self.vq_s[:, :, :q_len, ...].copy_(vq.scale)
            if self.vq_z is not None and vq.zero_point is not None:
                self.vq_z[:, :, :q_len, ...].copy_(vq.zero_point)

        # Place unquantized residual tokens into ring buffer at `ring_idx = (pos - S) % R_cap`
        res_start = s + q_len
        res_count = tq - res_start
        if res_count > 0:
            rel_positions = torch.arange(q_len, q_len + res_count, device=key_states.device, dtype=torch.long)
            ring_indices = rel_positions % self.ring_capacity
            self.res_k.index_copy_(2, ring_indices, key_states[:, :, res_start:tq, :])
            self.res_v.index_copy_(2, ring_indices, value_states[:, :, res_start:tq, :])

        self.total_len_buf.fill_(tq)
        self.quant_len_buf.fill_(q_len)

    @torch.no_grad()
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        tq = int(key_states.shape[2])
        if tq > 1:
            self._prefill_update(key_states, value_states)
        else:
            assert self.sink_k is not None and self.sink_v is not None
            assert self.res_k is not None and self.res_v is not None
            assert self.kq_p is not None and self.kq_s is not None and self.kq_z is not None
            assert self.vq_p is not None and self.vq_s is not None
            assert self.total_len_buf is not None and self.quant_len_buf is not None
            static_kivi_decode_append_and_flush(
                k_new=key_states,
                v_new=value_states,
                sink_k=self.sink_k,
                sink_v=self.sink_v,
                res_k=self.res_k,
                res_v=self.res_v,
                kq_p=self.kq_p,
                kq_s=self.kq_s,
                kq_z=self.kq_z,
                vq_p=self.vq_p,
                vq_s=self.vq_s,
                vq_z=self.vq_z,
                total_len_buf=self.total_len_buf,
                quant_len_buf=self.quant_len_buf,
                sink_tokens=self.sink_tokens,
                recent_window=self.recent_window,
                group_size=self.group_size,
                key_bits=self.key_bits,
                value_bits=self.value_bits,
            )

        # Never retain dense BF16 history.
        self.keys = None
        self.values = None
        return key_states, value_states

    def get_seq_length(self) -> int | torch.Tensor:
        if not self.is_initialized or self.total_len_buf is None:
            return 0
        # Return 0-D GPU tensor (matching transformers StaticLayer.cumulative_length)
        # so forward() / mask construction never triggers a D2H sync during CUDA Graph capture.
        return self.total_len_buf[0]

    def get_max_length(self) -> int:
        return self.max_cache_len

    def get_max_cache_shape(self) -> int:
        return self.max_cache_len

    def get_mask_sizes(self, cache_position: int | torch.Tensor) -> tuple[int, int]:
        # Static Python int — zero CPU-GPU sync during CUDA Graph capture/replay.
        return self.max_cache_len, 0

    def reset(self) -> None:
        if self.is_initialized:
            for t in (
                self.sink_k, self.sink_v, self.res_k, self.res_v,
                self.kq_p, self.kq_s, self.kq_z,
                self.vq_p, self.vq_s, self.vq_z,
                self.total_len_buf, self.quant_len_buf,
            ):
                if t is not None:
                    t.zero_()

    def snapshot_state(self) -> dict[str, Any]:
        """Snapshot post-prefill state for exact in-place CUDA Graph parity rollback."""
        assert self.is_initialized
        assert self.total_len_buf is not None and self.quant_len_buf is not None
        assert self.res_k is not None and self.res_v is not None
        total = int(self.total_len_buf.item())
        q_len = int(self.quant_len_buf.item())
        n_groups = q_len // self.group_size
        return {
            "total": total,
            "quant_len": q_len,
            "n_groups": n_groups,
            "res_k": self.res_k.detach().clone(),
            "res_v": self.res_v.detach().clone(),
            "sink_k": self.sink_k.detach().clone() if self.sink_k is not None else None,
            "sink_v": self.sink_v.detach().clone() if self.sink_v is not None else None,
        }

    @torch.no_grad()
    def restore_state_inplace(self, snap: dict[str, Any]) -> None:
        """Restore post-prefill state IN-PLACE at the exact GPU addresses captured by CUDA Graph."""
        assert self.is_initialized
        assert self.total_len_buf is not None and self.quant_len_buf is not None
        assert self.res_k is not None and self.res_v is not None
        assert self.kq_p is not None and self.kq_s is not None and self.kq_z is not None
        assert self.vq_p is not None and self.vq_s is not None

        self.total_len_buf.fill_(int(snap["total"]))
        self.quant_len_buf.fill_(int(snap["quant_len"]))
        self.res_k.copy_(snap["res_k"])
        self.res_v.copy_(snap["res_v"])
        if snap["sink_k"] is not None and self.sink_k is not None:
            self.sink_k.copy_(snap["sink_k"])
        if snap["sink_v"] is not None and self.sink_v is not None:
            self.sink_v.copy_(snap["sink_v"])

        # Zero any groups flushed during warmup/capture beyond post-prefill `n_groups`
        ng = int(snap["n_groups"])
        ql = int(snap["quant_len"])
        if ng < self.max_groups:
            self.kq_p[:, :, ng:, :, :].zero_()
            self.kq_s[:, :, ng:, :, :].zero_()
            self.kq_z[:, :, ng:, :, :].zero_()
        if ql < self.max_quant_tokens:
            self.vq_p[:, :, ql:, ...].zero_()
            self.vq_s[:, :, ql:, ...].zero_()
            if self.vq_z is not None:
                self.vq_z[:, :, ql:, ...].zero_()

    def live_bytes(self) -> int:
        if not self.is_initialized:
            return 0
        total = 0
        for t in (
            self.sink_k, self.sink_v, self.res_k, self.res_v,
            self.kq_p, self.kq_s, self.kq_z,
            self.vq_p, self.vq_s, self.vq_z,
            self.total_len_buf, self.quant_len_buf,
        ):
            if t is not None:
                total += int(t.numel() * t.element_size())
        return total

    def uncompressed_equivalent_bytes(self) -> int:
        """BF16 counterfactual StaticCache bytes for `max_cache_len`."""
        if not self.is_initialized or self.dtype is None:
            return 0
        elem = torch.empty((), dtype=self.dtype).element_size()
        return int(2 * 1 * self.num_kv_heads * self.max_cache_len * self.head_dim * elem)

    def detailed_memory_breakdown(self) -> dict[str, int]:
        """Exact byte breakdown: reserved StaticCache vs active KV vs quantization metadata."""
        if not self.is_initialized or self.dtype is None:
            return {
                "reserved_kv_bytes": 0,
                "reserved_payload_bytes": 0,
                "reserved_metadata_bytes": 0,
                "reserved_sink_ring_bytes": 0,
                "active_kv_bytes": 0,
                "active_payload_bytes": 0,
                "active_metadata_bytes": 0,
                "active_sink_ring_bytes": 0,
                "bf16_reserved_kv_bytes": 0,
                "bf16_active_kv_bytes": 0,
            }
        def _tb(t: torch.Tensor | None) -> int:
            return int(t.numel() * t.element_size()) if t is not None else 0

        res_payload = _tb(self.kq_p) + _tb(self.vq_p)
        res_meta = _tb(self.kq_s) + _tb(self.kq_z) + _tb(self.vq_s) + _tb(self.vq_z)
        res_sr = (
            _tb(self.sink_k) + _tb(self.sink_v) + _tb(self.res_k) + _tb(self.res_v)
            + _tb(self.total_len_buf) + _tb(self.quant_len_buf)
        )
        res_total = res_payload + res_meta + res_sr

        tot = int(self.total_len_buf.item()) if self.total_len_buf is not None else 0
        ql = int(self.quant_len_buf.item()) if self.quant_len_buf is not None else 0
        ng = ql // self.group_size
        elem = torch.empty((), dtype=self.dtype).element_size()
        meta_elem = torch.empty((), dtype=self.scale_dtype).element_size()

        # Active quantized payload bytes
        k_time_dim = self.group_size if self.key_bits == 8 else (self.group_size // 2)
        act_kq_p = int(self.num_kv_heads * ng * k_time_dim * self.head_dim)
        if self.value_bits == 4:
            n_vg = self.head_dim // self.group_size
            act_vq_p = int(self.num_kv_heads * ql * n_vg * (self.group_size // 2))
            act_vq_meta = int(2 * self.num_kv_heads * ql * n_vg * meta_elem)
        else:
            act_vq_p = int(self.num_kv_heads * ql * self.head_dim)
            act_vq_meta = int(self.num_kv_heads * ql * meta_elem)
        act_kq_meta = int(2 * self.num_kv_heads * ng * self.head_dim * meta_elem)
        act_payload = act_kq_p + act_vq_p
        act_meta = act_kq_meta + act_vq_meta

        # Active unquantized tokens in sink + recent window
        act_sink_tok = min(self.sink_tokens, tot)
        act_res_tok = max(0, tot - act_sink_tok - ql)
        act_sr = int(2 * self.num_kv_heads * (act_sink_tok + act_res_tok) * self.head_dim * elem)

        return {
            "reserved_kv_bytes": res_total,
            "reserved_payload_bytes": res_payload,
            "reserved_metadata_bytes": res_meta,
            "reserved_sink_ring_bytes": res_sr,
            "active_kv_bytes": act_payload + act_meta + act_sr,
            "active_payload_bytes": act_payload,
            "active_metadata_bytes": act_meta,
            "active_sink_ring_bytes": act_sr,
            "bf16_reserved_kv_bytes": self.uncompressed_equivalent_bytes(),
            "bf16_active_kv_bytes": int(2 * self.num_kv_heads * tot * self.head_dim * elem),
        }

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        raise NotImplementedError("KiviStaticCacheLayer does not support reorder_cache.")

    def crop(self, max_length: int) -> None:
        raise NotImplementedError("KiviStaticCacheLayer does not support crop.")

    def batch_repeat_interleave(self, repeats: int) -> None:
        raise NotImplementedError("KiviStaticCacheLayer does not support batch_repeat_interleave.")

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        raise NotImplementedError("KiviStaticCacheLayer does not support batch_select_indices.")

    def offload(self) -> None:
        raise NotImplementedError("KiviStaticCacheLayer does not support offload.")

    def prefetch(self) -> None:
        raise NotImplementedError("KiviStaticCacheLayer does not support prefetch.")


class HybridKiviStaticCache(StaticCache):
    """StaticCache subclass for Hybrid GDN + KIVI K8V4/K4V4 Full-Model CUDA Graph."""

    is_static_kivi: bool = True

    def __init__(
        self,
        kivi_config: QuantizedKVConfig,
        *,
        model_config: Any,
        max_cache_len: int,
    ) -> None:
        if model_config is None:
            raise ValueError("HybridKiviStaticCache requires model_config with layer_types")
        kivi_config.validate()
        decoder_config = (
            model_config.get_text_config(decoder=True)
            if hasattr(model_config, "get_text_config")
            else model_config
        )
        layer_types, per_layer_kwargs = get_layer_types_and_kwargs(decoder_config)
        self.kivi_config = kivi_config
        self.max_cache_len = int(max_cache_len)
        self._layer_types: tuple[str, ...] = tuple(str(lt) for lt in layer_types)

        layers: list[Any] = []
        full_layers: list[int] = []
        linear_layers: list[int] = []
        for idx, (layer_type, layer_kwargs) in enumerate(zip(layer_types, per_layer_kwargs)):
            if str(layer_type) == "full_attention":
                layers.append(
                    KiviStaticCacheLayer(
                        kivi_config=kivi_config,
                        layer_idx=idx,
                        max_cache_len=self.max_cache_len,
                    )
                )
                full_layers.append(idx)
            else:
                layer_cls = STATIC_LAYER_TYPE_MAPPING[layer_type]
                layer_obj = layer_cls(max_cache_len=self.max_cache_len, **layer_kwargs)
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
    def mode_name(self) -> str:
        return f"kivi_static_k{self.kivi_config.effective_key_bits}v{self.kivi_config.effective_value_bits}"

    def get_kivi_layer(self, layer_idx: int) -> KiviStaticCacheLayer:
        layer = self.layers[int(layer_idx)]
        if not isinstance(layer, KiviStaticCacheLayer):
            raise TypeError(f"Layer {layer_idx} is {type(layer).__name__}, not KiviStaticCacheLayer")
        return layer

    def snapshot_kivi_states(self) -> dict[int, dict[str, Any]]:
        return {
            lid: self.get_kivi_layer(lid).snapshot_state()
            for lid in self._full_attention_layers
        }

    def restore_kivi_states_inplace(self, snap: dict[int, dict[str, Any]]) -> int:
        restored = 0
        for lid in self._full_attention_layers:
            if lid in snap:
                self.get_kivi_layer(lid).restore_state_inplace(snap[lid])
                restored += 1
        return restored

    def live_bytes(self) -> int:
        return sum(self.get_kivi_layer(lid).live_bytes() for lid in self._full_attention_layers)

    def gdn_state_bytes(self) -> int:
        return sum(_layer_state_bytes(self.layers[lid]) for lid in self._linear_attention_layers)

    def sliding_window_state_bytes(self) -> int:
        """Reserved/active native sliding-window K/V + local mixer state, excluding KIVI + linear layers."""
        full = {int(x) for x in self._full_attention_layers}; linear = {int(x) for x in self._linear_attention_layers}; total = 0
        for lid, layer in enumerate(self.layers):
            if lid in full or lid in linear: continue
            total += _layer_state_bytes(layer)
        return int(total)

    def total_live_bytes(self) -> int:
        return self.live_bytes() + self.gdn_state_bytes() + self.sliding_window_state_bytes()

    def uncompressed_equivalent_bytes(self) -> int:
        return sum(
            self.get_kivi_layer(lid).uncompressed_equivalent_bytes()
            for lid in self._full_attention_layers
        )

    def compression_ratio(self) -> float:
        live = self.live_bytes()
        uncomp = self.uncompressed_equivalent_bytes()
        return round(uncomp / max(1, live), 3) if uncomp > 0 else 1.0

    def detailed_memory_breakdown(self) -> dict[str, Any]:
        agg: dict[str, int] = {}
        for lid in self._full_attention_layers:
            part = self.get_kivi_layer(lid).detailed_memory_breakdown()
            for k, v in part.items():
                agg[k] = agg.get(k, 0) + int(v)
        gdn_b = self.gdn_state_bytes(); swa_b = self.sliding_window_state_bytes()
        agg["gdn_state_bytes"] = gdn_b
        agg["swa_state_bytes"] = swa_b
        agg["sliding_window_bytes"] = swa_b
        agg["reserved_total_cache_bytes"] = agg.get("reserved_kv_bytes", 0) + gdn_b + swa_b
        agg["active_total_cache_bytes"] = agg.get("active_kv_bytes", 0) + gdn_b + swa_b
        res_kv = max(1, agg.get("reserved_kv_bytes", 0))
        act_kv = max(1, agg.get("active_kv_bytes", 0))
        return {
            **agg,
            "reserved_kv_compression_ratio": round(agg.get("bf16_reserved_kv_bytes", 0) / res_kv, 4),
            "active_kv_compression_ratio": round(agg.get("bf16_active_kv_bytes", 0) / act_kv, 4),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode_name,
            "max_cache_len": self.max_cache_len,
            "key_bits": self.kivi_config.effective_key_bits,
            "value_bits": self.kivi_config.effective_value_bits,
            "group_size": self.kivi_config.group_size,
            "recent_window": self.kivi_config.quantize_recent_window,
            "sink_tokens": self.kivi_config.sink_tokens,
            "full_attention_layers": list(self._full_attention_layers),
            "linear_attention_layers": list(self._linear_attention_layers),
            "kivi_kv_bytes": self.live_bytes(),
            "gdn_state_bytes": self.gdn_state_bytes(),
            "total_live_bytes": self.total_live_bytes(),
            "uncompressed_bf16_kv_bytes": self.uncompressed_equivalent_bytes(),
            "kv_compression_ratio": self.compression_ratio(),
        }


def make_hybrid_kivi_static_cache_for_mode(
    mode: str,
    *,
    model_config: Any,
    max_cache_len: int,
    group_size: int = 64,
    recent_window: int = 128,
    sink_tokens: int = 4,
) -> HybridKiviStaticCache:
    """Build a CUDA-Graph-safe `HybridKiviStaticCache` for `kivi_k8v4`, `kivi_k4v4`, or `kivi_k8v8`."""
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
    return HybridKiviStaticCache(
        config,
        model_config=model_config,
        max_cache_len=int(max_cache_len),
    )
