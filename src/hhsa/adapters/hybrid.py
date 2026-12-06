"""Text-only HHSA adapters for hybrid Transformers decoders.

Keep the native attention forward (including projections, RoPE, KV updates and
output gates). Redirect only the post-cache attention math of full-attention layers.
"""

from __future__ import annotations

from contextvars import ContextVar
from copy import copy
from typing import Any
from weakref import WeakKeyDictionary

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle
from transformers import AttentionInterface, DynamicCache

from hhsa.adapters.base import AttentionBackendFn, BaseModelAdapter
from hhsa.cache.candidate_cache import CandidateCache
from hhsa.core.contracts import AttentionInputs, ModelSpec
from hhsa.core.indexer import IndexerKVCache
from hhsa.core.observer import AttentionObserver
from hhsa.kernels.torch_reference import dense_attention_reference

_BACKEND_NAME = "hhsa_full_attention"


def _pass_native_inputs(_module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    # Both pinned native implementations pass their extra kwargs to AttentionInterface.
    # The hidden states and internally-created cache otherwise go out of scope there.
    hidden = args[0] if args else kwargs["hidden_states"]
    cache = args[3] if len(args) > 3 else kwargs.get("cache", kwargs.get("past_key_values"))
    kwargs["_hhsa_native_inputs"] = (hidden, cache)
    return args, kwargs


def _attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    scaling: float,
    _hhsa_native_inputs: tuple[torch.Tensor, DynamicCache | None],
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    adapter = module._hhsa_adapter
    batch, _, tq, _ = query.shape
    tk = key.shape[2]
    # Unpadded, append-only full KV: chronological indices are absolute token positions.
    key_positions = torch.arange(tk, device=key.device).expand(batch, -1)
    if attention_mask is None:
        # The reference backend applies strict causal masking to these positions.
        valid = torch.ones((), dtype=torch.bool, device=query.device).expand(batch, tq, tk)
    else:
        if attention_mask.ndim != 4 or attention_mask.shape[1] != 1:
            raise ValueError("HHSA hybrid adapter expects an eager mask with one head axis")
        mask = attention_mask[:, 0]
        valid = (mask if mask.dtype == torch.bool else mask == 0).expand(batch, tq, tk)

    hidden, cache = _hhsa_native_inputs
    indexer_state = None if cache is None else adapter._indexer_state(cache)
    pools = adapter._forward_pools.get()
    candidate_state = pools[-1] if pools else None
    request_id = f"cache_{id(cache)}" if cache is not None else None

    inputs = AttentionInputs(
        query=query,
        key=key,
        value=value,
        query_positions=key_positions[:, -tq:],
        key_positions=key_positions,
        valid_mask=valid,
        scaling=scaling,
        layer_idx=module.layer_idx,
        hidden_states=hidden,
        indexer_state=indexer_state,
        candidate_state=candidate_state,
        request_id=request_id,
        training=module.training,
        dropout_p=dropout,
        return_attn_probs=bool(kwargs.get("output_attentions", False)),
        all_valid_mask=(attention_mask is None),
    )
    result = adapter.attention_backend(inputs, adapter.query_chunk_size, adapter.observer)
    return result.output.transpose(1, 2).contiguous(), result.diagnostics.get("attn_weights")


def _guard_text_forward(_model: nn.Module, args: tuple, kwargs: dict) -> None:
    unsupported = (
        "attention_mask", "position_ids", "pixel_values", "pixel_values_videos",
        "image_grid_thw", "video_grid_thw", "mm_token_type_ids", "mm_encoder_outputs",
    )
    if len(args) > 1 or any(kwargs.get(key) is not None for key in unsupported):
        raise ValueError("HHSA hybrid adapter supports unpadded, unpacked text with default positions only")
    for name in ("cache", "past_key_values"):
        cache = kwargs.get(name)
        if cache is not None and not isinstance(cache, DynamicCache):
            raise ValueError("HHSA hybrid adapter requires an append-only DynamicCache")


class _HybridAdapter(BaseModelAdapter):
    def __init__(self) -> None:
        self.attention_backend: AttentionBackendFn = dense_attention_reference
        self.observer: AttentionObserver | None = None
        self.query_chunk_size: int | None = None
        self._original_configs: dict[nn.Module, Any] = {}
        self._model: nn.Module | None = None
        self._handles: list[RemovableHandle] = []
        self._indexer_caches: WeakKeyDictionary[DynamicCache, IndexerKVCache] = WeakKeyDictionary()
        self._forward_pools: ContextVar[tuple[CandidateCache, ...]] = ContextVar("hhsa_pools", default=())

    def _indexer_state(self, cache: DynamicCache) -> IndexerKVCache:
        if not isinstance(cache, DynamicCache):
            raise ValueError("HHSA hybrid adapter requires an append-only DynamicCache")
        state = self._indexer_caches.get(cache)
        if state is None:
            state = IndexerKVCache()
            self._indexer_caches[cache] = state
        return state

    def _begin_forward(self, model: nn.Module, args: tuple, kwargs: dict) -> None:
        self._forward_pools.set((*self._forward_pools.get(), CandidateCache()))
        _guard_text_forward(model, args, kwargs)

    def _end_forward(self, _model: nn.Module, _args: tuple, _kwargs: dict, _output: Any) -> None:
        pools = self._forward_pools.get()
        if pools:
            pools[-1].clear()
            self._forward_pools.set(pools[:-1])

    def _decoder(self, model: nn.Module) -> nn.Module:
        raise NotImplementedError

    def install(self, model: nn.Module) -> nn.Module:
        if self._model is not None:
            raise RuntimeError("Uninstall this HHSA adapter before installing it again")
        decoder = self._decoder(model)
        targets = [
            decoder.layers[i].self_attn
            for i, layer_type in enumerate(decoder.config.layer_types)
            if layer_type == "full_attention"
        ]
        if not targets or decoder.config._attn_implementation != "eager":
            raise ValueError("HHSA hybrid adapter requires an eager model with full-attention layers")
        if any(hasattr(target, "_hhsa_adapter") for target in targets):
            raise RuntimeError("An HHSA adapter is already installed on this model")

        AttentionInterface.register(_BACKEND_NAME, _attention_forward)
        config = copy(decoder.config)
        config._attn_implementation = _BACKEND_NAME
        # The decoder keeps its eager config for native mask construction and all other mixers.
        for target in targets:
            self._original_configs[target] = target.config
            target.config = config
            target._hhsa_adapter = self
            self._handles.append(target.register_forward_pre_hook(_pass_native_inputs, with_kwargs=True))
        self._handles.append(model.register_forward_pre_hook(self._begin_forward, with_kwargs=True))
        self._handles.append(model.register_forward_hook(self._end_forward, with_kwargs=True, always_call=True))
        self._model = model
        return model

    def uninstall(self, model: nn.Module) -> nn.Module:
        if self._model is not model:
            raise ValueError("This HHSA adapter is not installed on the given model")
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for target, config in self._original_configs.items():
            target.config = config
            del target._hhsa_adapter
        self._original_configs.clear()
        self.reset_state()
        self._model = None
        return model

    def get_model_spec(self, model: nn.Module) -> ModelSpec:
        config = self._decoder(model).config
        rope = config.rope_parameters or {}
        return ModelSpec(
            model_family=self.model_family,
            num_layers=config.num_hidden_layers,
            num_q_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            hidden_size=config.hidden_size,
            max_position_embeddings=config.max_position_embeddings,
            rope_theta=rope.get("full_attention", rope).get("rope_theta"),
            vocab_size=config.vocab_size,
            sliding_window=getattr(config, "sliding_window", None),
        )

    def full_attention_layers(self, model: nn.Module) -> tuple[int, ...]:
        return tuple(
            i for i, layer_type in enumerate(self._decoder(model).config.layer_types)
            if layer_type == "full_attention"
        )

    def set_observer(self, observer: AttentionObserver | None) -> None:
        self.observer = observer

    def set_query_chunk_size(self, chunk_size: int | None) -> None:
        self.query_chunk_size = chunk_size

    def set_attention_backend(self, backend: AttentionBackendFn) -> None:
        self.attention_backend = backend

    def reset_state(self) -> None:
        self._indexer_caches.clear()


class Qwen35Adapter(_HybridAdapter):
    model_family = "qwen3_5"

    def _decoder(self, model: nn.Module) -> nn.Module:
        if model.config.model_type == self.model_family:
            return model.model.language_model
        if model.config.model_type == "qwen3_5_text":
            return model.model
        raise ValueError(f"Expected a Qwen3.5 model, got {model.config.model_type!r}")


class Lfm3Adapter(_HybridAdapter):
    model_family = "lfm3"

    def _decoder(self, model: nn.Module) -> nn.Module:
        if model.config.model_type != self.model_family:
            raise ValueError(f"Expected an LFM3 model, got {model.config.model_type!r}")
        return model.model
