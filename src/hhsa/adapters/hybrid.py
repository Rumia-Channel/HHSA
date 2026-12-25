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
from transformers import AttentionInterface, DynamicCache, StaticCache

from hhsa.adapters.base import AttentionBackendFn, BaseModelAdapter
from hhsa.cache.candidate_cache import CandidateCache
from hhsa.cache.hf_kivi_cache import HHSAKiviCache
from hhsa.core.contracts import AttentionInputs, ModelSpec
from hhsa.core.indexer import IndexerKVCache
from hhsa.core.observer import AttentionObserver
from hhsa.kernels.torch_reference import dense_attention_reference

_BACKEND_NAME = "hhsa_full_attention"


def _pass_native_inputs(_module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    # The native implementations pass their extra kwargs to AttentionInterface.
    # The hidden states and internally-created cache otherwise go out of scope there.
    hidden = args[0] if args else kwargs["hidden_states"]
    cache = kwargs.get("cache", kwargs.get("past_key_values"))
    if cache is None and len(args) > 3 and isinstance(args[3], (DynamicCache, StaticCache)):
        cache = args[3]
    cache_position = kwargs.get("cache_position")
    kwargs["_hhsa_native_inputs"] = (hidden, cache, cache_position)
    return args, kwargs


def _shared_proj_from_hidden(
    module: nn.Module, hidden: torch.Tensor, tq: int
) -> torch.Tensor | None:
    """Return Gemma 4's raw shared K/V projection `p = k_proj(hidden)` before norm/RoPE.

    On `attention_k_eq_v=True` full-attention layers the native forward drops `v_proj`,
    sets `value_states = key_states = k_proj(hidden_states)`, then applies `k_norm` +
    Proportional RoPE to the key path and `v_norm` to the value path before handing the
    final post-norm/post-RoPE tensors to the attention interface. Shared-Projection KV
    caching needs the pre-norm/pre-RoPE projection `p` instead. `hidden` is the exact
    `self_attn` input captured by `_pass_native_inputs`, so recomputing `k_proj(hidden)`
    reproduces `p` without patching native module state.
    """
    k_proj = getattr(module, "k_proj", None)
    v_proj = getattr(module, "v_proj", None)
    is_shared_proj = bool(getattr(module, "use_alternative_attention", False)) or (
        v_proj is None and k_proj is not None and bool(getattr(getattr(module, "config", None), "attention_k_eq_v", False))
    )
    if not is_shared_proj:
        return None
    if bool(getattr(module, "is_kv_shared_layer", False)):
        # KV-shared layers reuse another layer's K/V and own no k_proj/k_norm/v_norm.
        return None
    if k_proj is None:
        return None
    if int(hidden.shape[1]) != int(tq):
        raise ValueError(
            "shared_proj_p requires hidden sequence length "
            f"({int(hidden.shape[1])}) to equal query length ({int(tq)})"
        )
    head_dim = int(getattr(module, "head_dim", 0))
    if head_dim <= 0:
        return None
    proj = k_proj(hidden).view(hidden.shape[0], int(tq), -1, head_dim)
    return proj.transpose(1, 2).contiguous()


def _attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    scaling: float,
    _hhsa_native_inputs: tuple[torch.Tensor, Any, torch.Tensor | None],
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    adapter = module._hhsa_adapter
    batch, _, tq, _ = query.shape
    hidden, cache, cache_position = _hhsa_native_inputs
    is_static_kivi = bool(getattr(cache, "is_static_kivi", False)) if cache is not None else False
    is_univ_bridge = bool(getattr(cache, "is_universal_static_bridge", False)) if cache is not None else False
    kivi_obj: Any = None
    univ_static_obj: Any = None
    univ_bridge_obj: Any = None
    if is_univ_bridge and getattr(cache, "graph_capture_device_pos", None) is not None and tq == 1:
        univ_bridge_obj = cache
        univ_static_obj = cache.static_cache
        tk = 1
        key_positions = cache.graph_capture_device_pos.view(1, 1)
        valid = torch.ones((1, 1, 1), dtype=torch.bool, device=query.device)
    else:
        if is_univ_bridge:
            univ_bridge_obj = cache
            univ_static_obj = cache.static_cache
            tk = int(cache.get_seq_length(module.layer_idx))
        elif is_static_kivi:
            kivi_obj = cache
            # Pure Python int — zero CPU-GPU sync during CUDA Graph capture/replay.
            tk = int(key.shape[2]) if tq > 1 else int(cache.max_cache_len)
        else:
            kivi_cand = getattr(cache, "kivi", None) if cache is not None else None
            if isinstance(kivi_cand, HHSAKiviCache):
                kivi_obj = kivi_cand
                tk = int(cache.get_seq_length(module.layer_idx))
            else:
                tk = int(key.shape[2])
        # Unpadded, append-only full KV: chronological indices are absolute token positions.
        key_positions = torch.arange(tk, device=key.device).expand(batch, -1)
        if attention_mask is None:
            # The reference backend applies strict causal masking to these positions.
            valid = torch.ones((), dtype=torch.bool, device=query.device).expand(batch, tq, tk)
        else:
            if attention_mask.ndim != 4 or attention_mask.shape[1] != 1:
                raise ValueError("HHSA hybrid adapter expects an attention mask with one head axis")
            mask = attention_mask[:, 0]
            valid = mask if mask.dtype == torch.bool else mask == 0
            if int(valid.shape[-1]) > int(tk):
                valid = valid[..., : int(tk)]
            elif int(valid.shape[-1]) < int(tk):
                pad_shape = (*valid.shape[:-1], int(tk) - int(valid.shape[-1]))
                valid = torch.cat(
                    [valid, torch.zeros(pad_shape, dtype=torch.bool, device=valid.device)], dim=-1
                )
            valid = valid.expand(batch, tq, tk)

    indexer_state = None if cache is None else adapter._indexer_state(cache)
    pools = adapter._forward_pools.get()
    candidate_state = pools[-1] if pools else None
    request_id = f"cache_{id(cache)}" if cache is not None else None

    position_ids_arg = kwargs.get("position_ids")
    if isinstance(cache, StaticCache) and cache_position is not None:
        query_positions = cache_position.to(device=key.device, dtype=torch.long).view(1, -1).expand(batch, -1)
    elif isinstance(position_ids_arg, torch.Tensor):
        query_positions = position_ids_arg.to(device=key.device, dtype=torch.long)
        if query_positions.ndim == 1:
            query_positions = query_positions.view(1, -1).expand(batch, -1)
        elif query_positions.ndim != 2:
            query_positions = query_positions.reshape(query_positions.shape[0], -1)
        if query_positions.shape[0] == 1 and batch > 1:
            query_positions = query_positions.expand(batch, -1)
        query_positions = query_positions[:, -tq:]
    else:
        query_positions = key_positions[:, -tq:]
    shared_proj_p: torch.Tensor | None = None
    k_norm_weight: torch.Tensor | None = None
    if bool(getattr(adapter.attention_backend, "requires_shared_proj_p", False)):
        shared_proj_p = _shared_proj_from_hidden(module, hidden, tq)
        if shared_proj_p is not None:
            k_norm_mod = getattr(module, "k_norm", None)
            knw = getattr(k_norm_mod, "weight", None) if k_norm_mod is not None else None
            if isinstance(knw, torch.Tensor):
                k_norm_weight = knw
    inputs = AttentionInputs(
        query=query,
        key=key,
        value=value,
        query_positions=query_positions,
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
        all_valid_mask=attention_mask is None or adapter._unpadded_depth.get() > 0,
        kivi_cache=kivi_obj,
        total_kv_len=(tk if (kivi_obj is not None or univ_static_obj is not None) else None),
        shared_proj_p=shared_proj_p,
        k_norm_weight=k_norm_weight,
        honor_bidirectional_valid_mask=bool(adapter.allow_multimodal_inputs and attention_mask is not None),
        universal_static_cache=univ_static_obj,
        universal_cache_bridge=univ_bridge_obj,
    )
    result = adapter.attention_backend(inputs, adapter.query_chunk_size, adapter.observer)
    return result.output.transpose(1, 2).contiguous(), result.diagnostics.get("attn_weights")


def _guard_text_forward(_model: nn.Module, args: tuple, kwargs: dict) -> None:
    cache_arg = kwargs.get("cache") or kwargs.get("past_key_values")
    is_graph_decode = bool(
        (cache_arg is not None and getattr(cache_arg, "graph_capture_device_pos", None) is not None)
        or getattr(_model, "_hhsa_allow_explicit_position_ids", False)
    )
    unsupported = (
        "attention_mask", "pixel_values", "pixel_values_videos",
        "input_features", "input_features_mask",
        "image_grid_thw", "video_grid_thw", "mm_token_type_ids", "mm_encoder_outputs",
    ) + (() if is_graph_decode else ("position_ids",))
    if len(args) > 1 or any(kwargs.get(key) is not None for key in unsupported):
        raise ValueError("HHSA hybrid adapter supports unpadded, unpacked text with default positions only")
    for name in ("cache", "past_key_values"):
        cache = kwargs.get(name)
        if cache is not None and not isinstance(cache, (DynamicCache, StaticCache)):
            raise ValueError("HHSA hybrid adapter requires a DynamicCache or StaticCache")


def _passthrough_kv_shared_inputs_unified(
    hidden_states: torch.Tensor,
    position_embeddings: Any,
    causal_mask_mapping: Any,
    logits_to_keep: int | torch.Tensor,
    cache: Any,
    **_kwargs: Any,
) -> tuple[Any, Any, Any]:
    """Gemma4Unified variant: return three fields, no per-layer-inputs component."""
    return hidden_states, position_embeddings, causal_mask_mapping


def _passthrough_kv_shared_inputs(
    hidden_states: torch.Tensor,
    per_layer_inputs: torch.Tensor | None,
    position_embeddings: Any,
    causal_mask_mapping: Any,
    logits_to_keep: int | torch.Tensor,
    cache: Any,
    **_kwargs: Any,
) -> tuple[Any, Any, Any, Any]:
    """Keep every prompt token visible to HHSA before native KV-shared layers run.

    Gemma 4 slices these inputs to the last `logits_to_keep` rows because its KV-shared
    layers write no cache. HHSA still needs the full prefill to populate
    `IndexerKVCache`, so the adapter installs this pass-through and restores the native
    bound method on uninstall.
    """
    return hidden_states, per_layer_inputs, position_embeddings, causal_mask_mapping


class _HybridAdapter(BaseModelAdapter):
    def __init__(self, *, allow_multimodal_inputs: bool = False) -> None:
        self.attention_backend: AttentionBackendFn = dense_attention_reference
        self.observer: AttentionObserver | None = None
        self.query_chunk_size: int | None = None
        self.allow_multimodal_inputs: bool = bool(allow_multimodal_inputs)
        self._original_configs: dict[nn.Module, Any] = {}
        self._model: nn.Module | None = None
        self._handles: list[RemovableHandle] = []
        self._indexer_caches: WeakKeyDictionary[DynamicCache, IndexerKVCache] = WeakKeyDictionary()
        self._forward_pools: ContextVar[tuple[CandidateCache, ...]] = ContextVar("hhsa_pools", default=())
        # Balanced around the guarded forward: `_begin_forward` increments before the
        # guard can raise and the always-call end hook decrements, so only calls that pass
        # the guard reach an attention forward with a positive depth.
        self._unpadded_depth: ContextVar[int] = ContextVar("hhsa_unpadded_depth", default=0)

    def _indexer_state(self, cache: DynamicCache | StaticCache) -> IndexerKVCache:
        if not isinstance(cache, (DynamicCache, StaticCache)):
            raise ValueError("HHSA hybrid adapter requires a DynamicCache or StaticCache")
        state = self._indexer_caches.get(cache)
        if state is None:
            state = IndexerKVCache()
            self._indexer_caches[cache] = state
        return state

    def _begin_forward(self, model: nn.Module, args: tuple, kwargs: dict) -> None:
        # Push/increment before the guard: the always-call forward hook still runs when
        # the guard raises, so both stacks must be balanced on the failure path too.
        self._forward_pools.set((*self._forward_pools.get(), CandidateCache()))
        if self.allow_multimodal_inputs:
            # Multimodal/mask-preserving path: do NOT set _unpadded_depth so native valid_mask
            # (including Gemma 4 bidirectional vision masks & padding) is ALWAYS respected!
            for name in ("cache", "past_key_values"):
                cache = kwargs.get(name)
                if cache is not None and not isinstance(cache, (DynamicCache, StaticCache)):
                    raise ValueError("HHSA hybrid adapter requires a DynamicCache or StaticCache")
            return
        self._unpadded_depth.set(self._unpadded_depth.get() + 1)
        _guard_text_forward(model, args, kwargs)

    def _end_forward(self, _model: nn.Module, _args: tuple, _kwargs: dict, _output: Any) -> None:
        pools = self._forward_pools.get()
        if pools:
            pools[-1].clear()
            self._forward_pools.set(pools[:-1])
        depth = self._unpadded_depth.get()
        if depth:
            self._unpadded_depth.set(depth - 1)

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
        if not targets or decoder.config._attn_implementation not in ("eager", "sdpa"):
            raise ValueError(
                "HHSA hybrid adapter requires a model with full-attention layers using "
                "'eager' or 'sdpa'"
            )
        if any(hasattr(target, "_hhsa_adapter") for target in targets):
            raise RuntimeError("An HHSA adapter is already installed on this model")

        AttentionInterface.register(_BACKEND_NAME, _attention_forward)
        config = copy(decoder.config)
        config._attn_implementation = _BACKEND_NAME
        # The decoder keeps its native eager/sdpa config for native mask construction and
        # all other mixers.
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


class Lfm25MoEAdapter(_HybridAdapter):
    """Non-destructive MoE adapter for LiquidAI/LFM2.5-8B-A1B-Base (Short-Conv + Full Attn + MoE).

    Preserves native Short-Conv caches, frozen MoE Router weights, and frozen Expert weights
    completely untouched, redirecting only Full-Attention post-cache attention math.
    """

    model_family = "lfm2_moe"

    def _decoder(self, model: nn.Module) -> nn.Module:
        mt = str(getattr(model.config, "model_type", ""))
        if mt not in ("lfm2", "lfm2_moe", "lfm2_5_moe"):
            raise ValueError(f"Expected an LFM2/LFM2.5 MoE model, got {mt!r}")
        return model.model


class Gemma4Adapter(_HybridAdapter):
    """Gemma 4 hosts (E2B, 12B Unified, 26B A4B MoE): D=512 global attention + SWA + KV sharing/k_eq_v.

    Full-attention layers use `global_head_dim` (512) and the global KV-head count
    (1 for E2B/12B MQA, 2 for 26B GQA), which differ from the sliding-layer geometry.
    """

    model_family = "gemma4"

    def __init__(self, *, allow_multimodal_inputs: bool = False) -> None:
        super().__init__(allow_multimodal_inputs=allow_multimodal_inputs)
        # (module, attribute, previous instance override, whether an override existed)
        self._kv_slice_overrides: list[tuple[nn.Module, str, Any, bool]] = []

    def _decoder(self, model: nn.Module) -> nn.Module:
        model_type = str(getattr(model.config, "model_type", ""))
        if model_type in (self.model_family, "gemma4_unified"):
            return model.model.language_model
        if model_type in ("gemma4_text", "gemma4_unified_text"):
            return model.model
        raise ValueError(f"Expected a Gemma4 model, got {model_type!r}")

    def install(self, model: nn.Module) -> nn.Module:
        model = super().install(model)
        decoder = self._decoder(model)
        name = "_maybe_slice_kv_shared_inputs"
        self._kv_slice_overrides.append(
            (decoder, name, decoder.__dict__.get(name), name in decoder.__dict__)
        )
        model_type = str(getattr(getattr(model, "config", None), "model_type", ""))
        passthrough = _passthrough_kv_shared_inputs_unified if model_type in ("gemma4_unified", "gemma4_unified_text") else _passthrough_kv_shared_inputs
        decoder._maybe_slice_kv_shared_inputs = passthrough
        return model

    def uninstall(self, model: nn.Module) -> nn.Module:
        model = super().uninstall(model)
        for decoder, name, previous, had_override in reversed(self._kv_slice_overrides):
            if had_override:
                setattr(decoder, name, previous)
            else:
                decoder.__dict__.pop(name, None)
        self._kv_slice_overrides.clear()
        return model

    def get_model_spec(self, model: nn.Module) -> ModelSpec:
        config = self._decoder(model).config
        layer_config = self._full_attention_layer_config(config)
        rope = config.rope_parameters or {}
        return ModelSpec(
            model_family=self.model_family,
            num_layers=config.num_hidden_layers,
            num_q_heads=config.num_attention_heads,
            num_kv_heads=int(
                getattr(config, "num_global_key_value_heads", None)
                or layer_config.num_key_value_heads
            ),
            head_dim=int(getattr(config, "global_head_dim", None) or layer_config.head_dim),
            hidden_size=config.hidden_size,
            max_position_embeddings=config.max_position_embeddings,
            rope_theta=rope.get("full_attention", rope).get("rope_theta"),
            vocab_size=config.vocab_size,
            sliding_window=getattr(config, "sliding_window", None),
        )

    @staticmethod
    def _full_attention_layer_config(config: Any) -> Any:
        """Resolve the effective full-attention geometry from the config.

        Transformers 5.24 consumes `global_head_dim` / `num_global_key_value_heads` in
        `__post_init__` and exposes the effective values through `per_layer_config`; on
        such heterogeneous configs reading `config.head_dim` raises an ambiguity error.
        Older configs simply carry the values as plain attributes.
        """
        per_layer = getattr(config, "per_layer_config", None)
        if per_layer is None:
            return config
        for idx, layer_type in enumerate(getattr(config, "layer_types", None) or ()):
            if layer_type != "full_attention":
                continue
            try:
                return per_layer[idx]
            except (IndexError, KeyError, TypeError):
                return config
        return config
