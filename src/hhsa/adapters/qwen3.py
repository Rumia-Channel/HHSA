"""Qwen3 Transformer Adapter isolating HF Qwen3 specifics from HHSA Core."""

from __future__ import annotations

import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn
from transformers.cache_utils import Cache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from hhsa.adapters.base import AttentionBackendFn, BaseModelAdapter
from hhsa.cache.candidate_cache import CandidateCache
from hhsa.cache.hf_kivi_cache import HFKiviDynamicCache
from hhsa.core.contracts import AttentionInputs, ModelSpec
from hhsa.core.indexer import IndexerKVCache
from hhsa.core.observer import AttentionObserver
from hhsa.kernels.torch_reference import dense_attention_reference

# Smallest per-`(cache, layer)` key-position capacity buffer (grows by doubling on overflow).
_MIN_POSITION_CAPACITY = 32

# Wave 1 Step 1d: one shared 1-byte all-True broadcast source per device so the 28
# per-layer Decode attention calls with no padding do not each allocate a fresh GPU tensor.
_ALL_TRUE_MASK_SOURCES: dict[torch.device, torch.Tensor] = {}


def _all_true_mask_source(device: torch.device) -> torch.Tensor:
    """Return the per-device cached `[1, 1, 1]` bool all-True source tensor."""
    key = torch.device(device.type, device.index)
    source = _ALL_TRUE_MASK_SOURCES.get(key)
    if source is None:
        source = torch.ones((1, 1, 1), dtype=torch.bool, device=key)
        _ALL_TRUE_MASK_SOURCES[key] = source
    return source


def _resolve_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise ValueError(f"Cannot locate decoder layers on model of type {type(model).__name__}")


def _to_valid_mask(
    attention_mask: torch.Tensor | None,
    batch_size: int,
    tq: int,
    tk: int,
    device: torch.device,
) -> torch.BoolTensor:
    """Normalize Hugging Face attention_mask (None, 2D, 4D float, 4D bool) to [B, Tq, Tk] bool.

    When `attention_mask is None` the result is a zero-stride all-True broadcast view
    (`[1, 1, 1]` expanded to `[B, Tq, Tk]`, one logical byte) instead of a materialized
    `B*Tq*Tk` byte allocation. Every consumer already treats `valid_mask` as read-only, so
    the view is interchangeable with the former dense tensor.
    """
    if attention_mask is None:
        return _all_true_mask_source(device).expand(batch_size, tq, tk)

    if attention_mask.ndim == 4:
        mask_3d = (
            attention_mask[:, 0, :, :]
            if attention_mask.shape[1] == 1
            else attention_mask.any(dim=1)
        )
        mask_3d = mask_3d.to(device=device)
        if mask_3d.dtype == torch.bool:
            return mask_3d
        thresh = torch.finfo(mask_3d.dtype).min / 2.0
        return mask_3d > thresh

    if attention_mask.ndim == 2:
        key_valid = attention_mask.to(device=device, dtype=torch.bool)
        if key_valid.shape[1] != tk:
            raise ValueError(
                f"2D attention_mask length {key_valid.shape[1]} != key length {tk}"
            )
        return key_valid[:, None, :].expand(batch_size, tq, tk)

    raise ValueError(f"Unsupported attention_mask ndim={attention_mask.ndim}")


class Qwen3AttentionWrapper(nn.Module):
    """Wraps a Qwen3Attention instance without duplicating or mutating its weights."""

    def __init__(self, base_attn: nn.Module, adapter: Qwen3Adapter) -> None:
        super().__init__()
        self.base_attn = base_attn
        self._adapter = adapter
        # Preserve the wrapped module's eval/train state when adapter.install(model)
        # is called after model.eval(); otherwise nn.Module defaults to training=True,
        # which silently disables inference fast paths (Triton & Wave 1 fast_runtime).
        self.training = bool(base_attn.training)

    def _resolve_positions(
        self,
        *,
        batch_size: int,
        tq: int,
        tk: int,
        device: torch.device,
        position_ids: torch.LongTensor | None,
        cache: Cache | None,
    ) -> tuple[torch.LongTensor, torch.LongTensor]:
        if position_ids is None:
            past_seen = tk - tq
            q_pos = (
                torch.arange(past_seen, past_seen + tq, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch_size, tq)
                .clone()
            )
        else:
            q_pos = position_ids.to(device=device, dtype=torch.long)
            if q_pos.shape[0] == 1 and batch_size > 1:
                q_pos = q_pos.expand(batch_size, tq)
            if q_pos.shape != (batch_size, tq):
                raise ValueError(
                    f"position_ids shape {tuple(q_pos.shape)} != expected {(batch_size, tq)}"
                )

        if cache is None:
            k_pos = q_pos.clone() if tk == tq else (
                torch.arange(tk, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch_size, tk)
                .clone()
            )
            return q_pos, k_pos

        layer_idx = int(self.base_attn.layer_idx)
        cache_map = self._adapter._cache_positions.setdefault(cache, {})
        buffer_map = self._adapter._position_buffers.setdefault(cache, {})
        prev = cache_map.get(layer_idx)

        def _buffer(min_capacity: int, seed: torch.LongTensor | None) -> torch.LongTensor:
            """Return a per-`(cache, layer)` doubling capacity buffer of at least `min_capacity`."""
            buf = buffer_map.get(layer_idx)
            capacity = 0 if buf is None else int(buf.shape[1])
            seed_len = 0 if seed is None else int(seed.shape[1])
            if buf is None or int(buf.shape[0]) != batch_size or capacity < min_capacity:
                new_capacity = max(int(min_capacity), 2 * capacity, _MIN_POSITION_CAPACITY)
                grown = torch.empty(
                    (batch_size, new_capacity), dtype=torch.long, device=device
                )
                if seed is not None and seed_len > 0:
                    grown[:, :seed_len] = seed
                buf = grown
                buffer_map[layer_idx] = buf
            elif seed is not None and seed_len > 0 and seed.data_ptr() != buf.data_ptr():
                buf[:, :seed_len] = seed
            return buf

        if prev is not None and prev.shape[0] == batch_size and prev.shape[1] + tq == tk:
            start = int(prev.shape[1])
            buf = _buffer(tk, prev)
            buf[:, start:tk] = q_pos
            k_pos = buf[:, :tk]
        elif tk == tq:
            buf = _buffer(tk, None)
            buf[:, :tk] = q_pos
            k_pos = buf[:, :tk]
        else:
            buf = _buffer(tk, None)
            buf[:, :tk] = (
                torch.arange(tk, device=device, dtype=torch.long).unsqueeze(0)
            )
            k_pos = buf[:, :tk]
        cache_map[layer_idx] = k_pos.detach()
        return q_pos, k_pos

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if cache is None and "past_key_values" in kwargs:
            cache = kwargs.pop("past_key_values")
        position_ids = kwargs.get("position_ids", None)
        output_attentions = bool(kwargs.get("output_attentions", False))

        input_shape = hidden_states.shape[:-1]
        batch_size, tq = input_shape[0], input_shape[1]
        hidden_shape = (*input_shape, -1, self.base_attn.head_dim)

        query_states = self.base_attn.q_norm(
            self.base_attn.q_proj(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
        key_states = self.base_attn.k_norm(
            self.base_attn.k_proj(hidden_states).view(hidden_shape)
        ).transpose(1, 2)
        value_states = self.base_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if cache is not None:
            key_states, value_states = cache.update(
                key_states, value_states, self.base_attn.layer_idx, kwargs=kwargs
            )

        # Phase 6 Step 3b: a KIVI-backed cache owns the only history copy and returns just
        # the incoming slice from `update`. The logical key length is therefore the cached
        # token count, not the returned tensor's sequence dimension.
        is_univ_bridge = bool(getattr(cache, "is_universal_static_bridge", False)) if cache is not None else False
        kivi_cache = cache if isinstance(cache, HFKiviDynamicCache) else None
        univ_static_obj = cache.static_cache if is_univ_bridge else None
        if is_univ_bridge and getattr(cache, "graph_capture_device_pos", None) is not None and tq == 1:
            # Request AK Track E: Zero-sync Whole-Model CUDA Graph decode path (matches hybrid.py)!
            tk = 1
            q_pos = cache.graph_capture_device_pos.view(1, 1)
            k_pos = q_pos
            valid_mask = _all_true_mask_source(query_states.device).expand(batch_size, 1, 1)
            all_valid_mask = True
        else:
            if kivi_cache is not None or is_univ_bridge:
                tk = int(cache.get_seq_length(int(self.base_attn.layer_idx)))
            else:
                tk = int(key_states.shape[2])
            q_pos, k_pos = self._resolve_positions(
                batch_size=batch_size,
                tq=tq,
                tk=tk,
                device=query_states.device,
                position_ids=position_ids,
                cache=cache,
            )

            valid_mask = _to_valid_mask(
                attention_mask=attention_mask,
                batch_size=batch_size,
                tq=tq,
                tk=tk,
                device=query_states.device,
            )
            all_valid_mask = (
                (attention_mask is None or (batch_size == 1 and attention_mask.ndim == 4))
                and self.base_attn.sliding_window is None
            )
            if self.base_attn.sliding_window is not None:
                valid_mask = valid_mask & (
                    (q_pos[:, :, None] - k_pos[:, None, :]) < self.base_attn.sliding_window
                )
                all_valid_mask = False

        indexer_state = (
            self._adapter._indexer_caches.setdefault(cache, IndexerKVCache())
            if cache is not None
            else None
        )
        if cache is not None:
            candidate_state = self._adapter._candidate_caches.setdefault(
                cache, self._adapter._make_candidate_cache()
            )
            request_id = self._adapter._active_request_id or f"cache_{id(cache)}"
        else:
            if int(self.base_attn.layer_idx) == 0:
                self._adapter._ephemeral_candidate_cache.clear()
            candidate_state = self._adapter._ephemeral_candidate_cache
            request_id = self._adapter._active_request_id or "ephemeral"
        doc_ids = kwargs.get("doc_ids", self._adapter._active_doc_ids)

        attn_inputs = AttentionInputs(
            query=query_states,
            key=key_states,
            value=value_states,
            query_positions=q_pos,
            key_positions=k_pos,
            valid_mask=valid_mask,
            scaling=float(self.base_attn.scaling),
            layer_idx=int(self.base_attn.layer_idx),
            hidden_states=hidden_states,
            doc_ids=doc_ids,
            indexer_state=indexer_state,
            candidate_state=candidate_state,
            request_id=request_id,
            dropout_p=float(
                self.base_attn.attention_dropout if (self.training and self.base_attn.training) else 0.0
            ),
            training=bool(self.training and self.base_attn.training),
            return_attn_probs=output_attentions,
            all_valid_mask=all_valid_mask,
            kivi_cache=(
                kivi_cache.kivi
                if kivi_cache is not None
                else (cache if getattr(cache, "is_static_kivi", False) else None)
            ),
            total_kv_len=(tk if (kivi_cache is not None or is_univ_bridge) else None),
            universal_static_cache=univ_static_obj,
            universal_cache_bridge=(cache if is_univ_bridge else None),
        )

        core_out = self._adapter.attention_backend(
            attn_inputs,
            self._adapter.query_chunk_size,
            self._adapter.observer,
        )

        attn_output = (
            core_out.output.transpose(1, 2).contiguous().reshape(*input_shape, -1)
        )
        attn_output = self.base_attn.o_proj(attn_output)
        attn_weights = core_out.diagnostics.get("attn_weights")
        return attn_output, attn_weights


class Qwen3Adapter(BaseModelAdapter):
    """Adapter connecting Hugging Face Qwen3ForCausalLM / Qwen3Model to HHSA Core."""

    model_family = "qwen3"

    def __init__(
        self,
        *,
        observer: AttentionObserver | None = None,
        query_chunk_size: int | None = None,
        attention_backend: AttentionBackendFn = dense_attention_reference,
        strict_validation: bool = True,
    ) -> None:
        self.observer = observer
        self.query_chunk_size = query_chunk_size
        self.attention_backend: AttentionBackendFn = attention_backend
        self.strict_validation = bool(strict_validation)
        self._cache_positions: weakref.WeakKeyDictionary[Any, dict[int, torch.LongTensor]] = (
            weakref.WeakKeyDictionary()
        )
        self._position_buffers: weakref.WeakKeyDictionary[Any, dict[int, torch.LongTensor]] = (
            weakref.WeakKeyDictionary()
        )
        self._indexer_caches: weakref.WeakKeyDictionary[Any, IndexerKVCache] = (
            weakref.WeakKeyDictionary()
        )
        self._candidate_caches: weakref.WeakKeyDictionary[Any, CandidateCache] = (
            weakref.WeakKeyDictionary()
        )
        self._ephemeral_candidate_cache = CandidateCache()
        self._active_request_id: str | None = None
        self._active_doc_ids: torch.LongTensor | None = None
        self._installed_models: weakref.WeakSet[nn.Module] = weakref.WeakSet()

    def _make_candidate_cache(self) -> CandidateCache:
        return CandidateCache(strict_validation=self.strict_validation)

    def set_strict_validation(self, strict_validation: bool) -> None:
        """Toggle CandidateCache GPU-CPU validation syncs (opt-in Wave 1 A2 fast runtime)."""
        self.strict_validation = bool(strict_validation)
        self._ephemeral_candidate_cache = CandidateCache(
            strict_validation=self.strict_validation
        )
        for cache in list(self._candidate_caches.keys()):
            existing = self._candidate_caches[cache]
            replacement = CandidateCache(strict_validation=self.strict_validation)
            replacement._entries = existing._entries
            replacement._current_bytes = existing._current_bytes
            replacement._peak_bytes = existing._peak_bytes
            replacement._write_count = existing._write_count
            replacement._hit_count = existing._hit_count
            replacement._evict_count = existing._evict_count
            self._candidate_caches[cache] = replacement

    @contextmanager
    def request_context(
        self,
        request_id: str | None = None,
        doc_ids: torch.LongTensor | None = None,
    ) -> Iterator[None]:
        """Bind temporary per-request tracking IDs across a forward pass."""
        prev_req = self._active_request_id
        prev_docs = self._active_doc_ids
        self._active_request_id = request_id
        self._active_doc_ids = doc_ids
        try:
            yield
        finally:
            self._active_request_id = prev_req
            self._active_doc_ids = prev_docs

    def get_candidate_cache(self, cache: Any | None = None) -> CandidateCache | None:
        """Return CandidateCache bound to `cache` or the adapter's ephemeral forward cache."""
        if cache is not None:
            return self._candidate_caches.get(cache)
        return self._ephemeral_candidate_cache

    def install(self, model: nn.Module) -> nn.Module:
        layers = _resolve_layers(model)
        for layer in layers:
            if not isinstance(layer.self_attn, Qwen3AttentionWrapper):
                wrapper = Qwen3AttentionWrapper(layer.self_attn, self)
                # Match the module being replaced so `training` (and therefore dropout)
                # reflects the model's actual mode when `install` runs after `.eval()`.
                wrapper.train(model.training)
                layer.self_attn = wrapper
        self._installed_models.add(model)
        return model

    def uninstall(self, model: nn.Module) -> nn.Module:
        layers = _resolve_layers(model)
        for layer in layers:
            if isinstance(layer.self_attn, Qwen3AttentionWrapper):
                layer.self_attn = layer.self_attn.base_attn
        self.reset_state()
        return model

    def get_model_spec(self, model: nn.Module) -> ModelSpec:
        cfg = model.config
        head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        rope_theta = getattr(cfg, "rope_theta", None)
        if rope_theta is None and hasattr(cfg, "rope_parameters") and isinstance(cfg.rope_parameters, dict):
            rope_theta = cfg.rope_parameters.get("rope_theta")
        return ModelSpec(
            model_family=getattr(cfg, "model_type", self.model_family),
            num_layers=int(cfg.num_hidden_layers),
            num_q_heads=int(cfg.num_attention_heads),
            num_kv_heads=int(cfg.num_key_value_heads),
            head_dim=int(head_dim),
            hidden_size=int(cfg.hidden_size),
            max_position_embeddings=int(cfg.max_position_embeddings),
            rope_theta=float(rope_theta) if rope_theta is not None else None,
            vocab_size=int(cfg.vocab_size),
            sliding_window=getattr(cfg, "sliding_window", None),
        )

    def set_observer(self, observer: AttentionObserver | None) -> None:
        self.observer = observer

    def set_query_chunk_size(self, chunk_size: int | None) -> None:
        self.query_chunk_size = chunk_size

    def set_attention_backend(self, backend: AttentionBackendFn) -> None:
        self.attention_backend = backend

    def reset_state(self) -> None:
        self._cache_positions.clear()
        self._position_buffers.clear()
        self._indexer_caches.clear()
        self._candidate_caches.clear()
        self._ephemeral_candidate_cache.clear()
        self._active_request_id = None
        self._active_doc_ids = None
